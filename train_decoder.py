"""
Report Generation Decoder Training
Author: louatizeineb
Date: 2025-11-14
Description: Train GPT-2 decoder with cross-attention for report generation
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

import torchvision.transforms as T
from transformers import (
    GPT2LMHeadModel,
    GPT2Config,
    GPT2Tokenizer,
    get_linear_schedule_with_warmup
)

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Import encoder models
from train_encoders import VisionEncoder, TrainingConfig as EncoderConfig

# Optimize CUDA settings for performance
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('decoder_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class DecoderConfig:
    """Configuration for decoder training"""
    # Data
    data_dir: Path = Path("./data/organized")
    encoder_checkpoint: Path = Path("./checkpoints/best_model.pt")
    image_size: int = 224
    
    # Model
    vocab_size: int = 50257
    max_position_embeddings: int = 512
    n_embd: int = 768
    n_layer: int = 6
    n_head: int = 12
    
    # Training
    batch_size: int = 16
    num_epochs: int = 15
    learning_rate: float = 5e-5
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # Text generation
    max_length: int = 256
    
    # Optimization
    use_mixed_precision: bool = True
    gradient_accumulation_steps: int = 4
    
    # System
    num_workers: int = 0  # Set to 0 on Windows to avoid shared memory errors
    pin_memory: bool = True
    save_dir: Path = Path("./decoder_checkpoints")
    log_interval: int = 50
    save_interval: int = 500
    
    # Experiment tracking
    use_wandb: bool = WANDB_AVAILABLE
    wandb_project: str = "medical-report-decoder"
    wandb_run_name: Optional[str] = None
    
    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.encoder_checkpoint = Path(self.encoder_checkpoint)
        self.save_dir = Path(self.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)


class ReportGenerationDataset(Dataset):
    """Dataset for report generation"""
    
    def __init__(
        self,
        metadata_path: Path,
        image_dir: Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 256,
        image_size: int = 224,
        label_path: Optional[Path] = None # Add label path
    ):
        self.df = pd.read_csv(metadata_path)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Load labels if available
        self.labels_df = None
        if label_path and label_path.exists():
            self.labels_df = pd.read_csv(label_path)
            # Create a map from image_id to tags
            self.tag_map = {}
            label_cols = self.labels_df.columns.drop('image_id')
            for _, row in self.labels_df.iterrows():
                tags = [col for col in label_cols if row[col] == 1]
                if not tags:
                    tags = ["Normal"]
                self.tag_map[row['image_id']] = ", ".join(tags)
        
        # Image transforms
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        
        # Load image
        img_path = self.image_dir / row['image_id']
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            logger.error(f"Error loading {img_path}: {e}")
            image = torch.zeros(3, 224, 224)
        
        # Prepare prompt with tags
        tags = "Normal"
        if self.labels_df is not None:
            tags = self.tag_map.get(row['image_id'], "Normal")
            
        # Construct text: "Tags: <tags>. Findings: <text>"
        # We focus on IMPRESSION as discussed, but keep findings if needed
        # Let's try training on Impression only for simplicity as planned
        text = str(row['impression'])
        if pd.isna(text) or len(text) < 2:
            text = str(row['findings']) # Fallback
            
        report = f"Tags: {tags}. Report: {text}"
        
        # Tokenize
        encoding = self.tokenizer(
            report,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'image': image,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0)
        }


class ImageEncoder(nn.Module):
    """Frozen vision encoder that produces spatial features"""
    
    def __init__(self, vision_encoder: VisionEncoder):
        super().__init__()
        self.vision_encoder = vision_encoder
        
        # Unfreeze the last 2 layers of the encoder for fine-tuning
        # First, freeze everything
        for param in self.vision_encoder.parameters():
            param.requires_grad = False
            
        # Unfreeze the last 2 layers of ViT
        # ViT structure: vit.encoder.layer is a ModuleList
        for layer in self.vision_encoder.vit.encoder.layer[-2:]:
            for param in layer.parameters():
                param.requires_grad = True
        
        # Unfreeze the projection layer
        for param in self.vision_encoder.projection.parameters():
            param.requires_grad = True
            
        self.vision_encoder.train() # Set to train mode for dropout/batchnorm
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: [B, 3, H, W]
        Returns:
            features: [B, num_patches, embed_dim] for cross-attention
        """
        with torch.no_grad():
            # Get all patch embeddings (not just CLS)
            outputs = self.vision_encoder.vit(pixel_values=images)
            # outputs.last_hidden_state: [B, num_patches+1, hidden_size]
            # Remove CLS token, keep patch tokens
            patch_features = outputs.last_hidden_state[:, 1:, :]  # [B, 196, 768]
            
            # Project to embed_dim
            features = self.vision_encoder.projection(patch_features)  # [B, 196, embed_dim]
        
        return features


class ReportDecoder(nn.Module):
    """GPT-2 decoder with cross-attention to image features"""
    
    def __init__(self, config: DecoderConfig):
        super().__init__()
        
        # GPT-2 configuration
        gpt_config = GPT2Config(
            vocab_size=config.vocab_size,
            n_positions=config.max_position_embeddings,
            n_embd=config.n_embd,
            n_layer=config.n_layer,
            n_head=config.n_head,
            add_cross_attention=True,  # Enable cross-attention
            scale_attn_by_inverse_layer_idx=True,
            reorder_and_upcast_attn=True
        )
        
        self.gpt2 = GPT2LMHeadModel(gpt_config)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ):
        """
        Args:
            input_ids: [B, seq_len]
            attention_mask: [B, seq_len]
            encoder_hidden_states: [B, num_patches, embed_dim] from image encoder
            labels: [B, seq_len] for training
        """
        outputs = self.gpt2(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            labels=labels,
            return_dict=True
        )
        
        return outputs


class DecoderTrainer:
    """Trainer for report generation decoder"""
    
    def __init__(
        self,
        image_encoder: ImageEncoder,
        decoder: ReportDecoder,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        scaler: GradScaler,
        config: DecoderConfig,
        device: torch.device
    ):
        self.image_encoder = image_encoder
        self.decoder = decoder
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.config = config
        self.device = device
        
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        # Initialize wandb
        if self.config.use_wandb:
            wandb.init(
                project=self.config.wandb_project,
                name=self.config.wandb_run_name,
                config=asdict(self.config)
            )
    
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch"""
        self.decoder.train()
        total_loss = 0
        
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}"
        )
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            images = batch['image'].to(self.device, non_blocking=True)
            input_ids = batch['input_ids'].to(self.device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(self.device, non_blocking=True)
            
            # Encode images (frozen encoder)
            image_features = self.image_encoder(images)
            
            # Forward pass with mixed precision
            with autocast(enabled=self.config.use_mixed_precision):
                outputs = self.decoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    encoder_hidden_states=image_features,
                    labels=input_ids  # Teacher forcing
                )
                loss = outputs.loss / self.config.gradient_accumulation_steps
            
            # Backward pass
            self.scaler.scale(loss).backward()
            
            # Update weights
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.decoder.parameters(),
                    self.config.max_grad_norm
                )
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()
                
                self.global_step += 1
            
            # Update metrics
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.6f}"
            })
            
            # Logging
            if self.global_step % self.config.log_interval == 0:
                if self.config.use_wandb:
                    wandb.log({
                        'train/loss': loss.item() * self.config.gradient_accumulation_steps,
                        'train/lr': self.scheduler.get_last_lr()[0],
                        'global_step': self.global_step
                    })
            
            # Save checkpoint
            if self.global_step % self.config.save_interval == 0:
                self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> float:
        """Validate on validation set"""
        self.decoder.eval()
        total_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            images = batch['image'].to(self.device, non_blocking=True)
            input_ids = batch['input_ids'].to(self.device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(self.device, non_blocking=True)
            
            # Encode images
            image_features = self.image_encoder(images)
            
            with autocast(enabled=self.config.use_mixed_precision):
                outputs = self.decoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    encoder_hidden_states=image_features,
                    labels=input_ids
                )
                loss = outputs.loss
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'global_step': self.global_step,
            'decoder_state_dict': self.decoder.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': asdict(self.config)
        }
        
        save_path = self.config.save_dir / filename
        torch.save(checkpoint, save_path)
        logger.info(f"💾 Checkpoint saved: {save_path}")
    
    def train(self):
        """Main training loop"""
        logger.info("🚀 Starting decoder training...")
        
        for epoch in range(self.config.num_epochs):
            # Train
            train_loss = self.train_epoch(epoch)
            
            # Validate
            val_loss = self.validate()
            
            # Log epoch metrics
            logger.info(
                f"\nEpoch {epoch+1}/{self.config.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}"
            )
            
            if self.config.use_wandb:
                wandb.log({
                    'epoch': epoch + 1,
                    'train/epoch_loss': train_loss,
                    'val/loss': val_loss
                })
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint("best_decoder.pt")
                logger.info(f"✨ New best model! Val Loss: {val_loss:.4f}")
            
            # Save epoch checkpoint
            self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")
        
        logger.info("\n" + "="*60)
        logger.info("✅ DECODER TRAINING COMPLETE")
        logger.info("="*60)
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        
        if self.config.use_wandb:
            wandb.finish()


def load_vision_encoder(checkpoint_path: Path, device: torch.device) -> ImageEncoder:
    """Load pretrained vision encoder"""
    logger.info(f"Loading vision encoder from {checkpoint_path}")
    
    # Add WindowsPath to safe globals for PyTorch 2.6 compatibility
    import pathlib
    torch.serialization.add_safe_globals([pathlib.WindowsPath])
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoder_config = EncoderConfig(**checkpoint['config'])
    
    # Create vision encoder
    vision_encoder = VisionEncoder(
        encoder_config.vision_model,
        encoder_config.embed_dim
    )
    
    # Load weights (only vision encoder part)
    state_dict = checkpoint['model_state_dict']
    vision_state = {
        k.replace('vision_encoder.', ''): v 
        for k, v in state_dict.items() 
        if k.startswith('vision_encoder.')
    }
    vision_encoder.load_state_dict(vision_state)
    
    # Wrap in ImageEncoder (frozen)
    image_encoder = ImageEncoder(vision_encoder).to(device)
    
    logger.info("✅ Vision encoder loaded and frozen")
    return image_encoder


def main(args):
    """Main entry point"""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"🔥 Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Create config
    config = DecoderConfig(
        data_dir=Path(args.data_dir),
        encoder_checkpoint=Path(args.encoder_checkpoint),
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_dir=Path(args.save_dir),
        use_wandb=args.use_wandb and WANDB_AVAILABLE,
        wandb_run_name=args.wandb_run_name
    )
    
    # Save config
    with open(config.save_dir / "config.json", 'w') as f:
        json.dump(asdict(config), f, indent=2, default=str)
    
    # Load tokenizer
    logger.info("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = ReportGenerationDataset(
        metadata_path=config.data_dir / "train" / "train_metadata.csv",
        image_dir=config.data_dir / "train" / "images",
        tokenizer=tokenizer,
        max_length=config.max_length,
        image_size=config.image_size,
        label_path=config.data_dir / "train" / "train_labels_chexbert.csv"
    )
    
    val_dataset = ReportGenerationDataset(
        metadata_path=config.data_dir / "val" / "val_metadata.csv",
        image_dir=config.data_dir / "val" / "images",
        tokenizer=tokenizer,
        max_length=config.max_length,
        image_size=config.image_size,
        label_path=None # We don't have val labels yet, model will use "Normal" or we should generate them
    )
    
    logger.info(f"✅ Train dataset: {len(train_dataset)} samples")
    logger.info(f"✅ Val dataset: {len(val_dataset)} samples")
    
    # Create data loaders
    # Create data loaders
    # Compute weights for balancing
    logger.info("Computing sample weights for balancing...")
    weights = []
    normal_keywords = ['no acute', 'no active', 'clear', 'normal', 'unremarkable']
    
    for _, row in tqdm(train_dataset.df.iterrows(), total=len(train_dataset.df), desc="Computing weights"):
        text = str(row['findings']).lower() + " " + str(row['impression']).lower()
        
        # Simple heuristic: Check if report is "Normal"
        is_normal = False
        for kw in normal_keywords:
            if kw in text:
                is_normal = True
                break
        
        # Assign higher weight to abnormal samples
        # Normal samples get weight 1.0
        # Abnormal samples get weight 3.0 (oversample by 3x)
        if is_normal:
            weights.append(1.0)
        else:
            weights.append(3.0)
            
    weights = torch.DoubleTensor(weights)
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=sampler,  # Use weighted sampler
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    
    # Load vision encoder
    image_encoder = load_vision_encoder(config.encoder_checkpoint, device)
    
    # Initialize decoder
    logger.info("Initializing decoder...")
    decoder = ReportDecoder(config).to(device)
    
    # Note: torch.compile is disabled on Windows due to missing Triton support
    # if hasattr(torch, 'compile') and os.name != 'nt': ...
    
    # Count parameters
    trainable_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    logger.info(f"📊 Decoder trainable parameters: {trainable_params:,}")
    
    # Setup optimizer and scheduler
    # Combine parameters from decoder and image encoder
    optimizer = torch.optim.AdamW(
        list(decoder.parameters()) + list(image_encoder.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    
    num_training_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=num_training_steps
    )
    
    scaler = GradScaler(enabled=config.use_mixed_precision)
    
    # Create trainer and train
    trainer = DecoderTrainer(
        image_encoder=image_encoder,
        decoder=decoder,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        config=config,
        device=device
    )
    
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train report generation decoder")
    parser.add_argument("--data_dir", type=str, default="./data/organized",
                       help="Path to organized dataset")
    parser.add_argument("--encoder_checkpoint", type=str, 
                       default="./checkpoints/best_model.pt",
                       help="Path to trained encoder checkpoint")
    parser.add_argument("--batch_size", type=int, default=16,
                       help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=15,
                       help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                       help="Learning rate")
    parser.add_argument("--save_dir", type=str, default="./decoder_checkpoints",
                       help="Directory to save checkpoints")
    parser.add_argument("--use_wandb", action="store_true",
                       help="Use Weights & Biases for logging")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                       help="W&B run name")
    
    args = parser.parse_args()
    main(args)