
"""
Medical Report Generation Decoder Training (BioGPT Version)
Author: louatizeineb
Date: 2026-01-03
Description: Train BioGPT decoder with cross-attention for report generation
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
    BioGptForCausalLM,
    BioGptConfig,
    BioGptTokenizer,
    get_linear_schedule_with_warmup
)

class CustomBioGptLM(BioGptForCausalLM):
    """
    Wrapper around BioGptForCausalLM that explicitly exposes encoder_hidden_states
    in the forward method signature. This is required for huggingface's generate()
    method to accept encoder_hidden_states as a model_kwarg without raising a ValueError.
    """
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        encoder_hidden_states: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        **kwargs
    ):
        return super().forward(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            **kwargs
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
        logging.FileHandler('decoder_medical_training.log'),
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
    
    # Model (BioGPT Defaults)
    vocab_size: int = 42384
    max_position_embeddings: int = 1024
    n_embd: int = 768
    n_layer: int = 24 # BioGPT standard
    n_head: int = 16  # BioGPT standard
    
    # Training
    batch_size: int = 8 # Reduced batch size for larger model
    num_epochs: int = 15
    learning_rate: float = 2e-5 # Slightly lower LR for fine-tuning
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    
    # Text generation
    max_length: int = 256
    
    # Optimization
    use_mixed_precision: bool = True
    gradient_accumulation_steps: int = 8 # Increased for smaller batch size
    
    # System
    num_workers: int = 0  # Set to 0 on Windows
    pin_memory: bool = True
    save_dir: Path = Path("./decoder_medical_checkpoints")
    log_interval: int = 50
    save_interval: int = 500
    
    # Experiment tracking
    use_wandb: bool = WANDB_AVAILABLE
    wandb_project: str = "medical-report-decoder-biogpt"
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
        tokenizer: BioGptTokenizer,
        max_length: int = 256,
        image_size: int = 224,
        label_path: Optional[Path] = None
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
            
        text = str(row['impression'])
        if pd.isna(text) or len(text) < 2:
            text = str(row['findings']) # Fallback
            
        report = f"Tags: {tags}. Report: {text}"
        
        # Tokenize
        # BioGPT tokenizer might not have pad token set by default in some versions,
        # but usually it's handled. We ensure padding is set in main.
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
        for layer in self.vision_encoder.vit.encoder.layer[-2:]:
            for param in layer.parameters():
                param.requires_grad = True
        
        # Unfreeze the projection layer
        for param in self.vision_encoder.projection.parameters():
            param.requires_grad = True
            
        self.vision_encoder.train()
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.vision_encoder.vit(pixel_values=images)
            patch_features = outputs.last_hidden_state[:, 1:, :]
            features = self.vision_encoder.projection(patch_features)
        
        return features


class ReportDecoder(nn.Module):
    """BioGPT decoder with cross-attention to image features"""
    
    def __init__(self, config: DecoderConfig):
        super().__init__()
        
        # Load pre-trained BioGPT config but enable cross-attention
        try:
            self.biogpt_config = BioGptConfig.from_pretrained("microsoft/BioGPT")
            self.biogpt_config.add_cross_attention = True
        except Exception as e:
            logger.warning(f"Could not load BioGPT config from hub: {e}. Using default.")
            self.biogpt_config = BioGptConfig(
                vocab_size=config.vocab_size,
                hidden_size=config.n_embd,
                num_hidden_layers=config.n_layer,
                num_attention_heads=config.n_head,
                max_position_embeddings=config.max_position_embeddings,
                add_cross_attention=True
            )

        # Initialize BioGPT
        # We try to load pretrained weights
        try:
            self.biogpt = CustomBioGptLM.from_pretrained(
                "microsoft/BioGPT", 
                config=self.biogpt_config,
                ignore_mismatched_sizes=True 
            )
        except Exception as e:
            logger.warning(f"Could not load pretrained BioGPT: {e}. initializing from scratch.")
            self.biogpt = CustomBioGptLM(self.biogpt_config)
            
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ):
        outputs = self.biogpt(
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
        
        if self.config.use_wandb:
            wandb.init(
                project=self.config.wandb_project,
                name=self.config.wandb_run_name,
                config=asdict(self.config)
            )
    
    def train_epoch(self, epoch: int) -> float:
        self.decoder.train()
        total_loss = 0
        
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}"
        )
        
        for batch_idx, batch in enumerate(pbar):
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
                loss = outputs.loss / self.config.gradient_accumulation_steps
            
            self.scaler.scale(loss).backward()
            
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.decoder.parameters(),
                    self.config.max_grad_norm
                )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.scheduler.step()
                
                self.global_step += 1
            
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            
            pbar.set_postfix({
                'loss': f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.6f}"
            })
            
            if self.global_step % self.config.log_interval == 0:
                if self.config.use_wandb:
                    wandb.log({
                        'train/loss': loss.item() * self.config.gradient_accumulation_steps,
                        'train/lr': self.scheduler.get_last_lr()[0],
                        'global_step': self.global_step
                    })
            
            if self.global_step % self.config.save_interval == 0:
                self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    @torch.no_grad()
    def validate(self) -> float:
        self.decoder.eval()
        total_loss = 0
        
        for batch in tqdm(self.val_loader, desc="Validating"):
            images = batch['image'].to(self.device, non_blocking=True)
            input_ids = batch['input_ids'].to(self.device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(self.device, non_blocking=True)
            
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
        logger.info("🚀 Starting BioGPT decoder training...")
        
        for epoch in range(self.config.num_epochs):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            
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
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint("best_decoder_biogpt.pt")
                logger.info(f"✨ New best model! Val Loss: {val_loss:.4f}")
            
            self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")
        
        logger.info("\n" + "="*60)
        logger.info("✅ DECODER TRAINING COMPLETE")
        logger.info("="*60)


def load_vision_encoder(checkpoint_path: Path, device: torch.device) -> ImageEncoder:
    logger.info(f"Loading vision encoder from {checkpoint_path}")
    import pathlib
    torch.serialization.add_safe_globals([pathlib.WindowsPath])
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    encoder_config = EncoderConfig(**checkpoint['config'])
    
    vision_encoder = VisionEncoder(
        encoder_config.vision_model,
        encoder_config.embed_dim
    )
    
    state_dict = checkpoint['model_state_dict']
    vision_state = {
        k.replace('vision_encoder.', ''): v 
        for k, v in state_dict.items() 
        if k.startswith('vision_encoder.')
    }
    vision_encoder.load_state_dict(vision_state)
    
    image_encoder = ImageEncoder(vision_encoder).to(device)
    return image_encoder


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"🔥 Device: {device}")
    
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
    
    with open(config.save_dir / "config.json", 'w') as f:
        json.dump(asdict(config), f, indent=2, default=str)
    
    logger.info("Loading BioGPT tokenizer...")
    tokenizer = BioGptTokenizer.from_pretrained("microsoft/BioGPT")
    # Ensure pad token is set (BioGPT has same pad/eos issues as GPT2 sometimes)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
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
        image_size=config.image_size
    )
    
    logger.info(f"✅ Train dataset: {len(train_dataset)} samples")
    logger.info("Computing sample weights for balancing...")
    weights = []
    normal_keywords = ['no acute', 'no active', 'clear', 'normal', 'unremarkable']
    
    for _, row in tqdm(train_dataset.df.iterrows(), total=len(train_dataset.df)):
        text = str(row['findings']).lower() + " " + str(row['impression']).lower()
        is_normal = False
        for kw in normal_keywords:
            if kw in text:
                is_normal = True
                break
        if is_normal:
            weights.append(1.0)
        else:
            weights.append(3.0)
            
    weights = torch.DoubleTensor(weights)
    sampler = torch.utils.data.WeightedRandomSampler(weights, len(weights))
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=sampler,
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
    
    image_encoder = load_vision_encoder(config.encoder_checkpoint, device)
    
    logger.info("Initializing BioGPT decoder...")
    decoder = ReportDecoder(config).to(device)
    
    trainable_params = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    logger.info(f"📊 Decoder trainable parameters: {trainable_params:,}")
    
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
    parser = argparse.ArgumentParser(description="Train report generation decoder (BioGPT)")
    parser.add_argument("--data_dir", type=str, default="./data/organized")
    parser.add_argument("--encoder_checkpoint", type=str, default="./checkpoints/best_model.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=15)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--save_dir", type=str, default="./decoder_medical_checkpoints")
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    
    args = parser.parse_args()
    main(args)
