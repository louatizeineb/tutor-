"""
Vision-Language Encoder Training
Author: louatizeineb
Date: 2025-11-14
Description: Train Vision Transformer and ClinicalBERT with contrastive learning
"""

import os
import sys
import io
import json
import logging
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, cast, Any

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
    AutoModel,
    AutoTokenizer,
    ViTModel,
    get_cosine_schedule_with_warmup
)

# --- Robust logging setup (prevents UnicodeEncodeError on Windows consoles) ---
def setup_logging(logfile: str = "training.log",
                  level: int = logging.INFO,
                  fmt: str = "%(asctime)s - %(levelname)s - %(message)s"):
    """
    Configure logging safely for consoles that use legacy encodings (e.g. cp1252 on Windows).
    Reconfigures sys.stdout/stderr to UTF-8 when possible, otherwise wraps them with
    errors='replace'. Adds a UTF-8 FileHandler and StreamHandler using the rewrapped stdout.
    """
    # Try to reconfigure stdout/stderr to UTF-8 (Python 3.7+)
    try:
        if hasattr(sys.stdout, "reconfigure"):
            # Pylance's TextIO stub doesn't include `reconfigure`; cast to Any to call it safely.
            try:
                cast(Any, sys.stdout).reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
                cast(Any, sys.stderr).reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
            except Exception:
                # If calling reconfigure fails, continue to fallback logic below
                pass
        else:
            # Fallback: wrap the binary buffer in a TextIOWrapper
            if hasattr(sys.stdout, "buffer"):
                sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace", line_buffering=True)
            if hasattr(sys.stderr, "buffer"):
                sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        # If reconfigure/wrapping fails, allow default behavior (characters will be replaced on write)
        pass

    # Remove existing handlers to avoid duplicate logs if module imported multiple times
    root_logger = logging.getLogger()
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)

    # Create handlers: FileHandler (utf-8) + StreamHandler using sys.stdout
    file_handler = logging.FileHandler(logfile, encoding="utf-8")
    stream_handler = logging.StreamHandler(stream=sys.stdout)

    formatter = logging.Formatter(fmt)
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)

    root_logger.setLevel(level)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)

# Initialize logging immediately
setup_logging(logfile="training.log", level=logging.INFO, fmt="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
# -------------------------------------------------------------------------

# Now it's safe to try to import/initialize optional libraries
try:
    import wandb
    WANDB_AVAILABLE = True
except Exception:
    WANDB_AVAILABLE = False
    logger.warning("wandb not installed or failed to import. Logging to W&B disabled.")

@dataclass
class TrainingConfig:
    """Configuration for encoder training"""
    # Data
    data_dir: Path = Path("./data/organized")
    image_size: int = 224

    # Model
    embed_dim: int = 768
    vision_model: str = "google/vit-base-patch16-224-in21k"
    text_model: str = "emilyalsentzer/Bio_ClinicalBERT"

    # Training
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 1e-4
    warmup_steps: int = 500
    weight_decay: float = 0.01
    temperature: float = 0.07

    # Optimization
    use_mixed_precision: bool = True
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0

    # System
    num_workers: int = 4
    pin_memory: bool = True
    save_dir: Path = Path("./checkpoints")
    log_interval: int = 50
    save_interval: int = 500

    # Experiment tracking
    use_wandb: bool = WANDB_AVAILABLE
    wandb_project: str = "medical-report-generation"
    wandb_run_name: Optional[str] = None

    def __post_init__(self):
        self.data_dir = Path(self.data_dir)
        self.save_dir = Path(self.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)


class MedicalImageTextDataset(Dataset):
    """Dataset for medical images and reports"""

    def __init__(
        self, 
        metadata_path: Path,
        image_dir: Path,
        tokenizer,
        max_text_length: int = 256,
        image_size: int = 224,
        augment: bool = True
    ):
        self.df = pd.read_csv(metadata_path)
        self.image_dir = image_dir
        self.tokenizer = tokenizer
        self.max_text_length = max_text_length
        self.image_size = image_size

        # Image transforms
        if augment:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(10),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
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
        image_tensor: torch.Tensor
        try:
            # annotate PIL image explicitly and cast transform output to Tensor for the type checker
            image_pil: Image.Image = Image.open(img_path).convert('RGB')
            image_tensor = cast(torch.Tensor, self.transform(image_pil))
        except Exception as e:
            logger.error(f"Error loading {img_path}: {e}")
            # Return zero image on error with correct shape (C, H, W) and dtype float
            image_tensor = torch.zeros(3, self.image_size, self.image_size, dtype=torch.float)
        
        # Prepare text
        text = f"Findings: {row['findings']} Impression: {row['impression']}"
        
        # Tokenize
        text_encoding = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'image': image_tensor,
            'input_ids': text_encoding['input_ids'].squeeze(0),
            'attention_mask': text_encoding['attention_mask'].squeeze(0)
        }


class VisionEncoder(nn.Module):
    """Vision Transformer encoder with projection"""

    def __init__(self, model_name: str, embed_dim: int):
        super().__init__()
        self.vit = ViTModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.vit.config.hidden_size, embed_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        outputs = self.vit(pixel_values=pixel_values)
        # Use CLS token
        pooled_output = outputs.last_hidden_state[:, 0, :]
        embeddings = self.projection(pooled_output)
        return F.normalize(embeddings, p=2, dim=-1)


class TextEncoder(nn.Module):
    """ClinicalBERT encoder with projection"""

    def __init__(self, model_name: str, embed_dim: int):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.projection = nn.Linear(self.bert.config.hidden_size, embed_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # Use CLS token
        pooled_output = outputs.last_hidden_state[:, 0, :]
        embeddings = self.projection(pooled_output)
        return F.normalize(embeddings, p=2, dim=-1)


class ContrastiveModel(nn.Module):
    """Complete contrastive learning model"""

    def __init__(self, config: TrainingConfig):
        super().__init__()
        self.vision_encoder = VisionEncoder(config.vision_model, config.embed_dim)
        self.text_encoder = TextEncoder(config.text_model, config.embed_dim)
        self.temperature = nn.Parameter(torch.tensor(config.temperature))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        image_embeds = self.vision_encoder(batch['image'])
        text_embeds = self.text_encoder(
            batch['input_ids'],
            batch['attention_mask']
        )

        return {
            'image_embeds': image_embeds,
            'text_embeds': text_embeds
        }

    def compute_loss(
        self,
        image_embeds: torch.Tensor,
        text_embeds: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute contrastive loss (InfoNCE)"""
        # Compute similarity matrix
        # temperature is a learnable parameter; ensure numerical stability
        temp = torch.clamp(self.temperature, min=1e-6)
        logits = (image_embeds @ text_embeds.T) / temp

        # Labels: diagonal elements are positive pairs
        batch_size = image_embeds.size(0)
        labels = torch.arange(batch_size, device=image_embeds.device)

        # Symmetric loss
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        loss = (loss_i2t + loss_t2i) / 2

        # Compute accuracy
        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            accuracy = (preds == labels).float().mean()

        return loss, accuracy


class Trainer:
    """GPU-optimized trainer"""

    def __init__(
       self,
       model: ContrastiveModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        scaler: GradScaler,
        config: TrainingConfig,
        device: torch.device
     ):
       self.model = model
       self.train_loader = train_loader
       self.val_loader = val_loader
       self.optimizer = optimizer
       self.scheduler = scheduler
       self.scaler = scaler
       self.config = config
       self.device = device
       self.global_step = 0
       self.best_val_loss = float('inf')
       self.best_val_loss = float('inf')
       if self.config.use_wandb and WANDB_AVAILABLE:
            try:
                wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.wandb_run_name,
                    config=asdict(self.config)
                )
            except Exception as e:
                logger.warning(f"W&B init failed: {e}")
                self.config.use_wandb = False

    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_accuracy = 0

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.config.num_epochs}"
        )

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            batch = {
                k: v.to(self.device, non_blocking=True)
                for k, v in batch.items()
            }

            # Forward pass with mixed precision
            with autocast(enabled=self.config.use_mixed_precision):
                outputs = self.model(batch)
                loss, accuracy = self.model.compute_loss(outputs['image_embeds'], outputs['text_embeds'])
                loss = loss / self.config.gradient_accumulation_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            # Update weights
            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.max_grad_norm
                )

                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                try:
                    self.scheduler.step()
                except Exception:
                    pass

                self.global_step += 1

            # Update metrics
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            total_accuracy += accuracy.item()

            # Update progress bar
            current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, "get_last_lr") else 0.0
            pbar.set_postfix({
                'loss': f"{loss.item() * self.config.gradient_accumulation_steps:.4f}",
                'acc': f"{accuracy.item():.4f}",
                'lr': f"{current_lr:.6f}"
            })

            # Logging
            if self.global_step % self.config.log_interval == 0:
                if self.config.use_wandb and WANDB_AVAILABLE:
                    try:
                        wandb.log({
                            'train/loss': loss.item() * self.config.gradient_accumulation_steps,
                            'train/accuracy': accuracy.item(),
                            'train/lr': current_lr,
                            'train/temperature': self.model.temperature.item(),
                            'global_step': self.global_step
                        })
                    except Exception as e:
                        logger.debug(f"W&B log failed: {e}")

            # Save checkpoint
            if self.global_step % self.config.save_interval == 0 and self.global_step > 0:
                self.save_checkpoint(f"checkpoint_step_{self.global_step}.pt")

        avg_loss = total_loss / len(self.train_loader)
        avg_accuracy = total_accuracy / len(self.train_loader)

        return avg_loss, avg_accuracy

    @torch.no_grad()
    def validate(self) -> Tuple[float, float]:
        """Validate on validation set"""
        self.model.eval()
        total_loss = 0
        total_accuracy = 0

        for batch in tqdm(self.val_loader, desc="Validating"):
            batch = {
                k: v.to(self.device, non_blocking=True)
                for k, v in batch.items()
            }

            with autocast(enabled=self.config.use_mixed_precision):
                outputs = self.model(batch)
                loss, accuracy = self.model.compute_loss(
                    outputs['image_embeds'],
                    outputs['text_embeds']
                )

            total_loss += loss.item()
            total_accuracy += accuracy.item()

        avg_loss = total_loss / len(self.val_loader)
        avg_accuracy = total_accuracy / len(self.val_loader)

        return avg_loss, avg_accuracy

    def save_checkpoint(self, filename: str):
        """Save model checkpoint"""
        checkpoint = {
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': getattr(self.scheduler, 'state_dict', lambda: {})(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': asdict(self.config)
        }

        save_path = self.config.save_dir / filename
        torch.save(checkpoint, save_path)
        logger.info(f"Checkpoint saved: {save_path}")

    def train(self):
        """Main training loop"""
        logger.info("Starting training...")

        for epoch in range(self.config.num_epochs):
            # Train
            train_loss, train_acc = self.train_epoch(epoch)

            # Validate
            val_loss, val_acc = self.validate()

            # Log epoch metrics
            logger.info(
                f"\nEpoch {epoch+1}/{self.config.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
            )

            if self.config.use_wandb and WANDB_AVAILABLE:
                try:
                    wandb.log({
                        'epoch': epoch + 1,
                        'train/epoch_loss': train_loss,
                        'train/epoch_accuracy': train_acc,
                        'val/loss': val_loss,
                        'val/accuracy': val_acc
                    })
                except Exception as e:
                    logger.debug(f"W&B log failed: {e}")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint("best_model.pt")
                logger.info(f"New best model! Val Loss: {val_loss:.4f}")

            # Save epoch checkpoint
            self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pt")

        logger.info("\n" + "="*60)
        logger.info("TRAINING COMPLETE")
        logger.info("="*60)
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")

        if self.config.use_wandb and WANDB_AVAILABLE:
            try:
                wandb.finish()
            except Exception:
                pass


def main(args):
    """Main entry point"""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Create config
    config = TrainingConfig(
        data_dir=Path(args.data_dir),
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_dir=Path(args.save_dir),
        use_wandb=args.use_wandb and WANDB_AVAILABLE,
        wandb_run_name=args.wandb_run_name
    )

    # Save config
    with open(config.save_dir / "config.json", 'w', encoding="utf-8") as f:
        json.dump(asdict(config), f, indent=2, default=str)

    # Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.text_model)

    # Create datasets
    logger.info("Creating datasets...")
    train_dataset = MedicalImageTextDataset(
        metadata_path=config.data_dir / "train" / "train_metadata.csv",
        image_dir=config.data_dir / "train" / "images",
        tokenizer=tokenizer,
        image_size=config.image_size,
        augment=True
    )

    val_dataset = MedicalImageTextDataset(
        metadata_path=config.data_dir / "val" / "val_metadata.csv",
        image_dir=config.data_dir / "val" / "images",
        tokenizer=tokenizer,
        image_size=config.image_size,
        augment=False
    )

    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Val dataset: {len(val_dataset)} samples")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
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

    # Initialize model
    logger.info("Initializing model...")
    model = ContrastiveModel(config).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Setup optimizer and scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.98),
        eps=1e-6
    )

    num_training_steps = max(1, len(train_loader) * config.num_epochs // config.gradient_accumulation_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=num_training_steps
    )

    scaler = GradScaler(enabled=config.use_mixed_precision)

    # Create trainer and train
    trainer = Trainer(
        model=model,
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
    parser = argparse.ArgumentParser(description="Train vision-language encoders")
    parser.add_argument("--data_dir", type=str, default="./data/organized",
                        help="Path to organized dataset")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--num_epochs", type=int, default=20,
                        help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--save_dir", type=str, default="./checkpoints",
                        help="Directory to save checkpoints")
    parser.add_argument("--use_wandb", action="store_true",
                        help="Use Weights & Biases for logging")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="W&B run name")

    args = parser.parse_args()
    main(args)