"""
Medical Report Generation Inference
Author: louatizeineb
Date: 2025-11-14
Description: Generate reports from X-ray images using trained models
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from transformers import GPT2Tokenizer

# Import model classes
from train_encoders import VisionEncoder, TrainingConfig as EncoderConfig
from train_decoder import (
    ImageEncoder, 
    ReportDecoder, 
    DecoderConfig,
    load_vision_encoder
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ReportGenerator:
    """Report generation inference engine"""
    
    def __init__(
        self,
        encoder_checkpoint: Path,
        decoder_checkpoint: Path,
        device: torch.device
    ):
        self.device = device
        
        # Load vision encoder
        logger.info("Loading vision encoder...")
        self.image_encoder = load_vision_encoder(encoder_checkpoint, device)
        self.image_encoder.eval()
        
        # Load decoder
        logger.info("Loading decoder...")
        decoder_ckpt = torch.load(decoder_checkpoint, map_location=device)
        decoder_config = DecoderConfig(**decoder_ckpt['config'])
        
        self.decoder = ReportDecoder(decoder_config).to(device)
        self.decoder.load_state_dict(decoder_ckpt['decoder_state_dict'])
        self.decoder.eval()
        
        # Load tokenizer
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Image transform
        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        logger.info("✅ Models loaded successfully")
    
    def preprocess_image(self, image_path: Path) -> torch.Tensor:
        """Preprocess a single image"""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image)
        return image_tensor.unsqueeze(0)  # Add batch dimension
    
    @torch.no_grad()
    def generate_report(
        self,
        image_path: Path,
        max_length: int = 256,
        num_beams: int = 5,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        repetition_penalty: float = 1.2
    ) -> str:
        """
        Generate report for a single image
        
        Args:
            image_path: Path to X-ray image
            max_length: Maximum length of generated text
            num_beams: Number of beams for beam search
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            repetition_penalty: Penalty for repetition
        
        Returns:
            Generated report text
        """
        # Preprocess image
        image = self.preprocess_image(image_path).to(self.device)
        
        # Encode image
        image_features = self.image_encoder(image)
        
        # Generate with beam search
        input_ids = torch.tensor([[self.tokenizer.bos_token_id]]).to(self.device)
        
        outputs = self.decoder.gpt2.generate(
            input_ids=input_ids,
            encoder_hidden_states=image_features,
            max_length=max_length,
            num_beams=num_beams,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            early_stopping=True,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            do_sample=temperature > 0
        )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0], 
            skip_special_tokens=True
        )
        
        return generated_text
    
    @torch.no_grad()
    def generate_batch(
        self,
        image_paths: List[Path],
        max_length: int = 256,
        **generation_kwargs
    ) -> List[str]:
        """Generate reports for a batch of images"""
        reports = []
        
        for image_path in tqdm(image_paths, desc="Generating reports"):
            try:
                report = self.generate_report(
                    image_path,
                    max_length=max_length,
                    **generation_kwargs
                )
                reports.append(report)
            except Exception as e:
                logger.error(f"Error generating report for {image_path}: {e}")
                reports.append("")
        
        return reports


def generate_for_dataset(
    generator: ReportGenerator,
    metadata_path: Path,
    image_dir: Path,
    output_path: Path,
    **generation_kwargs
):
    """Generate reports for entire dataset"""
    logger.info(f"Loading dataset from {metadata_path}")
    df = pd.read_csv(metadata_path)
    
    # Get image paths
    image_paths = [image_dir / row['image_id'] for _, row in df.iterrows()]
    
    # Generate reports
    logger.info(f"Generating reports for {len(image_paths)} images...")
    generated_reports = generator.generate_batch(image_paths, **generation_kwargs)
    
    