"""
Diagnostic Script for Decoder Analysis
Author: Antigravity AI Assistant
Date: 2025-11-27
Description: Analyze decoder behavior and cross-attention effectiveness
"""

import torch
import json
from pathlib import Path
from transformers import GPT2Tokenizer
from train_decoder import DecoderConfig, ReportDecoder, load_vision_encoder, ReportGenerationDataset
from torch.utils.data import DataLoader
import pandas as pd

def diagnose_decoder(decoder_checkpoint_path, data_dir):
    """Run diagnostic tests on the decoder"""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔥 Device: {device}\n")
    
    # Load config
    config_path = Path(decoder_checkpoint_path).parent / "config.json"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        config = DecoderConfig(**config_dict)
    else:
        config = DecoderConfig()
    
    # Load tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load models
    print("Loading models...")
    image_encoder = load_vision_encoder(config.encoder_checkpoint, device)
    
    checkpoint = torch.load(decoder_checkpoint_path, map_location=device)
    decoder = ReportDecoder(config).to(device)
    decoder.load_state_dict(checkpoint['decoder_state_dict'])
    
    image_encoder.eval()
    decoder.eval()
    
    # Load a test sample
    test_dataset = ReportGenerationDataset(
        metadata_path=Path(data_dir) / "test" / "test_metadata.csv",
        image_dir=Path(data_dir) / "test" / "images",
        tokenizer=tokenizer,
        max_length=config.max_length,
        image_size=config.image_size
    )
    
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    batch = next(iter(test_loader))
    
    image = batch['image'].to(device)
    reference = tokenizer.decode(batch['input_ids'][0], skip_special_tokens=True)
    
    print("=" * 80)
    print("DIAGNOSTIC TESTS")
    print("=" * 80)
    
    # Test 1: Check image encoder output
    print("\n📊 Test 1: Image Encoder Output")
    with torch.no_grad():
        image_features = image_encoder(image)
    print(f"   Shape: {image_features.shape}")
    print(f"   Mean: {image_features.mean().item():.4f}")
    print(f"   Std: {image_features.std().item():.4f}")
    print(f"   Min: {image_features.min().item():.4f}")
    print(f"   Max: {image_features.max().item():.4f}")
    
    # Test 2: Generate with image features
    print("\n📊 Test 2: Generation WITH Image Features")
    prompt = "Tags: Normal. Report:"
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    with torch.no_grad():
        outputs_with_image = decoder.gpt2.generate(
            input_ids=input_ids,
            encoder_hidden_states=image_features,
            max_length=128,
            num_beams=5,
            repetition_penalty=1.5,
            no_repeat_ngram_size=3
        )
    
    text_with_image = tokenizer.decode(outputs_with_image[0], skip_special_tokens=True)
    print(f"   Output: {text_with_image}")
    
    # Test 3: Generate WITHOUT image features (should be different!)
    print("\n📊 Test 3: Generation WITHOUT Image Features")
    with torch.no_grad():
        outputs_without_image = decoder.gpt2.generate(
            input_ids=input_ids,
            max_length=128,
            num_beams=5,
            repetition_penalty=1.5,
            no_repeat_ngram_size=3
        )
    
    text_without_image = tokenizer.decode(outputs_without_image[0], skip_special_tokens=True)
    print(f"   Output: {text_without_image}")
    
    # Test 4: Compare outputs
    print("\n📊 Test 4: Cross-Attention Effectiveness")
    if text_with_image == text_without_image:
        print("   ⚠️  WARNING: Outputs are IDENTICAL!")
        print("   ⚠️  Cross-attention may NOT be working properly!")
    else:
        print("   ✅ Outputs are different - cross-attention is active")
    
    # Test 5: Check training loss from checkpoint
    print("\n📊 Test 5: Training Information")
    if 'epoch' in checkpoint:
        print(f"   Epoch: {checkpoint['epoch']}")
    if 'train_loss' in checkpoint:
        print(f"   Final Train Loss: {checkpoint['train_loss']:.4f}")
    if 'val_loss' in checkpoint:
        print(f"   Final Val Loss: {checkpoint['val_loss']:.4f}")
    
    # Test 6: Reference comparison
    print("\n📊 Test 6: Reference Report")
    print(f"   Reference: {reference}")
    
    # Test 7: Check decoder configuration
    print("\n📊 Test 7: Decoder Configuration")
    print(f"   Cross-attention enabled: {decoder.gpt2.config.add_cross_attention}")
    print(f"   Is decoder: {decoder.gpt2.config.is_decoder}")
    print(f"   Hidden size: {decoder.gpt2.config.hidden_size}")
    
    # Test 8: Try different prompts
    print("\n📊 Test 8: Different Prompts")
    test_prompts = [
        "Tags: Cardiomegaly, Edema. Report:",
        "Tags: Pneumonia. Report:",
        "Tags: Atelectasis, Effusion. Report:"
    ]
    
    for prompt in test_prompts:
        input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = decoder.gpt2.generate(
                input_ids=input_ids,
                encoder_hidden_states=image_features,
                max_length=128,
                num_beams=3,
                repetition_penalty=1.5
            )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print(f"   Prompt: {prompt}")
        print(f"   Output: {text}\n")
    
    print("=" * 80)
    print("DIAGNOSIS COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    diagnose_decoder(
        decoder_checkpoint_path="./decoder_checkpoints/best_decoder.pt",
        data_dir="./data/organized"
    )
