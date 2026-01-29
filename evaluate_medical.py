
"""
Medical Report Generation Model Evaluation (BioGPT Version)
Author: louatizeineb
Date: 2026-01-03
Description: Evaluate trained BioGPT decoder with comprehensive NLG metrics
"""

import os
import sys
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformers import BioGptTokenizer

# NLG Metrics
try:
    from nltk.translate.bleu_score import corpus_bleu, sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    import nltk
    # Download required NLTK data
    try:
        nltk.data.find('wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: NLTK not available. Install with: pip install nltk")

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("Warning: rouge-score not available. Install with: pip install rouge-score")

try:
    from pycocoevalcap.cider.cider import Cider
    CIDER_AVAILABLE = True
except ImportError:
    CIDER_AVAILABLE = False
    print("Warning: pycocoevalcap not available. Install with: pip install pycocoevalcap")

# Import model components from MEDICAL decoder script
from train_decoder_medical import (
    DecoderConfig,
    ReportGenerationDataset,
    ReportDecoder,
    load_vision_encoder
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation_medical.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ReportEvaluator:
    """Comprehensive evaluator for medical report generation"""
    
    def __init__(
        self,
        image_encoder,
        decoder: ReportDecoder,
        tokenizer: BioGptTokenizer,
        device: torch.device,
        max_length: int = 256
    ):
        self.image_encoder = image_encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length
        
        # Set to eval mode
        self.image_encoder.eval()
        self.decoder.eval()
        
        # Initialize scorers
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ['rouge1', 'rouge2', 'rougeL'],
                use_stemmer=True
            )

    def generate_report(self, image: torch.Tensor, classifier=None, labels_list=None) -> str:
        image = image.to(self.device)
        
        # 1. Predict Tags (if classifier provided)
        tags_str = "Normal"
        if classifier is not None and labels_list is not None:
            if image.dim() == 3:
                img_input = image.unsqueeze(0)
            else:
                img_input = image
                
            logits = classifier(img_input)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int().cpu().numpy()[0]
            
            found_tags = [labels_list[i] for i, p in enumerate(preds) if p == 1]
            if found_tags:
                tags_str = ", ".join(found_tags)
        
        # 2. Construct Prompt
        prompt = f"Tags: {tags_str}. Report:"
        
        # Encode image
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image_features = self.image_encoder(image)
        
        # Encode prompt
        encoded = self.tokenizer(prompt, return_tensors='pt').to(self.device)
        input_ids = encoded.input_ids
        attention_mask = encoded.attention_mask
        
        # Generate with BioGPT
        outputs = self.decoder.biogpt.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,  # Pass explicit mask
            encoder_hidden_states=image_features,
            max_length=self.max_length,
            min_length=20,
            num_beams=5,
            early_stopping=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            repetition_penalty=1.5,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
            do_sample=False
        )
        
        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0], 
            skip_special_tokens=True
        )
        
        # Remove the prompt from the output
        if prompt in generated_text:
            generated_text = generated_text.replace(prompt, "").strip()
            
        return generated_text

    @torch.no_grad()
    def generate_reports_batch(
        self, 
        dataloader: DataLoader, 
        classifier=None, 
        labels_list=None
    ) -> Tuple[List[str], List[str]]:
        predictions = []
        references = []
        
        logger.info("Generating reports...")
        for batch in tqdm(dataloader, desc="Generating"):
            images = batch['image']
            input_ids = batch['input_ids']
            
            for i in range(images.size(0)):
                # Generate prediction
                pred_text = self.generate_report(
                    images[i], 
                    classifier=classifier, 
                    labels_list=labels_list
                )
                predictions.append(pred_text)
                
                # Get reference
                ref_text = self.tokenizer.decode(
                    input_ids[i],
                    skip_special_tokens=True
                )
                if "Report:" in ref_text:
                    ref_text = ref_text.split("Report:")[-1].strip()
                    
                references.append(ref_text)
        
        return predictions, references
    
    def compute_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        if not NLTK_AVAILABLE:
            return {}
        
        pred_tokens = [pred.split() for pred in predictions]
        ref_tokens = [[ref.split()] for ref in references]
        
        smoothing = SmoothingFunction().method1
        
        bleu1 = corpus_bleu(ref_tokens, pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothing)
        bleu2 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothing)
        bleu3 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothing)
        bleu4 = corpus_bleu(ref_tokens, pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)
        
        return {
            'BLEU-1': bleu1,
            'BLEU-2': bleu2,
            'BLEU-3': bleu3,
            'BLEU-4': bleu4
        }
    
    def compute_meteor(self, predictions: List[str], references: List[str]) -> float:
        if not NLTK_AVAILABLE:
            return 0.0
        
        scores = []
        for pred, ref in zip(predictions, references):
            score = meteor_score([ref.split()], pred.split())
            scores.append(score)
        
        return np.mean(scores)
    
    def compute_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        if not ROUGE_AVAILABLE:
            return {}
        
        rouge1_scores = []
        rouge2_scores = []
        rougeL_scores = []
        
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rouge2_scores.append(scores['rouge2'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)
        
        return {
            'ROUGE-1': np.mean(rouge1_scores),
            'ROUGE-2': np.mean(rouge2_scores),
            'ROUGE-L': np.mean(rougeL_scores)
        }
    
    def compute_cider(self, predictions: List[str], references: List[str]) -> float:
        if not CIDER_AVAILABLE:
            return 0.0
        
        gts = {i: [ref] for i, ref in enumerate(references)}
        res = {i: [pred] for i, pred in enumerate(predictions)}
        
        cider_scorer = Cider()
        score, _ = cider_scorer.compute_score(gts, res)
        
        return score
    
    def compute_perplexity(self, dataloader: DataLoader) -> float:
        total_loss = 0
        total_tokens = 0
        
        logger.info("Computing perplexity...")
        for batch in tqdm(dataloader, desc="Perplexity"):
            images = batch['image'].to(self.device)
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            image_features = self.image_encoder(images)
            
            # Forward pass using decoder wrapper
            outputs = self.decoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_hidden_states=image_features,
                labels=input_ids
            )
            
            total_loss += outputs.loss.item() * attention_mask.sum().item()
            total_tokens += attention_mask.sum().item()
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        return perplexity

    def compute_medical_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        medical_terms = [
            'normal', 'abnormal', 'opacity', 'consolidation', 'effusion',
            'pneumonia', 'cardiomegaly', 'edema', 'atelectasis', 'pneumothorax',
            'nodule', 'mass', 'fracture', 'enlarged', 'clear'
        ]
        
        term_precision = []
        term_recall = []
        
        for pred, ref in zip(predictions, references):
            pred_lower = pred.lower()
            ref_lower = ref.lower()
            
            pred_terms = [term for term in medical_terms if term in pred_lower]
            ref_terms = [term for term in medical_terms if term in ref_lower]
            
            if len(pred_terms) > 0:
                precision = len(set(pred_terms) & set(ref_terms)) / len(pred_terms)
                term_precision.append(precision)
            
            if len(ref_terms) > 0:
                recall = len(set(pred_terms) & set(ref_terms)) / len(ref_terms)
                term_recall.append(recall)
        
        avg_precision = np.mean(term_precision) if term_precision else 0.0
        avg_recall = np.mean(term_recall) if term_recall else 0.0
        f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall) if (avg_precision + avg_recall) > 0 else 0.0
        
        return {
            'Medical_Term_Precision': avg_precision,
            'Medical_Term_Recall': avg_recall,
            'Medical_Term_F1': f1
        }
    
    def evaluate(
        self, 
        dataloader: DataLoader, 
        classifier=None, 
        labels_list=None,
        save_predictions: bool = False
    ) -> Dict[str, float]:
        predictions, references = self.generate_reports_batch(
            dataloader, 
            classifier=classifier, 
            labels_list=labels_list
        )
        
        logger.info(f"Generated {len(predictions)} predictions")
        
        metrics = {}
        metrics.update(self.compute_bleu(predictions, references))
        metrics['METEOR'] = self.compute_meteor(predictions, references)
        metrics.update(self.compute_rouge(predictions, references))
        metrics['CIDEr'] = self.compute_cider(predictions, references)
        metrics.update(self.compute_medical_metrics(predictions, references))
        metrics['Perplexity'] = self.compute_perplexity(dataloader)
        
        if save_predictions:
            results = []
            for pred, ref in zip(predictions, references):
                results.append({
                    'prediction': pred,
                    'reference': ref
                })
            
            df = pd.DataFrame(results)
            output_path = Path('./evaluation_results/predictions_medical.csv')
            output_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(output_path, index=False)
            logger.info(f"💾 Predictions saved to {output_path}")
            
        return metrics


def load_decoder_checkpoint(checkpoint_path: Path, config: DecoderConfig, device: torch.device) -> ReportDecoder:
    logger.info(f"Loading decoder from {checkpoint_path}")
    import pathlib
    torch.serialization.add_safe_globals([pathlib.WindowsPath])
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    decoder = ReportDecoder(config).to(device)
    decoder.load_state_dict(checkpoint['decoder_state_dict'])
    
    logger.info("✅ Decoder loaded successfully")
    return decoder


def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"🔥 Device: {device}")
    
    config_path = Path(args.decoder_checkpoint).parent / "config.json"
    if config_path.exists():
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        config = DecoderConfig(**config_dict)
    else:
        logger.warning("Config not found, using defaults")
        config = DecoderConfig()
    
    logger.info("Loading BioGPT tokenizer...")
    tokenizer = BioGptTokenizer.from_pretrained("microsoft/BioGPT")
    tokenizer.pad_token = tokenizer.eos_token
    
    logger.info("Creating test dataset...")
    test_dataset = ReportGenerationDataset(
        metadata_path=Path(args.data_dir) / "test" / "test_metadata.csv",
        image_dir=Path(args.data_dir) / "test" / "images",
        tokenizer=tokenizer,
        max_length=config.max_length,
        image_size=config.image_size
    )
    
    logger.info(f"✅ Test dataset: {len(test_dataset)} samples")
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 to fix multiprocessing MemoryError on Windows
        pin_memory=True
    )
    
    logger.info("Loading models...")
    image_encoder = load_vision_encoder(config.encoder_checkpoint, device)
    decoder = load_decoder_checkpoint(Path(args.decoder_checkpoint), config, device)
    
    # Load Classifier (Optional)
    classifier = None
    labels_list = None
    classifier_path = Path("checkpoints/best_classifier.pt")
    
    if classifier_path.exists():
        logger.info(f"Loading classifier from {classifier_path}")
        from train_classifier import Classifier
        label_path = config.data_dir / "train" / "train_labels_chexbert.csv"
        if label_path.exists():
            df = pd.read_csv(label_path)
            labels_list = df.columns.drop('image_id').tolist()
            classifier = Classifier(num_classes=len(labels_list)).to(device)
            classifier.load_state_dict(torch.load(classifier_path, map_location=device))
            classifier.eval()
            logger.info(f"✅ Classifier loaded ({len(labels_list)} classes)")
    
    evaluator = ReportEvaluator(
        image_encoder=image_encoder,
        decoder=decoder,
        tokenizer=tokenizer,
        device=device,
        max_length=config.max_length
    )
    
    metrics = evaluator.evaluate(
        test_loader, 
        classifier=classifier, 
        labels_list=labels_list,
        save_predictions=args.save_predictions
    )
    
    logger.info("\n" + "=" * 60)
    logger.info("EVALUATION RESULTS (BioGPT)")
    logger.info("=" * 60)
    
    for metric_name, value in metrics.items():
        logger.info(f"{metric_name:30s}: {value:.4f}")
    
    output_path = Path('./evaluation_results/metrics_medical.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"\n💾 Metrics saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate medical report generation model (BioGPT)")
    parser.add_argument("--data_dir", type=str, default="./data/organized")
    parser.add_argument("--decoder_checkpoint", type=str,
                       default="./decoder_medical_checkpoints/best_decoder_biogpt.pt")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--save_predictions", action="store_true")
    
    args = parser.parse_args()
    main(args)
