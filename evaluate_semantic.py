
import os
import sys
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from tqdm.auto import tqdm
from pathlib import Path
import logging
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

class SemanticEvaluator:
    def __init__(self, model_name="emilyalsentzer/Bio_ClinicalBERT", device=None, batch_size=32):
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = batch_size
        
        logger.info(f"Loading semantic model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    def get_embeddings(self, texts):
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            
            # Tokenize
            encoded_input = self.tokenizer(
                batch_texts, 
                padding=True, 
                truncation=True, 
                max_length=512, 
                return_tensors='pt'
            ).to(self.device)
            
            # Compute token embeddings
            with torch.no_grad():
                model_output = self.model(**encoded_input)
                
            # Perform pooling. In this case, mean pooling is often better than CLS for semantic similarity
            # but CLS is also fine for BERT models trained for classification. 
            # Bio_ClinicalBERT is often used with CLS, but mean pooling is generally robust for sentence embeddings.
            
            # Let's use Mean Pooling
            token_embeddings = model_output.last_hidden_state
            attention_mask = encoded_input['attention_mask']
            
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
            
            # Normalize embeddings
            embeddings = F.normalize(embeddings, p=2, dim=1)
            all_embeddings.append(embeddings.cpu())
            
        return torch.cat(all_embeddings, dim=0)

    def evaluate(self, predictions, references):
        logger.info(f"Computing embeddings for {len(predictions)} pairs...")
        
        pred_embeddings = self.get_embeddings(predictions)
        ref_embeddings = self.get_embeddings(references)
        
        # Compute Cosine Similarity
        cosine_sim = F.cosine_similarity(pred_embeddings, ref_embeddings)
        
        return cosine_sim.numpy()

def main():
    parser = argparse.ArgumentParser(description="Evaluate semantic similarity of predictions")
    parser.add_argument("--input_file", type=str, default="./evaluation_results/predictions.csv",
                        help="Path to predictions.csv")
    parser.add_argument("--output_file", type=str, default="./evaluation_results/semantic_metrics.csv",
                        help="Path to save semantic metrics")
    parser.add_argument("--model_name", type=str, default="emilyalsentzer/Bio_ClinicalBERT",
                        help="HuggingFace model name")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Batch size for inference")
    
    args = parser.parse_args()
    
    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        return
    
    logger.info(f"Reading predictions from {input_path}")
    df = pd.read_csv(input_path)
    
    if 'prediction' not in df.columns or 'reference' not in df.columns:
        logger.error("CSV must contain 'prediction' and 'reference' columns")
        return
    
    # Fill NA just in case
    predictions = df['prediction'].fillna("").tolist()
    references = df['reference'].fillna("").tolist()
    
    evaluator = SemanticEvaluator(model_name=args.model_name, batch_size=args.batch_size)
    
    # Compute similarity
    similarities = evaluator.evaluate(predictions, references)
    
    # Add to dataframe
    df['semantic_similarity'] = similarities
    
    # Compute stats
    mean_sim = np.mean(similarities)
    std_sim = np.std(similarities)
    
    logger.info("="*40)
    logger.info(f"Semantic Similarity Results")
    logger.info("="*40)
    logger.info(f"Mean Cosine Similarity: {mean_sim:.4f}")
    logger.info(f"Std Dev: {std_sim:.4f}")
    logger.info(f"Min: {np.min(similarities):.4f}")
    logger.info(f"Max: {np.max(similarities):.4f}")
    
    # Save detailed results
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    logger.info(f"Detailed results saved to {output_path}")

    # Also append to the main metrics JSON if possible? 
    # For now, let's just create a new one or print it.
    metrics_json_path = input_path.parent / "metrics.json"
    if metrics_json_path.exists():
        try:
            with open(metrics_json_path, 'r') as f:
                metrics = json.load(f)
            
            metrics['Semantic_Cosine_Similarity'] = float(mean_sim)
            
            with open(metrics_json_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            logger.info(f"Updated {metrics_json_path} with new metric")
        except Exception as e:
            logger.warning(f"Could not update metrics.json: {e}")
            
    # Also create a small summary file just for this run
    summary = {
        "mean_similarity": float(mean_sim),
        "std_similarity": float(std_sim),
        "model": args.model_name
    }
    with open(input_path.parent / "semantic_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

if __name__ == "__main__":
    main()
