import os
import sys
import json
import logging
import shutil
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm
from datasets import load_dataset
from huggingface_hub import login
from sklearn.model_selection import train_test_split


# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    dataset_name: str = "itsanmolgupta/mimic-cxr-dataset"
    output_dir: Path = Path("./data")
    image_size: Tuple[int, int] = (512, 512)
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    num_workers: int = 8
    max_samples: Optional[int] = None  
    jpeg_quality: int = 90
    
    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        assert self.train_split + self.val_split + self.test_split == 1.0, \
            "Splits must sum to 1.0"


class DatasetProcessor:
    """High-performance dataset processor"""
    
    def __init__(self, config: DataConfig):
        self.config = config
        self.dataset = None
        
    def authenticate_huggingface(self):
        token = os.environ.get("HF_TOKEN")
        
        if not token:
            logger.error("❌ HF_TOKEN not found in environment variables")
            logger.info("Please run: export HF_TOKEN='your_token_here'")
            raise ValueError("HF_TOKEN not set")
        
        try:
            login(token=token)
            logger.info("✅ HuggingFace authentication successful")
        except Exception as e:
            logger.error(f"❌ Authentication failed: {e}")
            raise
    
    def load_dataset(self):
        """Load dataset from HuggingFace"""
        logger.info(f"Loading dataset: {self.config.dataset_name}")
        
        dataset = load_dataset(self.config.dataset_name)
        self.dataset = dataset['train']
        
        if self.config.max_samples:
            self.dataset = self.dataset.select(range(self.config.max_samples))
            logger.info(f"⚠️ Limited to {self.config.max_samples} samples for testing")
        
        logger.info(f"✅ Loaded {len(self.dataset)} samples")
        return self.dataset
    
    def process_single_sample(self, args: Tuple) -> Optional[Dict]:
        """Process a single sample (for parallel execution)"""
        idx, sample, save_dir = args
        
        try:
            # Save image with optimized compression
            img_path = save_dir / f"img_{idx:06d}.jpg"
            image = sample['image']
            
            # Resize to target size
            if image.size != self.config.image_size:
                image = image.resize(
                    self.config.image_size, 
                    Image.Resampling.LANCZOS
                )
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Save with optimization
            image.save(
                img_path, 
                'JPEG', 
                quality=self.config.jpeg_quality, 
                optimize=True
            )
            
            return {
                'image_id': img_path.name,
                'findings': sample.get('findings', ''),
                'impression': sample.get('impression', ''),
                'index': idx
            }
        except Exception as e:
            logger.error(f"Error processing sample {idx}: {e}")
            return None
    
    def save_images_parallel(self, save_dir: Path) -> pd.DataFrame:
        """Save images in parallel with progress tracking"""
        save_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(
            f"Saving images to {save_dir} "
            f"(parallel: {self.config.num_workers} workers)"
        )
         
        # Prepare arguments
        args_list = [
            (idx, sample, save_dir) 
            for idx, sample in enumerate(self.dataset)
        ]
        
        # Process in parallel
        records = []
        with ThreadPoolExecutor(max_workers=self.config.num_workers) as executor:
            futures = {
                executor.submit(self.process_single_sample, args): args[0] 
                for args in args_list
            }
            
            with tqdm(total=len(args_list), desc="Processing images") as pbar:
                for future in as_completed(futures):
                    result = future.result()
                    if result:
                        records.append(result)
                    pbar.update(1)
        
        # Create DataFrame
        df = pd.DataFrame(records)
        df = df.sort_values('index').reset_index(drop=True)
        
        logger.info(f"✅ Saved {len(df)} images successfully")
        return df
    
    def split_dataset(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Split dataset into train/val/test"""
        # First split: train vs (val+test)
        train_df, temp_df = train_test_split(
            df, 
            test_size=(self.config.val_split + self.config.test_split),
            random_state=42
        )
        
        # Second split: val vs test
        val_size = self.config.val_split / (
            self.config.val_split + self.config.test_split
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - val_size),
            random_state=42
        )
        
        splits = {
            'train': train_df,
            'val': val_df,
            'test': test_df
        }
        
        for split_name, split_df in splits.items():
            logger.info(f"{split_name}: {len(split_df)} samples")
        
        return splits
    
    def organize_splits(
        self, 
        df: pd.DataFrame, 
        splits: Dict[str, pd.DataFrame]
    ) -> Path:
        """Organize images into train/val/test directories"""
        base_dir = self.config.output_dir / "organized"
        
        for split_name, split_df in splits.items():
            # Create directories
            split_img_dir = base_dir / split_name / "images"
            split_img_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy images
            logger.info(f"Organizing {split_name} split...")
            for _, row in tqdm(
                split_df.iterrows(), 
                total=len(split_df), 
                desc=split_name
            ):
                src = self.config.output_dir / "images" / row['image_id']
                dst = split_img_dir / row['image_id']
                if src.exists():
                    shutil.copy2(src, dst)
            
            # Save metadata
            metadata_path = base_dir / split_name / f"{split_name}_metadata.csv"
            split_df.to_csv(metadata_path, index=False)
            logger.info(f"✅ Saved {split_name} metadata to {metadata_path}")
        
        logger.info(f"✅ Dataset organized in {base_dir}")
        return base_dir
    
    def compute_statistics(self, df: pd.DataFrame) -> Dict:
        """Compute dataset statistics"""
        stats = {
            'total_samples': len(df),
            'image_size': self.config.image_size,
            'avg_findings_length': float(df['findings'].str.len().mean()),
            'avg_impression_length': float(df['impression'].str.len().mean()),
            'max_findings_length': int(df['findings'].str.len().max()),
            'max_impression_length': int(df['impression'].str.len().max()),
            'empty_findings': int(df['findings'].str.strip().eq('').sum()),
            'empty_impressions': int(df['impression'].str.strip().eq('').sum()),
        }
        return stats
    
    def run_pipeline(self) -> Path:
        """Run complete data pipeline"""
        logger.info("🚀 Starting data pipeline...")
        
        # Step 1: Authenticate
        self.authenticate_huggingface()
        
        # Step 2: Load dataset
        self.load_dataset()
        
        # Step 3: Save images in parallel
        images_dir = self.config.output_dir / "images"
        df = self.save_images_parallel(images_dir)
        
        # Step 4: Compute statistics
        stats = self.compute_statistics(df)
        stats_path = self.config.output_dir / "dataset_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        logger.info(f"📊 Statistics saved to {stats_path}")
        
        # Step 5: Split dataset
        splits = self.split_dataset(df)
        
        # Update stats with split sizes
        for split_name, split_df in splits.items():
            stats[f'{split_name}_samples'] = len(split_df)
        
        # Step 6: Organize into directories
        organized_dir = self.organize_splits(df, splits)
        
        # Save updated stats
        with open(organized_dir / "dataset_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        # Save config
        config_path = organized_dir / "data_config.json"
        with open(config_path, 'w') as f:
            json.dump(asdict(self.config), f, indent=2, default=str)
        
        logger.info("\n" + "="*60)
        logger.info("✅ DATA PIPELINE COMPLETE")
        logger.info("="*60)
        logger.info(f"Output directory: {organized_dir}")
        logger.info(f"Train: {stats['train_samples']} samples")
        logger.info(f"Val: {stats['val_samples']} samples")
        logger.info(f"Test: {stats['test_samples']} samples")
        
        return organized_dir


def main():
    """Main entry point"""
    # Create config
    config = DataConfig(
        output_dir=Path("./data"),
        max_samples=None,  # Set to e.g., 1000 for testing
        num_workers=8
    )
    
    # Run pipeline
    processor = DatasetProcessor(config)
    output_dir = processor.run_pipeline()
    
    logger.info(f"\n✨ Data ready at: {output_dir}")


if __name__ == "__main__":
    main()