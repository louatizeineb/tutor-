import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
import re

def analyze_distribution(data_dir: str = "./data/organized"):
    """Analyze the distribution of findings in the training set."""
    
    data_path = Path(data_dir)
    train_csv = data_path / "train" / "train_metadata.csv"
    
    if not train_csv.exists():
        print(f"Error: Could not find {train_csv}")
        return

    print(f"Loading {train_csv}...")
    df = pd.read_csv(train_csv)
    
    # Fill NaN values
    df['findings'] = df['findings'].fillna('')
    
    # Define common pathology keywords
    pathologies = {
        'Normal': ['no acute', 'no active', 'clear', 'normal', 'unremarkable'],
        'Pneumonia': ['pneumonia', 'consolidation', 'infiltrate'],
        'Cardiomegaly': ['cardiomegaly', 'enlarged heart', 'heart size'],
        'Effusion': ['effusion', 'fluid'],
        'Pneumothorax': ['pneumothorax'],
        'Edema': ['edema', 'congestion'],
        'Atelectasis': ['atelectasis'],
        'Fracture': ['fracture'],
        'Nodule/Mass': ['nodule', 'mass', 'opacity']
    }
    
    stats = Counter()
    total_samples = len(df)
    
    print("\nAnalyzing findings...")
    
    # Check each report for keywords
    for text in df['findings']:
        text = text.lower()
        found_any = False
        
        # Check for normal first
        is_normal = False
        for keyword in pathologies['Normal']:
            if keyword in text:
                is_normal = True
                break
        
        if is_normal:
            stats['Normal'] += 1
            continue # Assume if it says normal, it's normal (simplification)
            
        # Check for other pathologies
        for pathology, keywords in pathologies.items():
            if pathology == 'Normal': continue
            
            for keyword in keywords:
                if keyword in text:
                    stats[pathology] += 1
                    found_any = True
                    break
        
        if not found_any and len(text) > 5:
             stats['Other/Unknown'] += 1
        elif len(text) <= 5:
             stats['Empty/Short'] += 1

    # Print Results
    print("\n" + "="*40)
    print(f"DISTRIBUTION ANALYSIS (N={total_samples})")
    print("="*40)
    print(f"{'Condition':<20} | {'Count':<10} | {'%':<10}")
    print("-" * 46)
    
    for condition, count in stats.most_common():
        percentage = (count / total_samples) * 100
        print(f"{condition:<20} | {count:<10} | {percentage:.1f}%")
    
    print("-" * 46)
    
    # Calculate Imbalance Ratio
    normal_count = stats['Normal']
    abnormal_count = total_samples - normal_count - stats['Empty/Short']
    
    if abnormal_count > 0:
        ratio = normal_count / abnormal_count
        print(f"\nNormal vs Abnormal Ratio: {ratio:.2f}:1")
        if ratio > 2:
            print("⚠️  WARNING: Significant Class Imbalance Detected!")
            print("   The model is likely overfitting to the 'Normal' class.")
    
    return stats

if __name__ == "__main__":
    analyze_distribution()
