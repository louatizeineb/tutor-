import pandas as pd
import spacy
from negspacy.negation import Negex
from pathlib import Path
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_labels(data_dir="./data/organized"):
    """
    Analyze dataset using NegEx to distinguish between Positive and Negative findings.
    """
    
    # 1. Setup Spacy + NegEx
    print("Loading Spacy model...")
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        print("Error: en_core_web_sm not found. Run: python -m spacy download en_core_web_sm")
        return

    # Define common medical entities to look for
    # (Simplified CheXpert list)
    conditions = {
        "Pneumonia": ["pneumonia", "consolidation", "infiltrate"],
        "Cardiomegaly": ["cardiomegaly", "enlarged heart", "heart size"],
        "Effusion": ["effusion", "fluid"],
        "Pneumothorax": ["pneumothorax"],
        "Edema": ["edema", "congestion"],
        "Atelectasis": ["atelectasis"],
        "Fracture": ["fracture"],
        "Nodule": ["nodule", "mass", "opacity"],
        "Normal": ["no acute", "clear", "normal", "unremarkable"]
    }
    
    # Add entity ruler to identify these terms
    ruler = nlp.add_pipe("entity_ruler")
    patterns = []
    for label, terms in conditions.items():
        for term in terms:
            patterns.append({"label": label, "pattern": term})
    ruler.add_patterns(patterns)
    
    # Add NegEx
    nlp.add_pipe("negex", config={"ent_types": list(conditions.keys())})
    
    # 2. Load Data
    data_path = Path(data_dir)
    train_csv = data_path / "train" / "train_metadata.csv"
    
    if not train_csv.exists():
        print(f"Error: Could not find {train_csv}")
        return

    print(f"Loading {train_csv}...")
    df = pd.read_csv(train_csv)
    df['findings'] = df['findings'].fillna('')
    df['impression'] = df['impression'].fillna('')
    
    # 3. Process Reports
    results = []
    
    print(f"Analyzing {len(df)} reports...")
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        # Combine findings and impression
        text = f"{row['findings']} {row['impression']}".lower()
        
        doc = nlp(text)
        
        row_result = {'image_id': row['image_id']}
        
        # Initialize all as 0 (Negative/Not Mentioned)
        for condition in conditions.keys():
            row_result[condition] = 0
            
        # Check entities
        has_positive_finding = False
        
        for e in doc.ents:
            if e.label_ in conditions:
                # e._.negex is True if negated
                if not e._.negex:
                    row_result[e.label_] = 1
                    if e.label_ != "Normal":
                        has_positive_finding = True
        
        # Logic for "Normal" class
        # If no positive findings were found, check if "Normal" was explicitly mentioned
        # OR if the report is just empty/short
        if not has_positive_finding:
            if row_result['Normal'] == 1:
                # Explicitly normal
                pass 
            else:
                # Implicitly normal (no findings mentioned)
                row_result['Normal'] = 1
        else:
            # If there are positive findings, it's not Normal
            row_result['Normal'] = 0
            
        results.append(row_result)
        
    # 4. Create Label DataFrame
    label_df = pd.DataFrame(results)
    
    # Save labels
    output_path = data_path / "train" / "train_labels_chexbert.csv"
    label_df.to_csv(output_path, index=False)
    print(f"✅ Saved labels to {output_path}")
    
    # 5. Analysis
    print("\n" + "="*40)
    print("TRUE LABEL DISTRIBUTION (NegEx Corrected)")
    print("="*40)
    print(f"{'Condition':<20} | {'Count':<10} | {'%':<10}")
    print("-" * 46)
    
    total = len(label_df)
    stats = label_df.drop('image_id', axis=1).sum().sort_values(ascending=False)
    
    for condition, count in stats.items():
        percentage = (count / total) * 100
        print(f"{condition:<20} | {count:<10} | {percentage:.1f}%")
        
    return label_df

if __name__ == "__main__":
    analyze_labels()
