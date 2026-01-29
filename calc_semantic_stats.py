
import csv
import json
import statistics
import sys
from pathlib import Path

def main():
    csv_path = Path("evaluation_results/semantic_metrics_medical.csv")
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        sys.exit(1)

    similarities = []
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                if 'semantic_similarity' in row and row['semantic_similarity']:
                    similarities.append(float(row['semantic_similarity']))
            except ValueError:
                continue

    if not similarities:
        print("No similarity scores found.")
        sys.exit(1)

    mean_sim = statistics.mean(similarities)
    std_sim = statistics.stdev(similarities) if len(similarities) > 1 else 0.0

    print(f"Count: {len(similarities)}")
    print(f"Mean Semantic Similarity: {mean_sim:.4f}")
    print(f"Std Dev: {std_sim:.4f}")
    print(f"Min: {min(similarities):.4f}")
    print(f"Max: {max(similarities):.4f}")

    # Update metrics.json
    metrics_path = Path("evaluation_results/metrics_medical.json")
    if metrics_path.exists():
        try:
            with open(metrics_path, 'r') as f:
                metrics = json.load(f)
            
            metrics['Semantic_Cosine_Similarity'] = mean_sim
            
            with open(metrics_path, 'w') as f:
                json.dump(metrics, f, indent=2)
            print(f"Updated {metrics_path}")
        except Exception as e:
            print(f"Failed to update metrics json: {e}")

if __name__ == "__main__":
    main()
