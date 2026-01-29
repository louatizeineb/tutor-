import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from train_decoder import load_vision_encoder, EncoderConfig

def check_encoder_collapse(
    data_dir="./data/organized",
    checkpoint_path="./checkpoints/best_model.pt",
    num_samples=10
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. Load Encoder
    try:
        encoder = load_vision_encoder(Path(checkpoint_path), device)
        encoder.eval()
    except Exception as e:
        print(f"Failed to load encoder: {e}")
        return

    # 2. Load Images
    df = pd.read_csv(Path(data_dir) / "train" / "train_metadata.csv")
    
    # Pick random samples
    samples = df.sample(num_samples)
    image_paths = [Path(data_dir) / "train" / "images" / row['image_id'] for _, row in samples.iterrows()]
    
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    images = []
    for p in image_paths:
        img = Image.open(p).convert('RGB')
        images.append(transform(img))
    
    batch = torch.stack(images).to(device)

    # 3. Get Embeddings
    print(f"\nExtracting features for {num_samples} images...")
    with torch.no_grad():
        # The ImageEncoder returns [B, num_patches, embed_dim]
        # We want to check the global representation (mean pooling or CLS if available)
        # For this check, we'll mean pool the patch embeddings
        features = encoder(batch) # [B, 196, 768]
        global_features = features.mean(dim=1) # [B, 768]
        
        # Normalize
        global_features = F.normalize(global_features, p=2, dim=1)

    # 4. Compute Pairwise Cosine Similarity
    print("Computing similarity matrix...")
    sim_matrix = torch.mm(global_features, global_features.t()).cpu().numpy()
    
    # 5. Analysis
    avg_sim = (np.sum(sim_matrix) - num_samples) / (num_samples * (num_samples - 1))
    min_sim = np.min(sim_matrix)
    max_sim = np.max(sim_matrix[~np.eye(sim_matrix.shape[0], dtype=bool)]) # Max off-diagonal
    
    print("\n" + "="*40)
    print("ENCODER DIAGNOSTICS")
    print("="*40)
    print(f"Average Pairwise Similarity: {avg_sim:.4f}")
    print(f"Min Similarity:              {min_sim:.4f}")
    print(f"Max Similarity:              {max_sim:.4f}")
    print("-" * 40)
    
    if avg_sim > 0.95:
        print("🔴 CRITICAL: ENCODER COLLAPSE DETECTED")
        print("   The encoder is outputting nearly identical vectors for all images.")
        print("   The decoder cannot learn from this.")
    elif avg_sim > 0.85:
        print("🟠 WARNING: High Similarity")
        print("   The encoder features are very clustered. Discrimination is poor.")
    else:
        print("🟢 Encoder seems healthy (features are distinct).")
        print("   The issue might be in the Cross-Attention mechanism.")

    # 6. Check Variance
    std_dev = global_features.std(dim=0).mean().item()
    print(f"\nFeature Standard Deviation:  {std_dev:.6f}")
    if std_dev < 1e-4:
        print("🔴 Features have near-zero variance!")

if __name__ == "__main__":
    check_encoder_collapse()
