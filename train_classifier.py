import os
import torch
import torch.nn as nn
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from PIL import Image
from tqdm.auto import tqdm
from sklearn.metrics import roc_auc_score
import numpy as np

# Import VisionEncoder from train_encoders
from train_encoders import VisionEncoder

class CheXbertDataset(Dataset):
    def __init__(self, image_dir, label_csv, transform=None):
        self.image_dir = Path(image_dir)
        self.df = pd.read_csv(label_csv)
        self.transform = transform
        
        # Get label columns (exclude image_id)
        self.labels = self.df.columns.drop('image_id').tolist()
        print(f"Training on {len(self.labels)} classes: {self.labels}")
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_dir / row['image_id']
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = torch.zeros(3, 224, 224)
            
        # Get labels as float tensor
        labels = torch.tensor(row[self.labels].values.astype(np.float32))
        
        return image, labels

class Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Use the same ViT backbone
        self.encoder = VisionEncoder("google/vit-base-patch16-224-in21k", 768)
        
        # Replace projection with classifier head
        self.classifier = nn.Linear(768, num_classes)
        
    def forward(self, x):
        # Get features from ViT (CLS token)
        outputs = self.encoder.vit(pixel_values=x)
        features = outputs.last_hidden_state[:, 0, :] # CLS token
        logits = self.classifier(features)
        return logits

def train_classifier():
    # Config
    BATCH_SIZE = 32
    EPOCHS = 5
    LR = 1e-4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Paths
    data_dir = Path("./data/organized")
    train_labels = data_dir / "train" / "train_labels_chexbert.csv"
    
    # Transforms
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Dataset
    print("Creating dataset...")
    dataset = CheXbertDataset(
        image_dir=data_dir / "train" / "images",
        label_csv=train_labels,
        transform=transform
    )
    
    # Split train/val (since we don't have val labels generated yet, split train)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Model
    model = Classifier(num_classes=len(dataset.labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.BCEWithLogitsLoss() # Multi-label loss
    
    # Training Loop
    print("Starting training...")
    best_auc = 0
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        # Validation
        model.eval()
        val_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                all_preds.append(torch.sigmoid(logits).cpu().numpy())
                all_labels.append(labels.cpu().numpy())
                
        all_preds = np.vstack(all_preds)
        all_labels = np.vstack(all_labels)
        
        # Compute AUC
        try:
            auc = roc_auc_score(all_labels, all_preds, average='macro')
        except:
            auc = 0.5
            
        print(f"Epoch {epoch+1} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f} | AUC: {auc:.4f}")
        
        # Save best
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), "checkpoints/best_classifier.pt")
            print("Saved best model")

if __name__ == "__main__":
    train_classifier()
