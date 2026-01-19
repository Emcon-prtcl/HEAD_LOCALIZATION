#!/usr/bin/env python
"""Script pour tester le modèle entraîné"""

import torch
import os
from torch.utils.data import DataLoader
from datasets import ShanghaiTechDataset
from datasets.transform import Compose, ResizeShortestSide, CenterCrop, FilterOutOfBoundsPoints, NormalizeImageOnly
from models import P2PNet
from utils import collate_fn

def test_trained_model(model_path="best.pth", batch_size=4, num_queries=800):
    """Tester le modèle entraîné sur le test set"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Charger le dataset de test
    val_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
        FilterOutOfBoundsPoints(),
        NormalizeImageOnly(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    
    val_dataset = ShanghaiTechDataset(
        root_dir=".",
        part="A",
        split="test",
        transforms=val_transforms,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    
    # Charger le modèle entraîné
    model = P2PNet(
        backbone="resnet50",
        pretrained=True,
        num_queries=num_queries,
    ).to(device)
    
    if os.path.exists(model_path):
        print(f"[OK] Loading weights from {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"[ERROR] {model_path} not found!")
        return
    
    model.eval()
    
    # Évaluer sur plusieurs seuils
    thresholds = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    
    for thr in thresholds:
        mae = 0.0
        n = 0
        
        with torch.no_grad():
            for images, targets in val_loader:
                images = images.to(device)
                preds = model(images)
                scores = preds[..., 2]  # (B, Q)
                
                pred_counts = (scores > thr).sum(dim=1).cpu().float()
                gt_counts = torch.tensor([len(t) for t in targets], dtype=torch.float32)
                
                mae += (pred_counts - gt_counts).abs().sum().item()
                n += len(gt_counts)
        
        avg_mae = mae / n
        print(f"MAE@{thr:.2f}: {avg_mae:.2f}")

if __name__ == "__main__":
    test_trained_model()
