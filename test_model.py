#!/usr/bin/env python
"""Test complet du modèle entraîné"""

import torch
import os
from torch.utils.data import DataLoader
from datasets import ShanghaiTechDataset
from datasets.transform import Compose, ResizeShortestSide, CenterCrop, FilterOutOfBoundsPoints, NormalizeImageOnly
from models import P2PNet
from utils import collate_fn

def test_model_comprehensive():
    """Test complet avec multiples seuils et images"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    
    # Charger dataset
    val_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
        FilterOutOfBoundsPoints(),
        NormalizeImageOnly(),
    ])
    
    val_dataset = ShanghaiTechDataset(
        root_dir=".",
        part="A",
        split="test",
        transforms=val_transforms,
    )
    
    val_loader = DataLoader(val_dataset, batch_size=8, collate_fn=collate_fn)
    
    # Charger modèle
    model = P2PNet(backbone="resnet50", pretrained=True, num_queries=800).to(device)
    
    if os.path.exists("best.pth"):
        print("[OK] Loading best.pth")
        model.load_state_dict(torch.load("best.pth", map_location=device))
    else:
        print("[ERROR] best.pth not found!")
        return
    
    model.eval()
    
    # Évaluer par seuil
    thresholds = [0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
    
    print("=" * 70)
    print("EVALUATION PAR SEUIL DE CONFIANCE")
    print("=" * 70)
    
    results = {}
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            preds = model(images)
            scores = preds[..., 2]  # (B, Q)
            
            for thr in thresholds:
                if thr not in results:
                    results[thr] = {"mae": 0.0, "n": 0}
                
                pred_counts = (scores > thr).sum(dim=1).cpu().float()
                gt_counts = torch.tensor([len(t) for t in targets], dtype=torch.float32)
                
                mae_batch = (pred_counts - gt_counts).abs().sum().item()
                results[thr]["mae"] += mae_batch
                results[thr]["n"] += len(gt_counts)
    
    # Afficher résultats
    print(f"\n{'Threshold':<12} {'MAE':<10} {'Best at threshold'}")
    print("-" * 70)
    
    best_mae = float("inf")
    best_thr = None
    
    for thr in thresholds:
        avg_mae = results[thr]["mae"] / results[thr]["n"]
        print(f"{thr:<12.2f} {avg_mae:<10.2f}", end="")
        if avg_mae < best_mae:
            best_mae = avg_mae
            best_thr = thr
            print(" <-- BEST")
        else:
            print()
    
    print("-" * 70)
    print(f"\n[RESULT] Best MAE: {best_mae:.2f} at threshold {best_thr:.2f}")
    
    # Tester quelques images individuelles
    print("\n" + "=" * 70)
    print("EXEMPLES D'IMAGES")
    print("=" * 70)
    
    val_loader_small = DataLoader(val_dataset, batch_size=1, collate_fn=collate_fn)
    
    with torch.no_grad():
        for idx, (images, targets) in enumerate(val_loader_small):
            if idx >= 5:  # Seulement 5 exemples
                break
            
            images = images.to(device)
            preds = model(images)
            scores = preds[0, :, 2]  # (Q,)
            
            gt_count = len(targets[0])
            print(f"\nImage {idx}: GT={gt_count}")
            
            for thr in [0.3, 0.5, 0.7]:
                pred_count = (scores > thr).sum().item()
                error = abs(pred_count - gt_count)
                print(f"  Threshold {thr}: {pred_count} (error={error})")

if __name__ == "__main__":
    test_model_comprehensive()
