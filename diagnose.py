#!/usr/bin/env python
"""Diagnostic: Vérifier pourquoi les prédictions ne sont pas bonnes"""

import torch
from torch.utils.data import DataLoader
from datasets import ShanghaiTechDataset
from datasets.transform import Compose, ResizeShortestSide, CenterCrop, FilterOutOfBoundsPoints, NormalizeImageOnly
from models import P2PNet
from utils import collate_fn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}\n")

# 1. Vérifier les données
print("=" * 60)
print("1. VÉRIFIER LES DONNÉES")
print("=" * 60)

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

val_loader = DataLoader(val_dataset, batch_size=2, collate_fn=collate_fn)
images, targets = next(iter(val_loader))
images = images.to(device)

print(f"Image shape: {images.shape}")
print(f"Image min/max: [{images.min():.3f}, {images.max():.3f}]")
print(f"Target counts: {[len(t) for t in targets]}")

# 2. Vérifier le modèle non entraîné
print("\n" + "=" * 60)
print("2. MODÈLE NON ENTRAÎNÉ (poids aléatoires)")
print("=" * 60)

model = P2PNet(backbone="resnet50", pretrained=True, num_queries=800).to(device)
model.eval()

with torch.no_grad():
    preds = model(images)
    
print(f"Predictions shape: {preds.shape}")
print(f"x range: [{preds[:,:,0].min():.3f}, {preds[:,:,0].max():.3f}]")
print(f"y range: [{preds[:,:,1].min():.3f}, {preds[:,:,1].max():.3f}]")
print(f"conf range: [{preds[:,:,2].min():.3f}, {preds[:,:,2].max():.3f}]")
print(f"conf mean: {preds[:,:,2].mean():.3f}, std: {preds[:,:,2].std():.3f}")

scores = preds[..., 2]
for thr in [0.3, 0.5, 0.7]:
    count = (scores > thr).sum().item()
    print(f"  Points with conf > {thr}: {count} / {scores.numel()}")

# 3. Vérifier le modèle entraîné si disponible
print("\n" + "=" * 60)
print("3. MODÈLE ENTRAÎNÉ (si best.pth existe)")
print("=" * 60)

import os
if os.path.exists("best.pth"):
    model_trained = P2PNet(backbone="resnet50", pretrained=True, num_queries=800).to(device)
    model_trained.load_state_dict(torch.load("best.pth", map_location=device))
    model_trained.eval()
    
    with torch.no_grad():
        preds_trained = model_trained(images)
    
    print(f"Predictions shape: {preds_trained.shape}")
    print(f"x range: [{preds_trained[:,:,0].min():.3f}, {preds_trained[:,:,0].max():.3f}]")
    print(f"y range: [{preds_trained[:,:,1].min():.3f}, {preds_trained[:,:,1].max():.3f}]")
    print(f"conf range: [{preds_trained[:,:,2].min():.3f}, {preds_trained[:,:,2].max():.3f}]")
    print(f"conf mean: {preds_trained[:,:,2].mean():.3f}, std: {preds_trained[:,:,2].std():.3f}")
    
    scores_trained = preds_trained[..., 2]
    for thr in [0.3, 0.5, 0.7]:
        count = (scores_trained > thr).sum().item()
        print(f"  Points with conf > {thr}: {count} / {scores_trained.numel()}")
    
    # Comparaison
    print("\nComparaison predictions/targets:")
    for i in range(images.shape[0]):
        gt_count = len(targets[i])
        pred_count_03 = (preds_trained[i, :, 2] > 0.3).sum().item()
        pred_count_05 = (preds_trained[i, :, 2] > 0.5).sum().item()
        pred_count_07 = (preds_trained[i, :, 2] > 0.7).sum().item()
        print(f"  Image {i}: GT={gt_count:4d} | Pred@0.3={pred_count_03:4d} @0.5={pred_count_05:4d} @0.7={pred_count_07:4d}")
else:
    print("best.pth not found - train the model first!")
    print("\nRun: python run_training.py")

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)
