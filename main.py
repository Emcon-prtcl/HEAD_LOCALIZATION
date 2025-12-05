from datasets import ShanghaiTechDataset
from datasets.transform import (
    Compose, 
    ResizeShortestSide, 
    CenterCrop, 
    FilterOutOfBoundsPoints,
    NormalizeImageOnly
)
from torch.utils.data import DataLoader
from utils import collate_fn
from models import P2PNet
import torch

# Pipeline P2PNet pour l'entraînement
train_transforms = Compose([
    ResizeShortestSide(224),           # Étape 1: Resize côté court à 224
    CenterCrop(224),                   # Étape 2: Crop centre 224x224
    FilterOutOfBoundsPoints(),         # Étape 3: Filtrer points invalides
    NormalizeImageOnly(                # Étape 4: Normaliser image seulement
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Pipeline pour validation/test (identique, pas d'augmentation)
val_transforms = Compose([
    ResizeShortestSide(224),
    CenterCrop(224),
    FilterOutOfBoundsPoints(),
    NormalizeImageOnly(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Créer les datasets
train_dataset = ShanghaiTechDataset(
    root_dir=".data",
    part="A",
    split="train",
    transforms=train_transforms
)

test_dataset = ShanghaiTechDataset(
    root_dir=".data",
    part="A",
    split="test",
    transforms=val_transforms
)

# Créer les dataloaders avec collate_fn personnalisée
train_loader = DataLoader(
    train_dataset, 
    batch_size=8, 
    shuffle=True,
    collate_fn=collate_fn  # Ajout de la fonction personnalisée
)

test_loader = DataLoader(
    test_dataset, 
    batch_size=8, 
    shuffle=False,
    collate_fn=collate_fn  # Ajout de la fonction personnalisée
)

# Tester le pipeline
print("=== Test d'un seul échantillon ===")
image, points = train_dataset[0]
print(f"Image shape: {image.shape}")      # Devrait être [3, 224, 224]
print(f"Points shape: {points.shape}")    # Devrait être [N, 2]
print(f"Number of heads: {len(points)}")

# Tester un batch
print("\n=== Test d'un batch ===")
images_batch, targets_batch = next(iter(train_loader))
print(f"Batch images shape: {images_batch.shape}")  # [8, 3, 224, 224]
print(f"Batch targets type: {type(targets_batch)}")  # <class 'list'>
print(f"Number of images in batch: {len(targets_batch)}")  # 8
print(f"Number of heads per image: {[len(t) for t in targets_batch]}")  # [N1, N2, ..., N8]

# Exemple d'itération sur un batch
print("\n=== Détails du batch ===")
for i, (img, target) in enumerate(zip(images_batch, targets_batch)):
    print(f"Image {i}: shape={img.shape}, heads={len(target)}")



# Créer le modèle
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = P2PNet(backbone='resnet50', pretrained=True, num_queries=500)
model = model.to(device)

print(f"Modèle créé avec {sum(p.numel() for p in model.parameters())} paramètres")

# Tester avec un batch
print("\n=== Test du modèle ===")
images_batch, targets_batch = next(iter(train_loader))
images_batch = images_batch.to(device)

# Forward pass
with torch.no_grad():
    predictions = model(images_batch)
    print(f"Predictions shape: {predictions.shape}")  # [8, 500, 3]
    print(f"Predictions range: x=[{predictions[:,:,0].min():.3f}, {predictions[:,:,0].max():.3f}], "
          f"y=[{predictions[:,:,1].min():.3f}, {predictions[:,:,1].max():.3f}], "
          f"conf=[{predictions[:,:,2].min():.3f}, {predictions[:,:,2].max():.3f}]")

# Prédiction avec filtrage
filtered_preds = model.predict(images_batch, confidence_threshold=0.5)
print(f"\nNombre de points détectés par image (conf > 0.5):")
for i, preds in enumerate(filtered_preds):
    gt_count = len(targets_batch[i])
    pred_count = len(preds)
    print(f"  Image {i}: {pred_count} prédits vs {gt_count} réels")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = P2PNet(backbone='resnet50', pretrained=True, num_queries=500)
model = model.to(device)

print(f"Modèle créé avec {sum(p.numel() for p in model.parameters())} paramètres")

# Tester avec un batch
print("\n=== Test du modèle ===")
images_batch, targets_batch = next(iter(train_loader))
images_batch = images_batch.to(device)

# Forward pass
with torch.no_grad():
    predictions = model(images_batch)
    print(f"Predictions shape: {predictions.shape}")  # [8, 500, 3]
    print(f"Predictions range: x=[{predictions[:,:,0].min():.3f}, {predictions[:,:,0].max():.3f}], "
          f"y=[{predictions[:,:,1].min():.3f}, {predictions[:,:,1].max():.3f}], "
          f"conf=[{predictions[:,:,2].min():.3f}, {predictions[:,:,2].max():.3f}]")

# Prédiction avec filtrage
filtered_preds = model.predict(images_batch, confidence_threshold=0.5)
print(f"\nNombre de points détectés par image (conf > 0.5):")
for i, preds in enumerate(filtered_preds):
    gt_count = len(targets_batch[i])
    pred_count = len(preds)
    print(f"  Image {i}: {pred_count} prédits vs {gt_count} réels")