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
from data.DataAugmentation import DataAugmentation
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
import torch.optim as optim
from tqdm import tqdm

def hungarian_loss(pred_points, gt_points, lambda_loc=1.0, lambda_conf=1.0):
    """
    pred_points: [num_queries, 3] -> (x, y, confidence)
    gt_points: [num_gt, 2] -> (x, y)
    """
    if len(gt_points) == 0:
        return torch.sum(pred_points[:,2])  # juste la confidence si pas de GT

    pred_xy = pred_points[:, :2]
    pred_conf = pred_points[:, 2]

    gt_xy = gt_points[:, :2]

    # Cost matrix: distances entre prédictions et GT
    # detach() juste pour linear_sum_assignment
    cost_matrix = torch.cdist(pred_xy, gt_xy).detach().cpu().numpy()

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # Loss location en tensor PyTorch
    loc_loss = torch.sum(torch.norm(pred_xy[row_ind] - gt_xy[col_ind].to(pred_xy.device), dim=1))

    # Confidence loss (sigmoid + BCE-like)
    conf_loss = torch.sum((pred_conf[row_ind] - 1)**2) + torch.sum(pred_conf.sum() - pred_conf[row_ind].sum())

    total_loss = lambda_loc * loc_loss + lambda_conf * conf_loss
    return total_loss

# Pipeline P2PNet pour l'entraînement
train_transforms = Compose([
    ResizeShortestSide(224),                                            # Étape 1: Resize côté court à 224
    CenterCrop(224),                                                    # Étape 2: Crop centre 224x224
    lambda img, pts: (DataAugmentation.random_augmentation(img), pts),  # Étape 2.5: Augmentation dynamique aléatoire
    FilterOutOfBoundsPoints(),                                          # Étape 3: Filtrer points invalides
    NormalizeImageOnly(                                                 # Étape 4: Normaliser image seulement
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
    root_dir=".data/ShanghaiTech",
    part="A",
    split="train",
    transforms=train_transforms
)

test_dataset = ShanghaiTechDataset(
    root_dir=".data/ShanghaiTech",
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
"""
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
    print(f"Image {i}: shape={img.shape}, heads={len(target)}")"""

# ---- Modèle ----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = P2PNet(backbone='resnet50', pretrained=True, num_queries=500)
model = model.to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ---- Entraînement ----
num_epochs = 20
train_losses, val_errors = [], []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images = images.to(device)
        optimizer.zero_grad()
        preds = model(images)  # [batch, num_queries, 3]

        batch_loss = 0.0
        for b in range(len(targets)):
            gt_pts = targets[b].to(device)
            batch_loss += hungarian_loss(preds[b], gt_pts)
        batch_loss /= len(targets)
        batch_loss.backward()
        optimizer.step()
        running_loss += batch_loss.item()
    train_losses.append(running_loss / len(train_loader))

    # ---- Validation ----
    model.eval()
    total_error = 0
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            preds = model.predict(images, confidence_threshold=0.5)
            for b in range(len(targets)):
                total_error += abs(len(preds[b]) - len(targets[b]))
    val_errors.append(total_error / len(test_dataset))
    print(f"Epoch {epoch+1}: train_loss={train_losses[-1]:.4f}, val_error={val_errors[-1]:.2f}")

# ---- Graphiques ----
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.xlabel('Epoch')
plt.ylabel('Hungarian Loss')
plt.title('Évolution de la perte')
plt.legend()

plt.subplot(1,2,2)
plt.plot(val_errors, label='Erreur moyenne par image', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Erreur moyenne')
plt.title('Évolution des erreurs sur validation')
plt.legend()
plt.show()

"""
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
total_loss = 0
for i, preds in enumerate(filtered_preds):
    gt_count = len(targets_batch[i])
    pred_count = len(preds)
    print(f"  Image {i}: {pred_count} prédits vs {gt_count} réels")
    total_loss += abs(pred_count - gt_count)
print(f"Erreur moyenne de tête par image: {total_loss / len(filtered_preds):.2f}")"""