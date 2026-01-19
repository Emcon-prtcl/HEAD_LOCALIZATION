import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment

from datasets import ShanghaiTechDataset
from datasets.transform import (
    Compose,
    ResizeShortestSide,
    CenterCrop,
    FilterOutOfBoundsPoints,
    NormalizeImageOnly,
    RandomHorizontalFlip,
)
from models import P2PNet
from utils import collate_fn


# ==========================
#  DATALOADERS
# ==========================

def get_dataloaders(batch_size: int = 4):
    """Crée les DataLoaders train / val pour ShanghaiTech Part A."""
    train_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
        RandomHorizontalFlip(p=0.5),
        FilterOutOfBoundsPoints(),
        NormalizeImageOnly(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
        FilterOutOfBoundsPoints(),
        NormalizeImageOnly(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = ShanghaiTechDataset(
        root_dir=".",
        part="A",
        split="train",
        transforms=train_transforms,
    )

    val_dataset = ShanghaiTechDataset(
        root_dir=".",
        part="A",
        split="test",
        transforms=val_transforms,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    return train_loader, val_loader


# ==========================
#  FOCAL LOSS (CONF)
# ==========================

def focal_loss(pred: torch.Tensor, target: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0):
    """
    Focal Loss sur probabilités (pred dans [0,1]).
    Pénalise fortement les mauvaises prédictions.
    """
    pred = pred.clamp(1e-6, 1.0 - 1e-6)
    bce = -(target * torch.log(pred) + (1.0 - target) * torch.log(1.0 - pred))
    pt = torch.where(target == 1.0, pred, 1.0 - pred)
    # gamma=2.0 rend la loss beaucoup plus punitive pour les hard examples
    loss = alpha * (1.0 - pt).pow(gamma) * bce
    return loss.mean()


# ==========================
#  SOFT MATCHING LOSS
# ==========================

def soft_matching_loss(
    predictions: torch.Tensor,
    targets,
    image_size=(224, 224),
):
    """
    Loss simple basée sur le matching mou (soft matching).
    Plus facile à optimiser que Hungarian.
    """
    device = predictions.device
    B, Q, _ = predictions.shape
    H, W = image_size

    total_loc_loss = 0.0
    total_conf_loss = 0.0
    n_images = 0

    for b in range(B):
        pred = predictions[b]  # [Q, 3]
        gt = targets[b]        # [N, 2] (pixels)

        if gt.numel() == 0:
            # Pas de têtes : force toutes les confiances à 0
            conf_pred = pred[:, 2]
            conf_loss = F.mse_loss(conf_pred, torch.zeros_like(conf_pred))
            total_conf_loss += conf_loss
            n_images += 1
            continue

        gt = gt.to(device)
        N = gt.shape[0]
        Q_batch = pred.shape[0]

        # Coordonnées en pixels
        x_pred = pred[:, 0] * W
        y_pred = pred[:, 1] * H
        x_gt = gt[:, 0]
        y_gt = gt[:, 1]

        # Distance matrix [Q, N]
        x_pred_exp = x_pred.unsqueeze(1).expand(Q_batch, N)
        y_pred_exp = y_pred.unsqueeze(1).expand(Q_batch, N)
        x_gt_exp = x_gt.unsqueeze(0).expand(Q_batch, N)
        y_gt_exp = y_gt.unsqueeze(0).expand(Q_batch, N)

        dist = torch.sqrt((x_pred_exp - x_gt_exp) ** 2 + (y_pred_exp - y_gt_exp) ** 2 + 1e-8)

        # Soft assignment : utiliser les distances comme poids
        # Plus close = plus de chance d'être une vraie tête
        sigma = 30.0  # Écart-type en pixels (ajustable)
        soft_assignment = torch.exp(-(dist ** 2) / (2 * sigma ** 2))  # [Q, N]

        # Maximum soft assignment par query
        max_soft, max_idx = torch.max(soft_assignment, dim=1)  # [Q]

        # Confidence loss : encourager les hautes confiances pour les vraies têtes
        conf_pred = pred[:, 2].clamp(1e-6, 1.0 - 1e-6)
        
        # Target confiance = max soft assignment
        target_conf = max_soft
        
        # Loss : MSE entre confidence et soft assignment
        conf_loss = F.mse_loss(conf_pred, target_conf)
        total_conf_loss += conf_loss

        # Localisation loss : encourager les queries proches des têtes
        # à prédire la bonne localisation
        for q in range(Q_batch):
            if max_soft[q] > 0.1:  # Seulement si suffisamment proche
                matched_gt_idx = max_idx[q]
                gt_x = x_gt[matched_gt_idx]
                gt_y = y_gt[matched_gt_idx]
                
                pred_x = x_pred[q]
                pred_y = y_pred[q]
                
                loc_loss_q = F.mse_loss(
                    torch.stack([pred_x, pred_y]),
                    torch.stack([gt_x, gt_y])
                )
                total_loc_loss += loc_loss_q * max_soft[q]  # Pondérer par confiance

        n_images += 1

    if n_images == 0:
        return torch.tensor(0.0, device=device)

    avg_loc_loss = total_loc_loss / max(1, Q_batch * n_images)
    avg_conf_loss = total_conf_loss / n_images

    return avg_loc_loss + avg_conf_loss


# ==========================
#  COUNT LOSS (optionnelle)
# ==========================

def count_loss(predictions: torch.Tensor, targets, scale: float = 500.0):
    """
    MAE sur le nombre de têtes via somme des confiances (bruitée tant que conf mal calibrée).
    On l'utilise avec un faible poids + warmup.
    """
    scores = predictions[..., 2]          # (B, Q)
    pred_counts = scores.sum(dim=1)       # (B,)

    gt_counts = torch.tensor(
        [len(t) for t in targets],
        dtype=torch.float32,
        device=predictions.device,
    )

    return F.l1_loss(pred_counts / scale, gt_counts / scale)


# ==========================
#  HUNGARIAN LOSS (LOC + CONF)
# ==========================

def hungarian_loss_batch(
    predictions: torch.Tensor,
    targets,
    image_size=(224, 224),
    lambda_conf: float = 1.0,
    lambda_loc: float = 5.0,
    focal_alpha: float = 0.75,
    focal_gamma: float = 2.0,
):
    """
    Hungarian loss amélioré :
    - matching sur distance (pixels)
    - loc loss = MSE sur coords (pour forte pénalité)
    - conf loss = Focal Loss
    """
    device = predictions.device
    B, Q, _ = predictions.shape
    H, W = image_size

    total_loc_loss = 0.0
    total_conf_loss = 0.0
    n_matched = 0
    n_images = 0

    norm = torch.tensor([W, H], device=device, dtype=torch.float32)

    for b in range(B):
        pred = predictions[b]  # [Q, 3]
        gt = targets[b]        # [N, 2] (pixels)

        x_pred = pred[:, 0] * W
        y_pred = pred[:, 1] * H
        conf_pred = pred[:, 2].clamp(1e-6, 1.0 - 1e-6)

        # --- Pas de tête ---
        if gt.numel() == 0:
            target_conf = torch.zeros_like(conf_pred)
            conf_loss = focal_loss(conf_pred, target_conf, alpha=focal_alpha, gamma=focal_gamma)
            total_conf_loss += conf_loss
            n_images += 1
            continue

        # --- Têtes présentes ---
        gt = gt.to(device)
        x_gt = gt[:, 0]
        y_gt = gt[:, 1]
        N = gt.shape[0]

        # Coût : distance euclidienne
        x_pred_exp = x_pred.unsqueeze(1).expand(Q, N)
        y_pred_exp = y_pred.unsqueeze(1).expand(Q, N)
        x_gt_exp = x_gt.unsqueeze(0).expand(Q, N)
        y_gt_exp = y_gt.unsqueeze(0).expand(Q, N)

        dist = torch.sqrt((x_pred_exp - x_gt_exp) ** 2 + (y_pred_exp - y_gt_exp) ** 2 + 1e-8)

        # Hungarian assignment
        row_ind, col_ind = linear_sum_assignment(dist.detach().cpu().numpy())

        # Separer les matched et unmatched
        M = len(row_ind)
        
        # --- MATCHED POINTS ---
        if M > 0:
            matched_pred_xy_px = torch.stack([x_pred[row_ind], y_pred[row_ind]], dim=-1)  # [M,2]
            matched_gt_xy_px = torch.stack([x_gt[col_ind], y_gt[col_ind]], dim=-1)        # [M,2]
            
            # Location loss en pixels (pas normalisé) - force stronger penalty
            loc_loss_matched = F.mse_loss(matched_pred_xy_px, matched_gt_xy_px)
            total_loc_loss += loc_loss_matched
            n_matched += M

        # --- UNMATCHED QUERIES ---
        unmatched_idx = [i for i in range(Q) if i not in row_ind]
        
        # --- CONFIDENCE LOSS ---
        target_conf = torch.zeros_like(conf_pred)
        target_conf[row_ind] = 1.0  # Matched queries -> high confidence
        
        conf_loss = focal_loss(conf_pred, target_conf, alpha=focal_alpha, gamma=focal_gamma)
        total_conf_loss += conf_loss
        n_images += 1

    if n_images == 0:
        return torch.tensor(0.0, device=device)

    # Normaliser
    if n_matched > 0:
        avg_loc_loss = total_loc_loss / n_matched
    else:
        avg_loc_loss = torch.tensor(0.0, device=device)
    
    avg_conf_loss = total_conf_loss / n_images

    return lambda_loc * avg_loc_loss + lambda_conf * avg_conf_loss


# ==========================
#  ÉVALUATION (MAE par seuil)
# ==========================

def evaluate_mae_threshold(model, loader, device, thr=0.5):
    """
    MAE sur le COUNT via nombre de points dont conf > thr.
    Beaucoup plus stable que sum(conf) tant que la calibration est imparfaite.
    """
    model.eval()
    mae = 0.0
    n = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            preds = model(images)
            scores = preds[..., 2]  # (B, Q)

            pred_counts = (scores > thr).sum(dim=1).cpu().float()
            gt_counts = torch.tensor([len(t) for t in targets], dtype=torch.float32)

            mae += (pred_counts - gt_counts).abs().sum().item()
            n += len(gt_counts)

    return mae / n


# ==========================
#  TRAIN
# ==========================

def train(num_epochs: int = 20, lr: float = 1e-4, batch_size: int = 4, num_queries: int = 800):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    print("Loading dataloaders...", flush=True)
    train_loader, val_loader = get_dataloaders(batch_size=batch_size)
    print(f"[OK] Dataloaders loaded", flush=True)

    print("Creating model...", flush=True)
    model = P2PNet(
        backbone="resnet50",
        pretrained=True,
        num_queries=num_queries,
    ).to(device)
    print(f"[OK] Model created", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Scheduler : réduire le LR si la perte ne diminue pas
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    best_mae = float("inf")

    for epoch in range(1, num_epochs + 1):
        print(f"\n[Epoch {epoch}/{num_epochs}] Starting training...", flush=True)
        model.train()
        running_loss = 0.0
        n_samples = 0

        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            preds = model(images)

            # Hungarian loss
            loss = hungarian_loss_batch(
                preds, targets, image_size=(224, 224),
                lambda_conf=1.0, lambda_loc=5.0,
                focal_alpha=0.75, focal_gamma=2.0
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            n_samples += images.size(0)
            
            if (batch_idx + 1) % 10 == 0:
                print(f"  Batch {batch_idx + 1}/{len(train_loader)}, loss={loss.item():.4f}", flush=True)

        train_loss = running_loss / max(1, n_samples)

        # Validation : MAE@seuils
        print(f"[Epoch {epoch}/{num_epochs}] Computing validation metrics...", flush=True)
        mae_05 = evaluate_mae_threshold(model, val_loader, device, thr=0.50)
        mae_055 = evaluate_mae_threshold(model, val_loader, device, thr=0.55)
        mae_06 = evaluate_mae_threshold(model, val_loader, device, thr=0.60)

        val_mae = min(mae_05, mae_055, mae_06)
        scheduler.step(train_loss)

        print(
            f"[Epoch {epoch}/{num_epochs}] train_loss={train_loss:.4f} | "
            f"val_MAE@0.50={mae_05:.2f}  val_MAE@0.55={mae_055:.2f}  val_MAE@0.60={mae_06:.2f}",
            flush=True
        )

        # Sauvegarde du meilleur modèle
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), "best.pth")
            print(f"[BEST] Best model saved (best_MAE={best_mae:.2f})", flush=True)

    torch.save(model.state_dict(), "p2pnet_count_only.pth")
    print("[OK] Final model saved to p2pnet_count_only.pth", flush=True)


if __name__ == "__main__":
    # Train avec les bons paramètres
    train(num_epochs=20, lr=1e-4, batch_size=4, num_queries=800)
