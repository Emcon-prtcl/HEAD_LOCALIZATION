import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import ShanghaiTechDataset
from datasets.transform import (
    Compose,
    ResizeShortestSide,
    CenterCrop,
    FilterOutOfBoundsPoints,
    NormalizeImageOnly
)
from models import P2PNet           
from utils import collate_fn  
from scipy.optimize import linear_sum_assignment
     


def get_dataloaders(batch_size=4):
    train_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
        FilterOutOfBoundsPoints(),
        NormalizeImageOnly(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
        FilterOutOfBoundsPoints(),
        NormalizeImageOnly(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    train_dataset = ShanghaiTechDataset(
        root_dir=".",
        part="A",
        split="train",
        transforms=train_transforms
    )

    val_dataset = ShanghaiTechDataset(
        root_dir=".",
        part="A",
        split="test",
        transforms=val_transforms
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader


def count_loss(predictions, targets, scale=100.0):

    scores = predictions[..., 2]          # (B, Q)
    pred_counts = scores.sum(dim=1)      # (B,)

    gt_counts = torch.tensor(
        [len(t) for t in targets],
        dtype=torch.float32,
        device=predictions.device
    )

    # Normalisation des counts (ex : 200 personnes → 2.0)
    pred_norm = pred_counts / scale
    gt_norm   = gt_counts   / scale

    # L1 loss = MAE
    return F.l1_loss(pred_norm, gt_norm)


def evaluate_mae(model, loader, device):
    model.eval()
    mae = 0.0
    n = 0

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            preds = model(images)
            scores = preds[..., 2]
            pred_counts = scores.sum(dim=1).cpu()

            gt_counts = torch.tensor(
                [len(t) for t in targets],
                dtype=torch.float32
            )

            mae += (pred_counts - gt_counts).abs().sum().item()
            n += len(gt_counts)

    return mae / n

def hungarian_loss_batch(predictions, targets, image_size=(224, 224)):
    """
    Loss Hungarian simple sur un batch.
    - predictions : [B, Q, 3]  (x_norm, y_norm, conf)
    - targets : liste de GT, chaque élément est un tensor [N_i, 2] (x_px, y_px)
    - image_size : (H, W) de l'image après transforms (224x224 chez toi)
    """
    B, Q, _ = predictions.shape
    H, W = image_size

    total_loc_loss = 0.0
    total_conf_loss = 0.0
    n_images = 0

    for b in range(B):
        pred = predictions[b]                 # [Q, 3]
        gt = targets[b]                       # [N, 2] (en pixels)

        if gt.numel() == 0:
            # pas de têtes dans l'image : on pousse conf → 0
            conf = pred[:, 2]
            conf_loss = F.binary_cross_entropy(conf, torch.zeros_like(conf))
            total_conf_loss += conf_loss
            n_images += 1
            continue

        # 1) remettre les coords prédits en pixels
        x_pred = pred[:, 0] * W
        y_pred = pred[:, 1] * H
        conf_pred = pred[:, 2]

        # 2) coords GT
        x_gt = gt[:, 0]
        y_gt = gt[:, 1]

        # 3) matrice de coût [Q, N] = distance L2
        Qn = pred.shape[0]
        N = gt.shape[0]

        # (Q, 1) et (1, N) pour broadcast
        x_pred_exp = x_pred.unsqueeze(1).expand(Qn, N)
        y_pred_exp = y_pred.unsqueeze(1).expand(Qn, N)
        x_gt_exp = x_gt.unsqueeze(0).expand(Qn, N)
        y_gt_exp = y_gt.unsqueeze(0).expand(Qn, N)

        dist = torch.sqrt((x_pred_exp - x_gt_exp) ** 2 + (y_pred_exp - y_gt_exp) ** 2)  # [Q, N]

        # 4) Hungarian matching (sur CPU, c’est ok)
        cost_matrix = dist.detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # On ne garde que min(Q, N) matches
        num_matches = min(len(row_ind), gt.shape[0])
        row_ind = row_ind[:num_matches]
        col_ind = col_ind[:num_matches]

        # 5) Loss de localisation sur les matches
        matched_pred_xy = torch.stack([x_pred[row_ind], y_pred[row_ind]], dim=-1)   # [M, 2]
        matched_gt_xy = torch.stack([x_gt[col_ind], y_gt[col_ind]], dim=-1)         # [M, 2]

        loc_loss = F.l1_loss(matched_pred_xy, matched_gt_xy)

        # 6) Loss sur la confiance :
        #    - les matched → target_conf = 1
        #    - le reste → target_conf = 0
        target_conf = torch.zeros_like(conf_pred)
        target_conf[row_ind] = 1.0

        conf_loss = F.binary_cross_entropy(conf_pred, target_conf)

        total_loc_loss += loc_loss
        total_conf_loss += conf_loss
        n_images += 1

    if n_images == 0:
        return torch.tensor(0.0, device=predictions.device)

    return (total_loc_loss + total_conf_loss) / n_images


def train(num_epochs=5, lr=1e-4, batch_size=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_loader, val_loader = get_dataloaders(batch_size=batch_size)

    model = P2PNet(backbone="resnet50", pretrained=True, num_queries=500).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for images, targets in train_loader:
            images = images.to(device)

            preds = model(images)   # (B, Q, 3)

            # 🔥 Loss utilisée pour l'entraînement
            loss = hungarian_loss_batch(preds, targets, image_size=(224, 224))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            n_samples += images.size(0)

        train_loss = running_loss / n_samples
        val_mae = evaluate_mae(model, val_loader, device)

        print(f"[Epoch {epoch}/{num_epochs}] "
            f"train_loss = {train_loss:.4f}  |  val_MAE = {val_mae:.2f}")

    torch.save(model.state_dict(), "p2pnet_count_only.pth")
    print("✅ Modèle sauvegardé dans p2pnet_count_only.pth")



if __name__ == "__main__":
    train(num_epochs=5, lr=1e-4, batch_size=4)



