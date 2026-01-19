import argparse
import torch
from torch.utils.data import DataLoader

from datasets import ShanghaiTechDataset
from datasets.transform import (
    Compose,
    ResizeShortestSide,
    CenterCrop,
    FilterOutOfBoundsPoints,
    NormalizeImageOnly,
)
from utils import collate_fn
from models import P2PNet

# On importe le train + losses/metrics depuis losses.py
from losses import train as train_model


def build_dataloaders(batch_size=8):
    train_transforms = Compose([
        ResizeShortestSide(224),
        CenterCrop(224),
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
        transforms=train_transforms
    )

    test_dataset = ShanghaiTechDataset(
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

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    return train_dataset, train_loader, test_loader


def run_test(batch_size=8, num_queries=800, model_path="best.pth"):
    train_dataset, train_loader, test_loader = build_dataloaders(batch_size=batch_size)

    # Créer le modèle
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = P2PNet(backbone="resnet50", pretrained=True, num_queries=num_queries).to(device)
    
    # Charger les poids entraînés si disponibles
    import os
    if os.path.exists(model_path):
        print(f"Loading trained weights from {model_path}...")
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"[OK] Weights loaded")
    else:
        print(f"WARNING: {model_path} not found - using random weights!")

    print(f"\nModèle créé avec {sum(p.numel() for p in model.parameters())} paramètres")

    # Tester sur un batch du test set
    print("\n=== Test du modèle sur test set ===")
    images_batch, targets_batch = next(iter(test_loader))
    images_batch = images_batch.to(device)
    
    with torch.no_grad():
        predictions = model(images_batch)
        print(f"Predictions shape: {predictions.shape}")  # [B, Q, 3]
        print(
            f"Predictions range: x=[{predictions[:,:,0].min():.3f}, {predictions[:,:,0].max():.3f}], "
            f"y=[{predictions[:,:,1].min():.3f}, {predictions[:,:,1].max():.3f}], "
            f"conf=[{predictions[:,:,2].min():.3f}, {predictions[:,:,2].max():.3f}]"
        )

    # Test seuils via predict()
    print("\n=== Résultats par seuil de confiance ===")
    thr = 0.5
    filtered_preds = model.predict(images_batch, confidence_threshold=thr)
    print(f"\n--- Seuil conf > {thr} ---")
    for i, preds in enumerate(filtered_preds):
        gt_count = len(targets_batch[i])
        pred_count = len(preds)
        print(f"  Image {i}: {pred_count} prédits vs {gt_count} réels")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["test", "train"], default="test")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_queries", type=int, default=800)
    args = parser.parse_args()

    if args.mode == "test":
        run_test(batch_size=8, num_queries=800, model_path="best.pth")
    else:
        # train() vient de losses.py
        train_model(
            num_epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            num_queries=args.num_queries,
        )


if __name__ == "__main__":
    main()

