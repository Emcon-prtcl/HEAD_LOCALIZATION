#!/usr/bin/env python
"""Script pour entraîner le modèle"""

from losses import train

if __name__ == "__main__":
    print("[START] Training P2PNet for 10 epochs...")
    train(num_epochs=10, lr=1e-4, batch_size=4, num_queries=800)
    print("[DONE] Training completed!")
