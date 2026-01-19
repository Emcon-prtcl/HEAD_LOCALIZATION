#!/usr/bin/env python
"""Test script pour entraîner sur 1 epoch"""

import torch
from losses import train

if __name__ == "__main__":
    print("Starting training test (1 epoch, batch_size=2)...")
    train(num_epochs=1, lr=1e-4, batch_size=2, num_queries=800)
    print("[OK] Training completed!")
