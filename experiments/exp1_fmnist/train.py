"""
Train an MLP on the Fashion-MNIST regions dataset and save a checkpoint.

Usage:
    uv run python experiments/exp1_fmnist/train.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from config import (
    HIDDEN_DIMS, NUM_CLASSES, NUM_EPOCHS, BATCH_SIZE, LR,
    WEIGHT_DECAY, SEED, CKPT_PATH, RESULTS_DIR, OOD_CLASSES,
)
from dataset import FMNISTRegions, get_test_dataset
from src.models import MLP

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds = FMNISTRegions(train=True)
    test_ds  = get_test_dataset()
    train_ds.summary()

    # Filter test set to trained classes only (OOD classes excluded from training)
    trained_classes = set(range(NUM_CLASSES)) - set(OOD_CLASSES)
    test_indices = [i for i, (_, y) in enumerate(test_ds) if int(y) in trained_classes]
    test_ds_trained = torch.utils.data.Subset(test_ds, test_indices)

    train_loader = DataLoader(train_ds,        batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds_trained, batch_size=512,        shuffle=False, num_workers=4, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = MLP(in_features=28*28, hidden_dims=HIDDEN_DIMS, num_classes=NUM_CLASSES).to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    criterion = nn.CrossEntropyLoss()

    # ── Training loop ─────────────────────────────────────────────────────────
    best_acc = 0.0
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(x)
            loss   = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(1) == y).sum().item()
            total      += len(y)
        scheduler.step()

        train_loss = total_loss / total
        train_acc  = correct / total

        # Eval on clean test set
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                correct += (model(x).argmax(1) == y).sum().item()
                total   += len(y)
        test_acc = correct / total

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "test_acc": test_acc,
            }, CKPT_PATH)

        print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
              f"loss {train_loss:.4f} | train acc {train_acc:.3f} | "
              f"test acc {test_acc:.3f}{' *' if test_acc == best_acc else ''}")

    print(f"\nBest test acc: {best_acc:.3f}  →  saved to {CKPT_PATH}")


if __name__ == "__main__":
    train()
