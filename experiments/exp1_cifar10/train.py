"""
Train ResNet-18 on the CIFAR-10 regions dataset and save a checkpoint.

Usage:
    uv run python experiments/exp1_cifar10/train.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from config import (
    NUM_CLASSES, NUM_EPOCHS, BATCH_SIZE, LR, MOMENTUM,
    WEIGHT_DECAY, SEED, CKPT_PATH, RESULTS_DIR, OOD_CLASSES,
)
from dataset import CIFAR10Regions, get_test_dataset

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds = CIFAR10Regions(train=True, augment=True)
    test_ds  = get_test_dataset()
    train_ds.summary()

    # Filter test set to trained classes only (OOD classes are unseen)
    trained_classes = set(range(NUM_CLASSES)) - set(OOD_CLASSES)
    test_indices    = [i for i, (_, y) in enumerate(test_ds) if int(y) in trained_classes]
    test_ds_trained = torch.utils.data.Subset(test_ds, test_indices)

    train_loader = DataLoader(train_ds,         batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds_trained,  batch_size=256,        shuffle=False, num_workers=4, pin_memory=True)

    # ── Model: ResNet-18 adapted for CIFAR-10 (32×32 input) ──────────────────
    model = resnet18(num_classes=NUM_CLASSES)
    # Replace the first conv to suit 32×32 images (standard CIFAR adaptation)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model = model.to(DEVICE)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.SGD(
        model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    # MultiStep LR: halve at epochs 25 and 40
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[25, 40], gamma=0.1)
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
