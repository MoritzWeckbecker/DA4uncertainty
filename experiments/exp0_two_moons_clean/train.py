"""Train MLP ensemble + MC Dropout model on the clean-patch Two Moons variant."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    HIDDEN_DIMS, NUM_CLASSES, DROPOUT, NUM_EPOCHS, BATCH_SIZE, LR,
    WEIGHT_DECAY, SEED, N_ENSEMBLE, CKPT_DIR,
)
from dataset import make_dataset, TwoMoonsDataset
from src.models import MLP

DEVICE = torch.device("cpu")   # tiny model/dataset -- CPU is fast, GPUs busy elsewhere


def train_one(seed: int) -> MLP:
    torch.manual_seed(seed)
    X, y, _, _ = make_dataset(seed=SEED)
    ds = TwoMoonsDataset(X, y)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=True)
    model = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.CrossEntropyLoss()

    for _ in range(NUM_EPOCHS):
        model.train()
        for x_b, y_b in loader:
            x_b, y_b = x_b.to(DEVICE), y_b.to(DEVICE)
            opt.zero_grad()
            crit(model(x_b), y_b).backward()
            opt.step()
    return model


def train():
    os.makedirs(CKPT_DIR, exist_ok=True)
    print(f"Training {N_ENSEMBLE} ensemble members (CPU)...")
    for i in range(N_ENSEMBLE):
        model = train_one(seed=SEED + i)
        path = os.path.join(CKPT_DIR, f"model_{i}.pt")
        torch.save(model.state_dict(), path)
        print(f"  [{i+1}/{N_ENSEMBLE}] saved -> {path}")

    import shutil
    shutil.copy(os.path.join(CKPT_DIR, "model_0.pt"), os.path.join(CKPT_DIR, "mc_model.pt"))
    print("Done.")


if __name__ == "__main__":
    train()
