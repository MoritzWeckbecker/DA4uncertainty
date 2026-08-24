"""Two Moons dataset with a relocated, decorrelated sparse patch (see config.py)."""

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.datasets import make_moons

from config import N_SAMPLES, NOISE, SEED, SPARSE_PATCH

BOUNDARY_WIDTH = 0.3


def make_dataset(seed: int = SEED):
    X, y = make_moons(n_samples=N_SAMPLES, noise=NOISE, random_state=seed)
    in_patch = (
        (X[:, 0] >= SPARSE_PATCH["x_min"]) & (X[:, 0] <= SPARSE_PATCH["x_max"]) &
        (X[:, 1] >= SPARSE_PATCH["y_min"]) & (X[:, 1] <= SPARSE_PATCH["y_max"])
    )
    keep = ~in_patch
    X_train = X[keep]
    y_train = y[keep]
    return X_train, y_train, X, y


class TwoMoonsDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def make_grid(grid_size=150):
    xs = np.linspace(-1.5, 2.5, grid_size)
    ys = np.linspace(-1.2, 1.5, grid_size)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return grid, xx, yy
