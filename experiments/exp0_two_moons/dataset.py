"""
Two Moons dataset with four engineered uncertainty regions.

Region A — Dense, well-separated   : low aleatoric, low epistemic
Region B — Dense, overlapping       : high aleatoric, low epistemic
Region C — Sparse/empty patch       : low aleatoric, high epistemic
Region D — Sparse AND noisy overlap : high aleatoric, high epistemic (emergent)

The boundary between A/B is determined by distance to the decision boundary
(points within `BOUNDARY_WIDTH` of x=0 on the original noiseless moons).
Region C is an explicit rectangular patch from which all training points are
deleted.  Region D arises naturally where the sparse patch overlaps the noisy
overlap zone — no explicit engineering needed.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.datasets import make_moons

from config import N_SAMPLES, NOISE, SEED, SPARSE_PATCH

BOUNDARY_WIDTH = 0.3   # half-width around x=0 that defines the overlap zone


def _region_label(x: np.ndarray, y: np.ndarray, in_sparse: np.ndarray) -> list[str]:
    near_boundary = np.abs(x[:, 0]) < BOUNDARY_WIDTH
    regions = []
    for i in range(len(x)):
        if in_sparse[i]:
            regions.append("sparse")
        elif near_boundary[i]:
            regions.append("noisy_boundary")   # high aleatoric
        else:
            regions.append("clean")             # low on both
    return regions


def make_dataset(seed: int = SEED):
    """
    Returns (X_train, y_train, regions_train, X_full, y_full)
    where X_full / y_full include the deleted sparse-patch points
    (useful for plotting the ground-truth data-generating process).
    """
    X, y = make_moons(n_samples=N_SAMPLES, noise=NOISE, random_state=seed)

    # Mark sparse patch
    in_patch = (
        (X[:, 0] >= SPARSE_PATCH["x_min"]) & (X[:, 0] <= SPARSE_PATCH["x_max"]) &
        (X[:, 1] >= SPARSE_PATCH["y_min"]) & (X[:, 1] <= SPARSE_PATCH["y_max"])
    )

    # Remove sparse-patch points from training set
    keep      = ~in_patch
    X_train   = X[keep]
    y_train   = y[keep]
    in_sparse = np.zeros(len(X_train), dtype=bool)   # none of the kept points are in the patch

    regions = _region_label(X_train, y_train, in_sparse)
    return X_train, y_train, regions, X, y


class TwoMoonsDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


def make_grid(grid_size: int = 150):
    """Dense 2D evaluation grid covering the Two Moons input space."""
    xs = np.linspace(-1.5, 2.5, grid_size)
    ys = np.linspace(-1.2, 1.5, grid_size)
    xx, yy = np.meshgrid(xs, ys)
    grid   = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return grid, xx, yy
