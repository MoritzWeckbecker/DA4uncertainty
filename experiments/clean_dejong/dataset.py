"""
Dataset variants for the clean deJong sweep experiments.

Both classes wrap the full standard FMNIST training set (60 k samples,
all 10 classes, original clean labels) and apply exactly one transformation:

  FMNISTFractionDataset(fraction)
      Randomly subsample the full training set to `fraction` of its size.
      Smaller datasets → more epistemic uncertainty → lower accuracy.

  FMNISTGlobalNoiseDataset(noise_rate)
      Randomly shuffle `noise_rate` fraction of all training labels.
      More noise → more aleatoric uncertainty → lower accuracy.

No per-class region logic, no sparsity, no OOD exclusion.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from config import DATA_DIR, NUM_CLASSES, SEED

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


def _load_full_fmnist():
    """Return tensors (data, targets) for the full FMNIST training set."""
    base    = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=_TRANSFORM)
    data    = torch.stack([base[i][0] for i in range(len(base))])
    targets = torch.tensor([base[i][1] for i in range(len(base))], dtype=torch.long)
    return data, targets


class FMNISTFractionDataset(Dataset):
    """Full FMNIST training set uniformly subsampled to `fraction` of its size."""

    def __init__(self, fraction: float, seed: int = SEED):
        data, targets = _load_full_fmnist()
        rng    = np.random.default_rng(seed)
        n      = len(targets)
        n_keep = max(1, int(n * fraction))
        idx    = np.sort(rng.choice(n, size=n_keep, replace=False))
        self.data    = data[idx]
        self.targets = targets[idx]

    def __len__(self):          return len(self.targets)
    def __getitem__(self, idx): return self.data[idx], self.targets[idx]


class FMNISTGlobalNoiseDataset(Dataset):
    """Full FMNIST training set with `noise_rate` fraction of labels randomly shuffled."""

    def __init__(self, noise_rate: float, seed: int = SEED):
        data, targets = _load_full_fmnist()
        rng      = np.random.default_rng(seed)
        targets  = targets.numpy().copy()
        n        = len(targets)
        n_flip   = int(n * noise_rate)
        if n_flip > 0:
            flip_idx = rng.choice(n, size=n_flip, replace=False)
            for i in flip_idx:
                others    = [c for c in range(NUM_CLASSES) if c != targets[i]]
                targets[i] = rng.choice(others)
        self.data    = data
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):          return len(self.targets)
    def __getitem__(self, idx): return self.data[idx], self.targets[idx]


def get_test_dataset():
    return datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=_TRANSFORM)
