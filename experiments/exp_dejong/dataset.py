"""
Dataset variants for the deJong sweep experiments.

FMNISTFractionDataset(fraction):
    Standard regions dataset (with per-class noise + sparsity), uniformly
    subsampled to `fraction` of the full training set.
    Used in Exp1 — varying N sweeps epistemic uncertainty.

FMNISTGlobalNoiseDataset(noise_rate):
    Regions dataset with sparsity structure intact but NO pre-existing
    per-class noise.  Instead, `noise_rate` fraction of ALL training labels
    are globally shuffled, providing a clean aleatoric sweep without
    confounding epistemic effects.
    Used in Exp2 — varying noise_rate sweeps aleatoric uncertainty.

Both datasets keep the original_targets and regions attributes so that test
attribution can be mapped back to noisy/sparse/clean/ood regions.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from config import (
    DATA_DIR, NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES,
    NOISE_RATE_BASE, SPARSE_FRACTION, NUM_CLASSES, SEED,
)

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


def _region_of(label: int) -> str:
    if label in NOISY_CLASSES:  return "noisy"
    if label in SPARSE_CLASSES: return "sparse"
    return "clean"


def _base_keep_mask(targets: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Return a boolean mask removing OOD classes and subsampling sparse classes.
    Shared by both dataset variants.
    """
    n = len(targets)
    keep = np.ones(n, dtype=bool)
    for cls in OOD_CLASSES:
        keep[targets == cls] = False
    for cls in SPARSE_CLASSES:
        idx    = np.where(targets == cls)[0]
        n_keep = max(1, int(len(idx) * SPARSE_FRACTION))
        drop   = rng.choice(idx, size=len(idx) - n_keep, replace=False)
        keep[drop] = False
    return keep


class FMNISTFractionDataset(Dataset):
    """
    Standard exp1 regions dataset (noisy + sparse + clean) subsampled to
    `fraction` of the total training set.  The noise and sparsity structure
    matches exp1_fmnist exactly — only the overall dataset size varies.
    """

    def __init__(self, fraction: float, seed: int = SEED):
        rng  = np.random.default_rng(seed)
        base = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=_TRANSFORM)
        targets = np.array(base.targets)

        keep = _base_keep_mask(targets, rng)
        kept = np.where(keep)[0]

        # Per-class label noise (mirrors exp1_fmnist)
        noisy_targets = targets[kept].copy()
        for i, orig_idx in enumerate(kept):
            if targets[orig_idx] in NOISY_CLASSES and rng.random() < NOISE_RATE_BASE:
                others = [c for c in range(NUM_CLASSES) if c != noisy_targets[i]]
                noisy_targets[i] = rng.choice(others)

        # Subsample to `fraction`
        n_total = len(kept)
        n_sub   = max(1, int(n_total * fraction))
        sub_idx = np.sort(rng.choice(n_total, size=n_sub, replace=False))

        self.data             = torch.stack([base[kept[i]][0] for i in sub_idx])
        self.targets          = torch.tensor(noisy_targets[sub_idx], dtype=torch.long)
        self.original_targets = torch.tensor(targets[kept[sub_idx]], dtype=torch.long)
        self.regions          = [_region_of(int(t)) for t in self.original_targets]

    def __len__(self):             return len(self.targets)
    def __getitem__(self, idx):    return self.data[idx], self.targets[idx]


class FMNISTGlobalNoiseDataset(Dataset):
    """
    Regions dataset with sparsity but NO per-class pre-existing noise.
    `noise_rate` fraction of ALL training labels are uniformly shuffled,
    providing a clean, monotone aleatoric signal independent of class identity.
    """

    def __init__(self, noise_rate: float, seed: int = SEED):
        rng  = np.random.default_rng(seed)
        base = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=_TRANSFORM)
        targets = np.array(base.targets)

        keep = _base_keep_mask(targets, rng)
        kept = np.where(keep)[0]
        n    = len(kept)

        # Global uniform label noise — no per-class targeting
        noisy_targets = targets[kept].copy()
        n_flip = int(n * noise_rate)
        if n_flip > 0:
            flip_idx = rng.choice(n, size=n_flip, replace=False)
            for i in flip_idx:
                others = [c for c in range(NUM_CLASSES) if c != noisy_targets[i]]
                noisy_targets[i] = rng.choice(others)

        self.data             = torch.stack([base[kept[i]][0] for i in range(n)])
        self.targets          = torch.tensor(noisy_targets, dtype=torch.long)
        self.original_targets = torch.tensor(targets[kept], dtype=torch.long)
        self.regions          = [_region_of(int(t)) for t in self.original_targets]

    def __len__(self):             return len(self.targets)
    def __getitem__(self, idx):    return self.data[idx], self.targets[idx]


def get_test_dataset():
    return datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=_TRANSFORM)
