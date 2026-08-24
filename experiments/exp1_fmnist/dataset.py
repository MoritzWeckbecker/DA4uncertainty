"""
Fashion-MNIST dataset with engineered uncertainty regions.

Regions are defined by class:
  - NOISY_CLASSES:  labels randomly flipped with probability NOISE_RATE
  - SPARSE_CLASSES: training set subsampled to SPARSE_FRACTION
  - CLEAN_CLASSES:  untouched

Returns a dataset where each sample carries a `region` tag:
  "noisy" | "sparse" | "clean"
"""

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

from config import (
    DATA_DIR, NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES,
    NOISE_RATE, SPARSE_FRACTION, NUM_CLASSES, SEED,
)


_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),   # FashionMNIST channel stats
])


def _region_of(label: int) -> str:
    if label in NOISY_CLASSES:
        return "noisy"
    if label in SPARSE_CLASSES:
        return "sparse"
    return "clean"


class FMNISTRegions(Dataset):
    """
    Fashion-MNIST training set with controlled aleatoric / epistemic regions.

    Attributes
    ----------
    data    : torch.Tensor  (N, 1, 28, 28)  float32, normalised
    targets : torch.Tensor  (N,)            int64, possibly flipped
    regions : list[str]     (N,)            "noisy" | "sparse" | "clean"
    original_targets : torch.Tensor (N,)   int64, original clean labels
    """

    def __init__(self, train: bool = True):
        rng = np.random.default_rng(SEED)

        base = datasets.FashionMNIST(DATA_DIR, train=train, download=True, transform=_TRANSFORM)
        targets = np.array(base.targets)
        n = len(targets)

        # ── 1. Remove OOD classes entirely ───────────────────────────────────
        keep_mask = np.ones(n, dtype=bool)
        for cls in OOD_CLASSES:
            keep_mask[targets == cls] = False

        # ── 2. Sparsity: drop most samples from SPARSE_CLASSES ────────────────
        for cls in SPARSE_CLASSES:
            idx = np.where(targets == cls)[0]
            n_keep = max(1, int(len(idx) * SPARSE_FRACTION))
            drop = rng.choice(idx, size=len(idx) - n_keep, replace=False)
            keep_mask[drop] = False

        kept_indices = np.where(keep_mask)[0]

        # ── 3. Label noise: flip labels in NOISY_CLASSES ─────────────────────
        other_classes = list(range(NUM_CLASSES))
        noisy_targets = targets[kept_indices].copy()
        for i, orig_idx in enumerate(kept_indices):
            if targets[orig_idx] in NOISY_CLASSES:
                if rng.random() < NOISE_RATE:
                    others = [c for c in other_classes if c != noisy_targets[i]]
                    noisy_targets[i] = rng.choice(others)

        # ── 4. Build tensors ──────────────────────────────────────────────────
        all_data = torch.stack([base[i][0] for i in kept_indices])  # (N', 1, 28, 28)
        self.data             = all_data
        self.targets          = torch.tensor(noisy_targets, dtype=torch.long)
        self.original_targets = torch.tensor(targets[kept_indices], dtype=torch.long)
        self.regions          = [_region_of(int(t)) for t in self.original_targets]

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]

    # ── Convenience helpers ───────────────────────────────────────────────────
    def indices_by_region(self, region: str) -> torch.Tensor:
        return torch.tensor([i for i, r in enumerate(self.regions) if r == region])

    def summary(self):
        from collections import Counter
        region_counts = Counter(self.regions)
        print(f"Total samples : {len(self)}")
        for r in ("clean", "noisy", "sparse"):
            print(f"  {r:6s}: {region_counts[r]:5d}")
        print(f"  OOD classes {OOD_CLASSES} excluded from training")


def get_test_dataset() -> datasets.FashionMNIST:
    """Clean test set (unmodified)."""
    return datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=_TRANSFORM)
