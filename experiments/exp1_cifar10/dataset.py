"""
CIFAR-10 dataset with engineered uncertainty regions.

Same structure as the Fashion-MNIST version:
  - NOISY_CLASSES:  labels randomly flipped with probability NOISE_RATE
  - SPARSE_CLASSES: training set subsampled to SPARSE_FRACTION
  - CLEAN_CLASSES:  untouched
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from config import (
    DATA_DIR, NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES,
    NOISE_RATE, SPARSE_FRACTION, NUM_CLASSES, SEED,
)

_TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

_TEST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])


def _region_of(label: int) -> str:
    if label in NOISY_CLASSES:
        return "noisy"
    if label in SPARSE_CLASSES:
        return "sparse"
    return "clean"


class CIFAR10Regions(Dataset):
    """
    CIFAR-10 training set with controlled aleatoric / epistemic regions.

    Note: augmentation transforms are applied on-the-fly, so the dataset can
    be used for training (with random augmentations) and also for attribution
    (where we want deterministic outputs — use augment=False in that case).
    """

    def __init__(self, train: bool = True, augment: bool = True):
        rng = np.random.default_rng(SEED)

        # Load without transform to get raw PIL images for flexible re-use
        base    = datasets.CIFAR10(DATA_DIR, train=train, download=True, transform=None)
        targets = np.array(base.targets)
        n       = len(targets)

        # ── 1. Remove OOD classes entirely ───────────────────────────────────
        keep_mask = np.ones(n, dtype=bool)
        for cls in OOD_CLASSES:
            keep_mask[targets == cls] = False

        # ── 2. Sparsity ───────────────────────────────────────────────────────
        for cls in SPARSE_CLASSES:
            idx    = np.where(targets == cls)[0]
            n_keep = max(1, int(len(idx) * SPARSE_FRACTION))
            drop   = rng.choice(idx, size=len(idx) - n_keep, replace=False)
            keep_mask[drop] = False

        kept_indices = np.where(keep_mask)[0]

        # ── 3. Label noise ────────────────────────────────────────────────────
        other_classes = list(range(NUM_CLASSES))
        noisy_targets = targets[kept_indices].copy()
        for i, orig_idx in enumerate(kept_indices):
            if targets[orig_idx] in NOISY_CLASSES:
                if rng.random() < NOISE_RATE:
                    others = [c for c in other_classes if c != noisy_targets[i]]
                    noisy_targets[i] = rng.choice(others)

        # ── 4. Store raw images + metadata ────────────────────────────────────
        self._raw_images      = [base.data[i] for i in kept_indices]   # list of HWC uint8
        self.targets          = torch.tensor(noisy_targets, dtype=torch.long)
        self.original_targets = torch.tensor(targets[kept_indices], dtype=torch.long)
        self.regions          = [_region_of(int(t)) for t in self.original_targets]
        self.transform        = _TRAIN_TRANSFORM if augment else _TEST_TRANSFORM

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.fromarray(self._raw_images[idx])
        return self.transform(img), self.targets[idx]

    def indices_by_region(self, region: str) -> torch.Tensor:
        return torch.tensor([i for i, r in enumerate(self.regions) if r == region])

    def summary(self):
        from collections import Counter
        region_counts = Counter(self.regions)
        print(f"Total samples : {len(self)}")
        for r in ("clean", "noisy", "sparse"):
            print(f"  {r:6s}: {region_counts[r]:5d}")
        print(f"  OOD classes {OOD_CLASSES} excluded from training")


def get_test_dataset() -> datasets.CIFAR10:
    return datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=_TEST_TRANSFORM)
