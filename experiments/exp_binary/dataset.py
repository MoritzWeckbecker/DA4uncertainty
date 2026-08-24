"""
Binary sub-class dataset for the exp_binary experiment.

BinarySubclassDataset
---------------------
Builds a binary classification dataset from 6 sub-classes of FMNIST or CIFAR-10:
  Sub-classes A(0), B(1), C(2) → binary label 0   (class 1)
  Sub-classes D(3), E(4), F(5) → binary label 1   (class 2)

Parameters
----------
dataset_name  : "fmnist" or "cifar"
n             : training samples drawn per sub-class for A, B, C, E
noise_rate    : fraction of B- and E-samples whose binary label is flipped
                (B normally 0 → x% get label 1; E normally 1 → x% get label 0)
subset_frac   : fraction of n that sub-class D provides  (D = round(subset_frac * n))
                F compensates: F = 2n - D  so class 2 stays balanced
train         : True → training split, False → test split (n ignored; all available used)
augment       : CIFAR only — whether to apply random crop/flip (for training)
seed          : RNG seed for sample selection and noise

Attributes
----------
data              : torch.Tensor  (N, C, H, W)  float32, normalised
targets           : torch.Tensor  (N,)           int64  binary labels 0/1 (possibly noisy)
subclass_labels   : torch.Tensor  (N,)           int64  original sub-class 0-5 (A-F)
original_targets  : torch.Tensor  (N,)           int64  clean binary labels 0/1
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms

import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from config import (
    N, SEED,
    DATA_DIR_FMNIST, DATA_DIR_CIFAR,
    SUBCLASS_INDICES,
    CLASS1_SUBCLASSES, CLASS2_SUBCLASSES,
    NOISY_SUBCLASS_CLASS1, NOISY_SUBCLASS_CLASS2,
    SPARSE_SUBCLASS, COMPENSATE_SUBCLASS,
)

# ── Transforms ────────────────────────────────────────────────────────────────
_FMNIST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])

_CIFAR_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])


def _binary_label(subclass_idx: int) -> int:
    """Return 0 if subclass is A/B/C, 1 if D/E/F."""
    return 0 if subclass_idx in CLASS1_SUBCLASSES else 1


class BinarySubclassDataset(Dataset):
    """
    Binary sub-class dataset for either FMNIST or CIFAR-10.

    For the TRAINING split:
      - Exactly n samples are drawn for sub-classes A, B, C, E
      - Sub-class D: round(subset_frac * n) samples
      - Sub-class F: 2n - D samples (so |class2| == |class1| == 3n)
      - x% of B-samples get binary label 1 (should be 0)
      - x% of E-samples get binary label 0 (should be 1)

    For the TEST split:
      - All available samples from the 6 sub-classes are returned (n is ignored).
    """

    def __init__(
        self,
        dataset_name: str,
        n: int = N,
        noise_rate: float = 0.0,
        subset_frac: float = 1.0,
        train: bool = True,
        seed: int = SEED,
    ):
        assert dataset_name in ("fmnist", "cifar"), f"Unknown dataset: {dataset_name}"
        rng = np.random.default_rng(seed)

        # ── 1. Load raw base dataset ──────────────────────────────────────────
        if dataset_name == "fmnist":
            base = datasets.FashionMNIST(DATA_DIR_FMNIST, train=train, download=True,
                                         transform=_FMNIST_TRANSFORM)
            targets_np = np.array(base.targets)
            is_cifar   = False
        else:
            base = datasets.CIFAR10(DATA_DIR_CIFAR, train=train, download=True, transform=None)
            targets_np = np.array(base.targets)
            is_cifar   = True

        # Position-based list [0,1,2,3,4,5] → A,B,C,D,E,F
        # SUBCLASS_INDICES maps each position to the actual dataset class index.
        all_positions  = CLASS1_SUBCLASSES + CLASS2_SUBCLASSES  # [0,1,2,3,4,5]
        actual_indices = SUBCLASS_INDICES                        # e.g. [3,7,2,9,1,6]
        actual_to_pos  = {a: p for p, a in zip(all_positions, actual_indices)}

        if train:
            # ── 2. Sample indices per sub-class ──────────────────────────────
            selected_indices    = []   # base-dataset indices
            selected_subclasses = []   # position labels 0–5 (A–F)
            selected_bin_labels = []   # clean binary label 0/1

            for pos, actual_cls in zip(all_positions, actual_indices):
                pool = np.where(targets_np == actual_cls)[0]

                # Determine how many samples to draw (using position-based constants)
                if pos == SPARSE_SUBCLASS:
                    n_sc = max(1, round(subset_frac * n))
                elif pos == COMPENSATE_SUBCLASS:
                    n_D  = max(1, round(subset_frac * n))
                    n_sc = max(1, 2 * n - n_D)
                else:
                    n_sc = n

                assert len(pool) >= n_sc, (
                    f"Sub-class pos={pos} (actual class {actual_cls}) has only "
                    f"{len(pool)} samples but {n_sc} requested."
                )

                chosen = rng.choice(pool, size=n_sc, replace=False)
                selected_indices.extend(chosen.tolist())
                selected_subclasses.extend([pos] * n_sc)
                selected_bin_labels.extend([_binary_label(pos)] * n_sc)

            indices_arr   = np.array(selected_indices)
            subclasses_arr = np.array(selected_subclasses)
            bin_labels_arr = np.array(selected_bin_labels)

            # ── 3. Apply label noise to B and E ──────────────────────────────
            noisy_labels = bin_labels_arr.copy()
            if noise_rate > 0.0:
                for sc, correct_bin in [(NOISY_SUBCLASS_CLASS1, 0), (NOISY_SUBCLASS_CLASS2, 1)]:
                    sc_mask = subclasses_arr == sc
                    sc_idx  = np.where(sc_mask)[0]
                    n_flip  = int(len(sc_idx) * noise_rate)
                    if n_flip > 0:
                        flip_sel = rng.choice(sc_idx, size=n_flip, replace=False)
                        noisy_labels[flip_sel] = 1 - correct_bin   # flip 0↔1

            # ── 4. Build tensors ──────────────────────────────────────────────
            if not is_cifar:
                data_tensor = torch.stack([base[int(i)][0] for i in indices_arr])
                self.data = data_tensor
            else:
                self._raw_images = [base.data[int(i)] for i in indices_arr]
                self._transform  = _CIFAR_TRANSFORM
            self.targets          = torch.tensor(noisy_labels,  dtype=torch.long)
            self.original_targets = torch.tensor(bin_labels_arr, dtype=torch.long)
            self.subclass_labels  = torch.tensor(subclasses_arr, dtype=torch.long)

        else:
            # ── Test split: all samples from the 6 seed-assigned classes ─────
            mask   = np.isin(targets_np, actual_indices)
            idx    = np.where(mask)[0]
            # Map actual class indices → position labels 0–5
            sc_arr = np.array([actual_to_pos[int(targets_np[i])] for i in idx])
            bl_arr = np.array([_binary_label(int(p)) for p in sc_arr])

            if not is_cifar:
                data_tensor = torch.stack([base[int(i)][0] for i in idx])
                self.data = data_tensor
            else:
                self._raw_images = [base.data[int(i)] for i in idx]
                self._transform  = _CIFAR_TRANSFORM

            self.targets          = torch.tensor(bl_arr,  dtype=torch.long)
            self.original_targets = torch.tensor(bl_arr,  dtype=torch.long)
            self.subclass_labels  = torch.tensor(sc_arr,  dtype=torch.long)

        self._is_cifar = is_cifar

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        if self._is_cifar:
            from PIL import Image
            img = Image.fromarray(self._raw_images[idx])
            return self._transform(img), self.targets[idx]
        return self.data[idx], self.targets[idx]

    def summary(self):
        from collections import Counter
        sc_counts = Counter(self.subclass_labels.tolist())
        letters   = "ABCDEF"
        print(f"Total samples: {len(self)}")
        for i, letter in enumerate(letters):
            noisy_flag = " (noisy labels)" if i in (1, 4) else ""
            print(f"  Sub-class {letter} (orig {i}): {sc_counts.get(i, 0):5d}{noisy_flag}")
