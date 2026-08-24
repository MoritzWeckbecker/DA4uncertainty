"""
Configuration for the binary sub-class experiment.

Binary task: sub-classes A/B/C (label 0) vs D/E/F (label 1).

Two ablation sweeps:
  noise_sweep  : y=100% (no sub-setting),  x ∈ {0%, 10%, 20%, 30%, 40%, 50%}
  subset_sweep : x=0%  (no label noise),   y ∈ {10%, 20%, …, 100%}

where
  x = fraction of B- and E-samples whose binary label is flipped
  y = fraction of n samples kept for sub-class D  (F compensates to keep class balance)

Total training set size is always 6·N = 3000 regardless of x or y.
"""

import os
import numpy as np


# ── Reproducibility ───────────────────────────────────────────────────────────
# Read seed from EXP_SEED env var so run_seeds.py can launch each seed as an
# independent subprocess without touching this file.
SEED = int(os.environ.get("EXP_SEED", 0))

np.random.seed(SEED)
class_assignment = np.random.choice(range(10), size=6, replace=False)

# ── Sub-class definitions ─────────────────────────────────────────────────────
# Maps sub-class letter → original dataset class index
FMNIST_SUBCLASS_MAP = {
    "A": class_assignment[0],  # T-shirt/Top
    "B": class_assignment[1],  # Trouser
    "C": class_assignment[2],  # Pullover
    "D": class_assignment[3],  # Dress
    "E": class_assignment[4],  # Coat
    "F": class_assignment[5],  # Sandal
}
FMNIST_CLASS_NAMES = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress",
    "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

CIFAR_SUBCLASS_MAP = {
    "A": class_assignment[0],  # airplane
    "B": class_assignment[1],  # automobile
    "C": class_assignment[2],  # bird
    "D": class_assignment[3],  # cat
    "E": class_assignment[4],  # deer
    "F": class_assignment[5],  # dog
}
CIFAR_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat",
    "deer", "dog", "frog", "horse", "ship", "truck",
]

print(f"Running seed {SEED}...")
print("Class assignment:")
print(FMNIST_SUBCLASS_MAP)

# Actual dataset class indices for positions A–F (seed-dependent).
# dataset.py uses these to look up raw samples; subclass_labels are
# always stored as positions 0–5 so analysis code is seed-agnostic.
SUBCLASS_INDICES = list(map(int, class_assignment))  # 6 entries, values from 0–9

# Binary label assignment:  A/B/C → 0,  D/E/F → 1
# These are POSITION indices (0–5), independent of seed.
CLASS1_SUBCLASSES = [0, 1, 2]   # positions A, B, C  (binary label 0)
CLASS2_SUBCLASSES = [3, 4, 5]   # positions D, E, F  (binary label 1)

# Noisy sub-classes (positions): x% of B (pos 1) flipped; x% of E (pos 4) flipped
NOISY_SUBCLASS_CLASS1 = 1   # B — position 1
NOISY_SUBCLASS_CLASS2 = 4   # E — position 4

# Sparse/compensating sub-classes (positions)
SPARSE_SUBCLASS     = 3   # D — subsampled to y% of n
COMPENSATE_SUBCLASS = 5   # F — upsampled to (200-y)% of n

# ── Sample sizes ──────────────────────────────────────────────────────────────
# FMNIST: 6 000 per class available; F_max = 1.9 × N ≤ 6 000  → N ≤ 3 157
# CIFAR:  5 000 per class available; F_max = 1.9 × N ≤ 5 000  → N ≤ 2 631
N_FMNIST = 3000
N_CIFAR  = 2500
N = N_FMNIST              # default (overridden per dataset in sweep.py)
N_TEST_PER_SUBCLASS = 100  # test samples per sub-class (fixed across all levels)
NUM_BINARY_CLASSES = 2

# ── Sweep levels ──────────────────────────────────────────────────────────────
# noise_sweep: y=1.0 fixed, x varies
NOISE_RATES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# subset_sweep: x=0.0 fixed, y varies
SUBSET_FRACS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

METHODS = ["graddot", "gradcos", "influence", "dualxda"]

# ── FMNIST model (MLP) ────────────────────────────────────────────────────────
FMNIST_HIDDEN_DIMS  = [512, 256]
FMNIST_NUM_EPOCHS   = 30
FMNIST_BATCH_SIZE   = 256
FMNIST_LR           = 1e-3
FMNIST_WEIGHT_DECAY = 1e-4
FMNIST_CLASSIFIER_LAYER = "classifier"  # DualXDA hook

# ── CIFAR model (ResNet-18) ───────────────────────────────────────────────────
CIFAR_NUM_EPOCHS   = 50
CIFAR_BATCH_SIZE   = 128
CIFAR_LR           = 0.1
CIFAR_MOMENTUM     = 0.9
CIFAR_WEIGHT_DECAY = 5e-4
CIFAR_CLASSIFIER_LAYER = "fc"  # DualXDA hook



# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR_FMNIST = os.path.join(ROOT, "data", "fmnist")
DATA_DIR_CIFAR  = os.path.join(ROOT, "data", "cifar10")
RESULTS_DIR     = os.path.join(ROOT, "results", "exp_binary")
