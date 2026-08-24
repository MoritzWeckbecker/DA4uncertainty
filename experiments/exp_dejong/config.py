"""
Configuration for deJong-style sweep experiments on Fashion-MNIST.

Two experiments manipulate a single uncertainty source at a time:
  Exp 1 (dataset size):   vary training set fraction  → sweeps epistemic uncertainty
  Exp 2 (label noise):    vary global noise rate       → sweeps aleatoric uncertainty

Attribution metrics are computed per test sample; their means across the sweep
levels are then correlated with the manipulation variable to assess consistency
(metrics track their intended uncertainty source) and orthogonality (metrics
do not respond to the other source).
"""

import os

# ── Sweep levels ──────────────────────────────────────────────────────────────
DATASET_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00]
NOISE_RATES       = [0.00, 0.10, 0.25, 0.50, 0.75, 1.00]

# ── Fixed test set ────────────────────────────────────────────────────────────
N_TEST_PER_REGION = 50

# ── Attribution methods and evaluation regions ────────────────────────────────
METHODS = ["graddot", "gradcos", "influence", "dualxda"]
REGIONS = ["noisy", "sparse", "clean", "ood"]

METRIC_NAMES = ["abs_entropy", "pos_fraction", "mean_abs", "mean_signed", "var_attribution"]

# ── Region class definitions (same as exp1_fmnist) ────────────────────────────
NOISY_CLASSES  = [0, 1, 2, 3]   # T-shirt, Trouser, Pullover, Dress
SPARSE_CLASSES = [4, 5]          # Coat, Sandal
CLEAN_CLASSES  = [6, 7]          # Shirt, Sneaker
OOD_CLASSES    = [8, 9]          # Bag, Ankle boot — withheld from training

# ── Dataset construction params (same as exp1_fmnist) ────────────────────────
NOISE_RATE_BASE = 0.30   # per-class noise used by FMNISTFractionDataset (exp1)
SPARSE_FRACTION = 0.10   # fraction of sparse-class samples kept

# ── Model (same as exp1_fmnist) ───────────────────────────────────────────────
HIDDEN_DIMS  = [512, 256]
NUM_CLASSES  = 10
NUM_EPOCHS   = 30
BATCH_SIZE   = 256
LR           = 1e-3
WEIGHT_DECAY = 1e-4
SEED         = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR    = os.path.join(ROOT, "data", "fmnist")
RESULTS_DIR = os.path.join(ROOT, "results", "exp_dejong")
