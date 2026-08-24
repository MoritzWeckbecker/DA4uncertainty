"""
Experiment 1 — Fashion-MNIST
Controlled label noise to produce known aleatoric / epistemic regions.
"""

# ── Region definitions (by class index) ──────────────────────────────────────
# Classes 0-3: noisy labels  → expected high aleatoric, low epistemic
# Classes 4-5: sparse data   → expected low aleatoric, high epistemic
# Classes 6-9: clean & dense → expected low on both
NOISY_CLASSES  = [0, 1, 2, 3]   # T-shirt, Trouser, Pullover, Dress
SPARSE_CLASSES = [4, 5]          # Coat, Sandal
CLEAN_CLASSES  = [6, 7]          # Shirt, Sneaker
OOD_CLASSES    = [8, 9]          # Bag, Ankle boot  — withheld from training entirely

FMNIST_CLASS_NAMES = [
    "T-shirt/Top", "Trouser", "Pullover", "Dress",
    "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# ── Noise / sparsity parameters ───────────────────────────────────────────────
NOISE_RATE      = 0.30   # fraction of labels flipped in noisy classes
SPARSE_FRACTION = 0.10   # fraction of training samples kept for sparse classes

# ── Model ─────────────────────────────────────────────────────────────────────
HIDDEN_DIMS = [512, 256]
NUM_CLASSES = 10

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPOCHS = 30
BATCH_SIZE = 256
LR         = 1e-3
WEIGHT_DECAY = 1e-4
SEED       = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR    = os.path.join(ROOT, "data", "fmnist")
RESULTS_DIR = os.path.join(ROOT, "results", "exp1_fmnist")
CKPT_PATH   = os.path.join(RESULTS_DIR, "model.pt")
CACHE_DIR   = os.path.join(RESULTS_DIR, "cache")
