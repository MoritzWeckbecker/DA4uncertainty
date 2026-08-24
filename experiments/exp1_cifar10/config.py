"""
Experiment 1 — CIFAR-10
Controlled label noise to produce known aleatoric / epistemic regions.
"""

# ── Region definitions (by class index) ──────────────────────────────────────
# Classes 0-3: noisy labels  → expected high aleatoric, low epistemic
# Classes 4-5: sparse data   → expected low aleatoric, high epistemic
# Classes 6-9: clean & dense → expected low on both
NOISY_CLASSES  = [0, 1, 2, 3]   # airplane, automobile, bird, cat
SPARSE_CLASSES = [4, 5]          # deer, dog
CLEAN_CLASSES  = [6, 7]          # frog, horse
OOD_CLASSES    = [8, 9]          # ship, truck  — withheld entirely from training

CIFAR10_CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat",
    "deer", "dog", "frog", "horse", "ship", "truck",
]

# ── Noise / sparsity parameters ───────────────────────────────────────────────
NOISE_RATE      = 0.30   # fraction of labels flipped in noisy classes
SPARSE_FRACTION = 0.10   # fraction of training samples kept for sparse classes

# ── Model ─────────────────────────────────────────────────────────────────────
NUM_CLASSES = 10
# ResNet-18 last linear layer is named "fc" — used by DualXDA
CLASSIFIER_LAYER = "fc"

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPOCHS   = 50
BATCH_SIZE   = 128
LR           = 0.1
MOMENTUM     = 0.9
WEIGHT_DECAY = 5e-4
SEED         = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
import os
ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR    = os.path.join(ROOT, "data", "cifar10")
RESULTS_DIR = os.path.join(ROOT, "results", "exp1_cifar10")
CKPT_PATH   = os.path.join(RESULTS_DIR, "model.pt")
CACHE_DIR   = os.path.join(RESULTS_DIR, "cache")
