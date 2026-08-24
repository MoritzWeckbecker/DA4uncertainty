"""
Clean deJong sweep experiments — no region structure.

Both experiments use the full FMNIST training set (all 10 classes, clean labels)
with a single manipulation applied:
  Exp 1: random subsample to DATASET_FRACTIONS of the 60 k training set
  Exp 2: randomly shuffle NOISE_RATES fraction of all training labels

Test attribution is computed on a fixed random sample of the test set (no
region splitting), producing ONE mean metric value per sweep level.
"""

import os

DATASET_FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00]
NOISE_RATES       = [0.00, 0.10, 0.25, 0.50, 0.75, 1.00]

N_TEST            = 100          # fixed test samples used for attribution
METHODS           = ["graddot", "gradcos", "influence", "dualxda"]
METRIC_NAMES      = ["abs_entropy", "pos_fraction", "mean_abs", "mean_signed", "var_attribution"]

NUM_CLASSES  = 10
HIDDEN_DIMS  = [512, 256]
NUM_EPOCHS   = 30
BATCH_SIZE   = 256
LR           = 1e-3
WEIGHT_DECAY = 1e-4
SEED         = 42

ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR    = os.path.join(ROOT, "data", "fmnist")
RESULTS_DIR = os.path.join(ROOT, "results", "clean_dejong")
