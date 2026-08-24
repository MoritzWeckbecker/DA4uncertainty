"""Experiment 0 — Two Moons configuration."""

import os

# ── Dataset ───────────────────────────────────────────────────────────────────
N_SAMPLES  = 2000    # total points before carving
NOISE      = 0.15    # Gaussian noise on coordinates (controls aleatoric blur)
SEED       = 42

# Sparse patch: delete all training points in this rectangle
SPARSE_PATCH = {"x_min": 0.6, "x_max": 1.4, "y_min": -0.6, "y_max": 0.2}

# ── Model ─────────────────────────────────────────────────────────────────────
HIDDEN_DIMS = [64, 64]
NUM_CLASSES = 2
DROPOUT     = 0.1    # used for MC Dropout

# ── Training ──────────────────────────────────────────────────────────────────
NUM_EPOCHS   = 100
BATCH_SIZE   = 64
LR           = 1e-3
WEIGHT_DECAY = 1e-4

# ── Ensemble / MC Dropout ─────────────────────────────────────────────────────
N_ENSEMBLE   = 10    # number of independently trained models
MC_T         = 100   # MC Dropout forward passes

# ── Grid for heatmaps ─────────────────────────────────────────────────────────
GRID_SIZE    = 150   # GRID_SIZE × GRID_SIZE evaluation grid

# ── Zone thresholds ───────────────────────────────────────────────────────────
OOD_MIN_DIST = 0.5   # dist-to-nearest-train-point above which a grid point is OOD

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_DIR = os.path.join(ROOT, "results", "exp0_two_moons")
CKPT_DIR    = os.path.join(RESULTS_DIR, "checkpoints")
CACHE_DIR   = os.path.join(RESULTS_DIR, "cache")
