"""
Experiment 0 (clean-patch variant) configuration.

The original SPARSE_PATCH ({x: [0.6,1.4], y: [-0.6,0.2]}) sits close to
where the two moons interleave, so the patch's epistemic (data-absence)
signal is confounded with genuine aleatoric class overlap -- the two
uncertainty types are not decorrelated by construction there.

This variant relocates the patch to a region verified (by direct inspection
of make_moons(seed=42, noise=0.15)) to be 100% single-class and far outside
the near-boundary band (|x| < BOUNDARY_WIDTH = 0.3): the tip of the class-0
arm at x in [-1.0, -0.4], y in [0.6, 1.1]. This gives one clean setting
where epistemic (data gap) and aleatoric (label overlap) are decorrelated:
the patch is unambiguously single-class, so a correctly-behaving epistemic
detector should fire there while an aleatoric detector should not.
"""

import os

N_SAMPLES = 2000
NOISE = 0.15
SEED = 42

# Relocated sparse patch: pure class-0 tip, far from the crossover zone.
SPARSE_PATCH = {"x_min": -1.0, "x_max": -0.4, "y_min": 0.6, "y_max": 1.1}

HIDDEN_DIMS = [64, 64]
NUM_CLASSES = 2
DROPOUT = 0.1

NUM_EPOCHS = 100
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4

N_ENSEMBLE = 10
MC_T = 100

GRID_SIZE = 150
OOD_MIN_DIST = 0.5

N_TEST_PER_ZONE = 100   # sampled query points per zone (in_dist/patch/ood), not a dense grid

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_DIR = os.path.join(ROOT, "results", "exp0_two_moons_clean")
CKPT_DIR = os.path.join(RESULTS_DIR, "checkpoints")
CACHE_DIR = os.path.join(RESULTS_DIR, "cache")
