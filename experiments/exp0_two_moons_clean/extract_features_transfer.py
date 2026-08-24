"""
Cycle 4 -- Critique: Cycle 3's cross-dataset transfer test (Fashion-MNIST
<-> CIFAR-10) only exercised two structurally similar setups: both are
multi-class image classification with a noisy/sparse/clean/ood region
carve-out. Does the 5-feature "uncertainty type" recipe (dualxda_entropy,
graddot_posfrac, dualxda_meanabs, gradcos_posfrac, influence_pr) generalize
to a THIRD, structurally very different domain -- Two Moons: 2D synthetic
input, binary classification, MLP with 64-d features instead of ResNet/deep
MLP, and geometric (not class-based) region definitions?

This script recomputes the same 5 features per query on the clean-patch Two
Moons zones (in_dist/patch/boundary/ood from experiments/exp0_two_moons_clean)
-- this time saving the RAW per-sample scores (the original evaluate.py only
saved zone-aggregated means), so the frozen Fashion-MNIST-trained and
CIFAR-10-trained classifiers from Cycle 3 can be applied directly.

Zone -> region mapping (geometric meaning, not identical construction):
  patch    ~ sparse   (pure single-class, no training data nearby)
  boundary ~ noisy    (genuine class-overlap / aleatoric zone)
  in_dist  ~ clean     (ordinary training-adjacent queries)
  ood      ~ ood       (far from any training point)

CPU only (Two Moons model is tiny; GPUs were occupied by another job at
0/100% and 100% utilization at the time this ran, but even the free one
wasn't needed).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from config import HIDDEN_DIMS, NUM_CLASSES, DROPOUT, GRID_SIZE, CKPT_DIR, RESULTS_DIR, CACHE_DIR, SEED, N_TEST_PER_ZONE
from dataset import make_dataset, make_grid, TwoMoonsDataset
from src.models import MLP
from src.metrics import abs_entropy, pos_fraction, mean_abs, participation_ratio

from evaluate import (
    make_zones, load_model, grad_scores, dualxda_scores,
    build_influence_analyzer, influence_scores,
)

DEVICE = torch.device("cpu")
ZONE_TO_REGION = {"in_dist": "clean", "patch": "sparse", "boundary": "noisy", "ood": "ood"}
REGION_ORDER = ["noisy", "sparse", "clean", "ood"]   # must match Cycle 2/3's feature/label convention


def run():
    rng = np.random.default_rng(SEED)
    X_train, y_train, _, _ = make_dataset()
    train_ds = TwoMoonsDataset(X_train, y_train)
    grid, xx, yy = make_grid(GRID_SIZE)
    zones, nn_dist = make_zones(X_train, grid)

    model = load_model(0)
    X_grid = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        y_pred_grid = model(X_grid).argmax(1)

    zone_names = ["in_dist", "patch", "boundary", "ood"]
    zone_samples = {}
    for name in zone_names:
        idx_pool = np.where(zones[name])[0]
        idx = rng.choice(idx_pool, size=min(N_TEST_PER_ZONE, len(idx_pool)), replace=False)
        zone_samples[name] = (X_grid[idx], y_pred_grid[idx])

    print("Computing raw scores for GradDot / GradCos / DualXDA per zone...")
    raw = {"graddot": {}, "gradcos": {}, "dualxda": {}, "influence": {}}
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        raw["graddot"][name] = grad_scores(model, train_ds, x_q, y_q, normalize=False)
        raw["gradcos"][name] = grad_scores(model, train_ds, x_q, y_q, normalize=True)
        raw["dualxda"][name] = dualxda_scores(model, train_ds, x_q, y_q)
        print(f"  {name} done")

    print("Computing Influence (EK-FAC) per zone...")
    analyzer = build_influence_analyzer(model, train_ds)
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        raw["influence"][name] = influence_scores(analyzer, train_ds, x_q, y_q, scores_name=f"pairwise_transfer_{name}")
        print(f"  {name} done")

    # Build the 5-feature vector, same construction as multiway_classifier.py
    X, y_region = [], []
    for zone in zone_names:
        n = raw["dualxda"][zone].shape[0]
        for i in range(n):
            row = [
                abs_entropy(raw["dualxda"][zone][i]),
                pos_fraction(raw["graddot"][zone][i]),
                mean_abs(raw["dualxda"][zone][i]),
                pos_fraction(raw["gradcos"][zone][i]),
                participation_ratio(raw["influence"][zone][i]),
            ]
            X.append(row)
            y_region.append(ZONE_TO_REGION[zone])

    X = np.array(X)
    y_idx = np.array([REGION_ORDER.index(r) for r in y_region])

    out_path = os.path.join(RESULTS_DIR, "transfer_features.pt")
    torch.save({"X": X, "y_idx": y_idx, "region_order": REGION_ORDER,
                "feature_names": ["dualxda_entropy", "graddot_posfrac", "dualxda_meanabs",
                                   "gradcos_posfrac", "influence_pr"],
                "zone_to_region": ZONE_TO_REGION}, out_path)
    print(f"\nSaved -> {out_path}  (X shape {X.shape})")


if __name__ == "__main__":
    run()
