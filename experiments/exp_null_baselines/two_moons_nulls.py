"""
Experiment B — Two Moons null baselines (no training-data attribution).

Computes, over the same 150x150 grid used in exp0_two_moons:
  1. grad_norm      : ||grad_x L(f(x), argmax f(x))||  (test-side only)
  2. knn1_feat       : distance to nearest training point in penultimate-feature space
  3. knn5_feat       : mean distance to 5 nearest training points in feature space
  4. mahalanobis     : Mahalanobis distance to the (shared-covariance) class-conditional
                        Gaussian fit on training penultimate features

Compares each against ensemble epistemic uncertainty (already saved) via
Spearman rho, and reports patch/in-dist/OOD zone means using the same zone
definitions as exp0_two_moons/evaluate.py.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp0_two_moons"))

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from config import HIDDEN_DIMS, NUM_CLASSES, DROPOUT, GRID_SIZE, CKPT_DIR, RESULTS_DIR
from dataset import make_dataset, make_grid, TwoMoonsDataset
from src.models import MLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "two_moons")
os.makedirs(OUT_DIR, exist_ok=True)


def load_model(idx=0):
    m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"model_{idx}.pt"), map_location=DEVICE))
    m.eval()
    return m


def grad_norm_map(model, X_grid, batch=512):
    """Test-side loss gradient norm, no training data involved."""
    crit = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    with torch.no_grad():
        y_grid = model(X_grid.to(DEVICE)).argmax(1)

    norms = np.zeros(len(X_grid))
    for start in range(0, len(X_grid), batch):
        end = min(start + batch, len(X_grid))
        for i in range(start, end):
            model.zero_grad()
            x = X_grid[i:i+1].to(DEVICE)
            y = y_grid[i:i+1]
            loss = crit(model(x), y)
            loss.backward()
            g = torch.cat([p.grad.detach().flatten() for p in params])
            norms[i] = g.norm().item()
        if start % 2048 == 0:
            print(f"  grad_norm: {start}/{len(X_grid)}", flush=True)
    return norms


def feature_nulls(model, X_train, y_train, X_grid):
    with torch.no_grad():
        train_feat = model.features(torch.tensor(X_train, dtype=torch.float32).to(DEVICE)).cpu().numpy()
        grid_feat  = model.features(X_grid.to(DEVICE)).cpu().numpy()

    nn1 = NearestNeighbors(n_neighbors=1).fit(train_feat)
    d1, _ = nn1.kneighbors(grid_feat)
    knn1 = d1[:, 0]

    nn5 = NearestNeighbors(n_neighbors=5).fit(train_feat)
    d5, _ = nn5.kneighbors(grid_feat)
    knn5 = d5.mean(axis=1)

    # Mahalanobis distance to nearest class-conditional Gaussian (shared covariance,
    # as in Lee et al. 2018 Mahalanobis OOD detector)
    classes = np.unique(y_train)
    means = {c: train_feat[y_train == c].mean(axis=0) for c in classes}
    centered = np.concatenate([train_feat[y_train == c] - means[c] for c in classes], axis=0)
    cov = np.cov(centered, rowvar=False)
    cov_inv = np.linalg.pinv(cov + 1e-6 * np.eye(cov.shape[0]))

    maha = np.full(len(grid_feat), np.inf)
    for c in classes:
        diff = grid_feat - means[c]
        d = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
        maha = np.minimum(maha, d)
    maha = np.sqrt(np.maximum(maha, 0))

    return knn1, knn5, maha


def make_zones(X_train, grid):
    from config import SPARSE_PATCH, OOD_MIN_DIST
    nn = NearestNeighbors(n_neighbors=1).fit(X_train)
    nn_dist, _ = nn.kneighbors(grid)
    nn_dist = nn_dist[:, 0]
    x, y = grid[:, 0], grid[:, 1]
    patch = ((x >= SPARSE_PATCH["x_min"]) & (x <= SPARSE_PATCH["x_max"]) &
             (y >= SPARSE_PATCH["y_min"]) & (y <= SPARSE_PATCH["y_max"]))
    ood = (nn_dist > OOD_MIN_DIST) & ~patch
    in_dist = ~patch & ~ood
    return patch, ood, in_dist


def zone_means(arr, patch, ood, in_dist):
    return {"in_dist": float(arr[in_dist].mean()), "patch": float(arr[patch].mean()), "ood": float(arr[ood].mean())}


def run():
    X_train, y_train, _, _, _ = make_dataset()
    grid, xx, yy = make_grid(GRID_SIZE)
    X_grid = torch.tensor(grid, dtype=torch.float32)
    model = load_model(0)

    print("Computing grad_norm null (test-side only, no training data)...")
    gnorm = grad_norm_map(model, X_grid)

    print("Computing kNN / Mahalanobis nulls (penultimate feature space)...")
    knn1, knn5, maha = feature_nulls(model, X_train, y_train, X_grid)

    ale_ens = np.load(os.path.join(RESULTS_DIR, "aleatoric_ensemble.npy"))
    epi_ens = np.load(os.path.join(RESULTS_DIR, "epistemic_ensemble.npy"))
    patch, ood, in_dist = make_zones(X_train, grid)

    nulls = {"grad_norm": gnorm, "knn1_feat": knn1, "knn5_feat": knn5, "mahalanobis": maha}

    print(f"\n{'Null':<14} {'in_dist':>10} {'patch':>10} {'ood':>10}  {'rho vs epi':>10} {'rho vs ale':>10}")
    print("-" * 70)
    summary = {}
    for name, arr in nulls.items():
        zm = zone_means(arr, patch, ood, in_dist)
        r_epi, _ = spearmanr(arr, epi_ens)
        r_ale, _ = spearmanr(arr, ale_ens)
        summary[name] = {**zm, "rho_epi": float(r_epi), "rho_ale": float(r_ale)}
        print(f"{name:<14} {zm['in_dist']:>10.4f} {zm['patch']:>10.4f} {zm['ood']:>10.4f}  {r_epi:>10.3f} {r_ale:>10.3f}")
        np.save(os.path.join(OUT_DIR, f"{name}.npy"), arr)

    print(f"\nReference (from results.md): GradDot mean_abs rho vs epi = 0.955, ratio patch/outside = 3.44x")

    torch.save(summary, os.path.join(OUT_DIR, "summary.pt"))
    print(f"Saved -> {OUT_DIR}/summary.pt")


if __name__ == "__main__":
    run()
