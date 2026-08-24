"""
Experiment D — Ridge-head (dense-coefficient) surrogate on Two Moons.

Tests the "sparsity is a liability" hypothesis from the review: DualXDA's
mean_abs is *negatively* correlated with ensemble epistemic uncertainty in
the sparse patch (rho = -0.62), the opposite of Fashion-MNIST. The suspected
cause is that the SVM's hinge-loss solution is sparse -- non-support-vector
training points get exactly zero attribution -- so whether the patch "looks"
epistemic to DualXDA depends on which few points happen to be active support
vectors nearby, not on data density per se.

Fix: replace the sparse SVM head with a dense linear (ridge) classifier on
the same frozen penultimate features. Binary kernel ridge regression on
one-hot targets t in {-1, +1} has the closed form dual
    alpha = (K + lambda I)^-1 t
and every training point gets a nonzero alpha_i (dense), so the attribution
decomposition score(x) = sum_i alpha_i * K(x, x_i) has no on/off support-set
structure. If rho flips positive on Two Moons with the ridge head while
keeping the DualXDA-style attribute() interface (per-training-point signed
contribution), that confirms sparsity (not the feature space or the linear
form) is the mechanism behind DualXDA's Two Moons failure.

Implemented as a standalone module -- no changes to the dualxda package.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp0_two_moons"))

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from config import HIDDEN_DIMS, NUM_CLASSES, DROPOUT, GRID_SIZE, CKPT_DIR, RESULTS_DIR
from dataset import make_dataset, make_grid
from src.models import MLP
from src.metrics import compute_all

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID_BATCH = 200
LAMBDA = 1e-2   # ridge regularisation
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "two_moons")
os.makedirs(OUT_DIR, exist_ok=True)


def load_model(idx=0):
    m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"model_{idx}.pt"), map_location=DEVICE))
    m.eval()
    return m


class RidgeDA:
    """
    Binary linear kernel-ridge classifier on frozen penultimate features,
    fit once, with a DualXDA-style attribute() interface.

    y in {0,1} -> t in {-1,+1}. Linear kernel K(x, x_i) = <f(x), f(x_i)>.
    alpha = (K_train + lambda I)^-1 t   (dense: every training point active)
    score(x) = sum_i alpha_i * <f(x), f(x_i)>
    Per-training-point signed contribution: alpha_i * <f(x), f(x_i)>.
    """

    def __init__(self, model, X_train, y_train, lam=LAMBDA):
        self.model = model
        with torch.no_grad():
            self.train_feat = model.features(
                torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
            )  # (N, D)
        t = torch.tensor(np.where(y_train == 1, 1.0, -1.0), dtype=torch.float32, device=DEVICE)
        K = self.train_feat @ self.train_feat.T   # (N, N) linear kernel
        N = K.shape[0]
        self.alpha = torch.linalg.solve(K + lam * torch.eye(N, device=DEVICE), t)  # (N,)
        print(f"RidgeDA fit: N_train={N}, all {N} points have nonzero alpha "
              f"(min|alpha|={self.alpha.abs().min().item():.2e}, dense by construction)")

    def attribute(self, x):
        """Returns (N_query, N_train) signed per-training-point contribution to the score."""
        with torch.no_grad():
            f = self.model.features(x.to(DEVICE))          # (Nq, D)
            crosscorr = f @ self.train_feat.T                # (Nq, N_train)
            xpl = self.alpha[None, :] * crosscorr
        return xpl.cpu()


def run():
    X_train, y_train, _, _, _ = make_dataset()
    grid, xx, yy = make_grid(GRID_SIZE)
    X_grid = torch.tensor(grid, dtype=torch.float32)
    model = load_model(0)

    print("Fitting RidgeDA (dense dual coefficients) on Two Moons penultimate features...")
    ridge = RidgeDA(model, X_train, y_train)

    entropy_map = np.zeros(len(grid))
    mean_abs_map = np.zeros(len(grid))
    for start in range(0, len(grid), GRID_BATCH):
        end = min(start + GRID_BATCH, len(grid))
        xpl = ridge.attribute(X_grid[start:end])
        for i in range(end - start):
            m = compute_all(xpl[i])
            entropy_map[start + i] = m["abs_entropy"]
            mean_abs_map[start + i] = m["mean_abs"]
        if start % 4000 == 0:
            print(f"  {start}/{len(grid)}", flush=True)

    np.save(os.path.join(OUT_DIR, "entropy_ridge.npy"), entropy_map)
    np.save(os.path.join(OUT_DIR, "mean_abs_ridge.npy"), mean_abs_map)

    # zones (same definitions as exp0 evaluate.py)
    from config import SPARSE_PATCH, OOD_MIN_DIST
    nn = NearestNeighbors(n_neighbors=1).fit(X_train)
    nn_dist, _ = nn.kneighbors(grid)
    nn_dist = nn_dist[:, 0]
    x, y = grid[:, 0], grid[:, 1]
    patch = ((x >= SPARSE_PATCH["x_min"]) & (x <= SPARSE_PATCH["x_max"]) &
             (y >= SPARSE_PATCH["y_min"]) & (y <= SPARSE_PATCH["y_max"]))
    ood = (nn_dist > OOD_MIN_DIST) & ~patch
    in_dist = ~patch & ~ood

    epi_ens = np.load(os.path.join(RESULTS_DIR, "epistemic_ensemble.npy"))
    ale_ens = np.load(os.path.join(RESULTS_DIR, "aleatoric_ensemble.npy"))

    r_epi_mabs, _ = spearmanr(mean_abs_map, epi_ens)
    r_ale_mabs, _ = spearmanr(mean_abs_map, ale_ens)
    r_epi_ent, _ = spearmanr(entropy_map, epi_ens)

    print(f"\n{'Zone':<10} {'entropy':>10} {'mean_abs':>10}")
    for name, mask in [("in_dist", in_dist), ("patch", patch), ("ood", ood)]:
        print(f"{name:<10} {entropy_map[mask].mean():>10.4f} {mean_abs_map[mask].mean():>10.4f}")

    print(f"\nmean_abs ratio (patch/in_dist): {mean_abs_map[patch].mean() / mean_abs_map[in_dist].mean():.3f}x")
    print(f"rho(mean_abs, epistemic) = {r_epi_mabs:.3f}   (DualXDA reference: -0.621)")
    print(f"rho(mean_abs, aleatoric) = {r_ale_mabs:.3f}")
    print(f"rho(entropy, epistemic)  = {r_epi_ent:.3f}")

    summary = {
        "zones": {
            "in_dist": {"entropy": float(entropy_map[in_dist].mean()), "mean_abs": float(mean_abs_map[in_dist].mean())},
            "patch": {"entropy": float(entropy_map[patch].mean()), "mean_abs": float(mean_abs_map[patch].mean())},
            "ood": {"entropy": float(entropy_map[ood].mean()), "mean_abs": float(mean_abs_map[ood].mean())},
        },
        "rho_epi_mabs": float(r_epi_mabs), "rho_ale_mabs": float(r_ale_mabs), "rho_epi_ent": float(r_epi_ent),
        "patch_ratio": float(mean_abs_map[patch].mean() / mean_abs_map[in_dist].mean()),
    }
    torch.save(summary, os.path.join(OUT_DIR, "ridge_summary.pt"))
    print(f"\nSaved -> {OUT_DIR}/ridge_summary.pt")


if __name__ == "__main__":
    run()
