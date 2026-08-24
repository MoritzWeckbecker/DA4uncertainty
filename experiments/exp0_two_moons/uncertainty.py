"""
Baseline uncertainty estimation for Two Moons via:
  - Deep Ensembles   (epistemic = inter-model variance, aleatoric = mean entropy)
  - MC Dropout       (same decomposition via multiple stochastic forward passes)

Produces heatmaps over the 2D input space grid.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from config import (
    HIDDEN_DIMS, NUM_CLASSES, DROPOUT, N_ENSEMBLE, MC_T,
    GRID_SIZE, CKPT_DIR, RESULTS_DIR, SEED,
)
from dataset import make_dataset, make_grid, TwoMoonsDataset
from src.models import MLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from config import SPARSE_PATCH


def load_ensemble() -> list[MLP]:
    models = []
    for i in range(N_ENSEMBLE):
        m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"model_{i}.pt"), map_location=DEVICE))
        m.eval()
        models.append(m)
    return models


def load_mc_model() -> MLP:
    m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, "mc_model.pt"), map_location=DEVICE))
    return m


def _entropy(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy of probability vectors. Shape: (...,) → scalar per row."""
    return -(probs * (probs + 1e-10).log()).sum(-1)


# ── Ensemble decomposition ────────────────────────────────────────────────────

def ensemble_uncertainty(models: list[MLP], X: torch.Tensor):
    """
    Returns (aleatoric, epistemic) tensors of shape (N,).

    aleatoric ≈ E_θ[H[p(y|x,θ)]]   — mean of per-model predictive entropies
    epistemic ≈ H[E_θ[p(y|x,θ)]]   − E_θ[H[p(y|x,θ)]]   (mutual information)
    """
    X = X.to(DEVICE)
    member_probs = []
    with torch.no_grad():
        for m in models:
            logits = m(X)
            member_probs.append(F.softmax(logits, dim=-1))

    stacked   = torch.stack(member_probs, dim=0)       # (M, N, C)
    mean_prob = stacked.mean(0)                         # (N, C)

    total_unc = _entropy(mean_prob)                     # H[E[p]] — total
    aleatoric = _entropy(stacked).mean(0)               # E[H[p]] — aleatoric
    epistemic = (total_unc - aleatoric).clamp(min=0)    # mutual info — epistemic

    return aleatoric.cpu().numpy(), epistemic.cpu().numpy()


# ── MC Dropout decomposition ──────────────────────────────────────────────────

def mc_dropout_uncertainty(model: MLP, X: torch.Tensor, T: int = MC_T):
    """Same decomposition as ensemble but using T stochastic passes."""
    X = X.to(DEVICE)
    model.train()   # keep dropout active
    passes = []
    with torch.no_grad():
        for _ in range(T):
            passes.append(F.softmax(model(X), dim=-1))

    stacked   = torch.stack(passes, dim=0)   # (T, N, C)
    mean_prob = stacked.mean(0)

    total_unc = _entropy(mean_prob)
    aleatoric = _entropy(stacked).mean(0)
    epistemic = (total_unc - aleatoric).clamp(min=0)

    return aleatoric.cpu().numpy(), epistemic.cpu().numpy()


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_heatmaps(method: str, aleatoric: np.ndarray, epistemic: np.ndarray,
                  X_train: np.ndarray, y_train: np.ndarray, xx, yy):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Two Moons uncertainty — {method}", fontsize=13)

    for ax, vals, title in zip(
        axes,
        [aleatoric, epistemic],
        ["Aleatoric uncertainty", "Epistemic uncertainty"],
    ):
        im = ax.contourf(xx, yy, vals.reshape(xx.shape), levels=50, cmap="hot_r", alpha=0.85)
        plt.colorbar(im, ax=ax)
        ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
                   c="steelblue", s=6, alpha=0.5, label="class 0")
        ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
                   c="tomato", s=6, alpha=0.5, label="class 1")
        # Highlight sparse patch
        rect = patches.Rectangle(
            (SPARSE_PATCH["x_min"], SPARSE_PATCH["y_min"]),
            SPARSE_PATCH["x_max"] - SPARSE_PATCH["x_min"],
            SPARSE_PATCH["y_max"] - SPARSE_PATCH["y_min"],
            linewidth=1.5, edgecolor="lime", facecolor="none", linestyle="--",
        )
        ax.add_patch(rect)
        ax.set_title(title)
        ax.legend(markerscale=2, fontsize=8)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"uncertainty_{method}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X_train, y_train, _, _, _ = make_dataset()
    grid, xx, yy = make_grid(GRID_SIZE)
    X_grid = torch.tensor(grid, dtype=torch.float32)

    # ── Ensemble ──────────────────────────────────────────────────────────────
    print("Computing ensemble uncertainty…")
    models = load_ensemble()
    ale_ens, epi_ens = ensemble_uncertainty(models, X_grid)
    np.save(os.path.join(RESULTS_DIR, "aleatoric_ensemble.npy"), ale_ens)
    np.save(os.path.join(RESULTS_DIR, "epistemic_ensemble.npy"), epi_ens)
    plot_heatmaps("ensemble", ale_ens, epi_ens, X_train, y_train, xx, yy)

    # ── MC Dropout ────────────────────────────────────────────────────────────
    print("Computing MC Dropout uncertainty…")
    mc_model = load_mc_model()
    ale_mc, epi_mc = mc_dropout_uncertainty(mc_model, X_grid)
    np.save(os.path.join(RESULTS_DIR, "aleatoric_mcdropout.npy"), ale_mc)
    np.save(os.path.join(RESULTS_DIR, "epistemic_mcdropout.npy"), epi_mc)
    plot_heatmaps("mc_dropout", ale_mc, epi_mc, X_train, y_train, xx, yy)

    print("Uncertainty estimation complete.")


if __name__ == "__main__":
    run()
