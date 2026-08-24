"""
Entropy CDF plot for Experiment 1 (CIFAR-10 and Fashion-MNIST).

For each (dataset, method), computes the entropy of the attribution vector
(entropy of normalised |attribution|) for every test sample, then plots a
CDF per region (sparse / noisy / clean / OOD) in a single figure.

Layout: 2 rows (datasets) × 4 columns (methods), each subplot = 4 CDFs.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

from src.metrics import abs_entropy

# ── config ────────────────────────────────────────────────────────────────────
DATASETS = {
    "CIFAR-10":       "results/exp1_cifar10",
    "Fashion-MNIST":  "results/exp1_fmnist",
}
METHODS  = ["graddot", "gradcos", "influence", "dualxda"]
METHOD_LABELS = {
    "graddot":   "GradDot",
    "gradcos":   "GradCos",
    "influence": "Influence",
    "dualxda":   "DualXDA",
}
REGIONS = ["sparse", "noisy", "clean", "ood"]
REGION_COLORS = {
    "sparse": "#5b8db8",
    "noisy":  "#e07b54",
    "clean":  "#6aab6a",
    "ood":    "#9b59b6",
}

# ── helpers ───────────────────────────────────────────────────────────────────

def compute_entropies(attr_matrix: torch.Tensor) -> np.ndarray:
    """attr_matrix: (N_test, N_train) → array of N_test entropy values."""
    return np.array([abs_entropy(attr_matrix[i]) for i in range(attr_matrix.shape[0])])


def empirical_cdf(values: np.ndarray):
    """Returns (sorted_values, cdf_probabilities)."""
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    # Prepend the leftmost edge so CDF starts at 0
    x = np.concatenate([[x[0]], x])
    y = np.concatenate([[0.0], y])
    return x, y


# ── main ──────────────────────────────────────────────────────────────────────

F_LO, F_HI = 0.01, 0.99  # zoom range

fig, axes = plt.subplots(
    len(DATASETS), len(METHODS),
    figsize=(18, 8),
    sharey=True,
)
fig.suptitle("CDF of attribution entropy by region — Experiment 1", fontsize=14, y=1.01)

for row_idx, (ds_label, ds_path) in enumerate(DATASETS.items()):
    for col_idx, method in enumerate(METHODS):
        ax = axes[row_idx][col_idx]

        attr_path = os.path.join(ds_path, f"attributions_{method}.pt")
        data = torch.load(attr_path, map_location="cpu", weights_only=False)

        x_lo_all, x_hi_all = [], []
        for region in REGIONS:
            entropies = compute_entropies(data[region])
            x, y = empirical_cdf(entropies)
            ax.step(x, y, where="post",
                    color=REGION_COLORS[region],
                    linewidth=2.0,
                    label=region)
            # collect x values within the zoom band for axis limits
            mask = (y >= F_LO) & (y <= F_HI)
            if mask.any():
                x_lo_all.append(x[mask].min())
                x_hi_all.append(x[mask].max())

        # set x limits to the union of zoomed ranges across all regions
        if x_lo_all:
            margin = (max(x_hi_all) - min(x_lo_all)) * 0.05
            ax.set_xlim(min(x_lo_all) - margin, max(x_hi_all) + margin)
        ax.set_ylim(F_LO, F_HI)
        ax.grid(True, alpha=0.25)

        if row_idx == 0:
            ax.set_title(METHOD_LABELS[method], fontsize=12)
        if col_idx == 0:
            ax.set_ylabel(f"{ds_label}\nCDF", fontsize=11)
        if row_idx == len(DATASETS) - 1:
            ax.set_xlabel("Entropy", fontsize=10)

# Shared legend (bottom centre)
legend_handles = [
    mlines.Line2D([], [], color=REGION_COLORS[r], linewidth=2, label=r)
    for r in REGIONS
]
fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=len(REGIONS),
    frameon=True,
    fontsize=10,
    bbox_to_anchor=(0.5, -0.04),
)

plt.tight_layout()

out_path = "results/entropy_cdf_exp1.png"
os.makedirs(os.path.dirname(out_path), exist_ok=True)
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved → {out_path}")
plt.show()
