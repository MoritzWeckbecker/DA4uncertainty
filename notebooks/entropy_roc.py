"""
ROC curves for pairwise region separation — Experiment 1 (CIFAR-10 and Fashion-MNIST).

For each (dataset, method), uses the attribution entropy as a score and draws
one ROC curve per pair of regions (C(4,2) = 6 pairs).  AUROC is printed in
the legend.

Layout: 2 rows (datasets) × 4 columns (methods), each subplot = 6 ROC curves.
Two separate figures are saved (one per dataset), plus a combined figure.
"""

import sys, os, itertools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from sklearn.metrics import roc_curve, roc_auc_score

from src.metrics import abs_entropy

# ── config ────────────────────────────────────────────────────────────────────
DATASETS = {
    "CIFAR-10":      "results/exp1_cifar10",
    "Fashion-MNIST": "results/exp1_fmnist",
}
METHODS = ["graddot", "gradcos", "influence", "dualxda"]
METHOD_LABELS = {
    "graddot":   "GradDot",
    "gradcos":   "GradCos",
    "influence": "Influence",
    "dualxda":   "DualXDA",
}
REGIONS = ["sparse", "noisy", "clean", "ood"]
PAIRS   = list(itertools.combinations(REGIONS, 2))

# one colour per pair
PAIR_COLORS = {
    ("sparse", "noisy"):  "#e07b54",
    ("sparse", "clean"):  "#6aab6a",
    ("sparse", "ood"):    "#9b59b6",
    ("noisy",  "clean"):  "#3498db",
    ("noisy",  "ood"):    "#e74c3c",
    ("clean",  "ood"):    "#f39c12",
}

# ── helpers ───────────────────────────────────────────────────────────────────

def compute_entropies(attr_matrix: torch.Tensor) -> np.ndarray:
    return np.array([abs_entropy(attr_matrix[i]) for i in range(attr_matrix.shape[0])])


def roc_for_pair(ent_a: np.ndarray, ent_b: np.ndarray):
    """ROC curve with A=1, B=0.  Always returns AUROC >= 0.5 (flips if needed)."""
    scores = np.concatenate([ent_a, ent_b])
    labels = np.concatenate([np.ones(len(ent_a)), np.zeros(len(ent_b))])
    auroc  = roc_auc_score(labels, scores)
    if auroc < 0.5:          # flip direction so the curve is above the diagonal
        auroc  = 1.0 - auroc
        labels = 1 - labels
    fpr, tpr, _ = roc_curve(labels, scores)
    return fpr, tpr, auroc


def draw_subplot(ax, entropies: dict, title: str = "", xlabel: bool = False, ylabel: str = ""):
    """Draw 6 ROC curves on ax; entropies = {region: np.ndarray}."""
    for (a, b) in PAIRS:
        fpr, tpr, auroc = roc_for_pair(entropies[a], entropies[b])
        color = PAIR_COLORS[(a, b)]
        ax.plot(fpr, tpr, color=color, linewidth=1.8,
                label=f"{a} vs {b}  (AUC={auroc:.2f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    if title:
        ax.set_title(title, fontsize=11)
    if xlabel:
        ax.set_xlabel("FPR", fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)

    legend = ax.legend(fontsize=7, loc="lower right", framealpha=0.85,
                       handlelength=1.2, labelspacing=0.3)


# ── build entropies cache ─────────────────────────────────────────────────────

cache = {}   # (ds_label, method) → {region: np.ndarray}
for ds_label, ds_path in DATASETS.items():
    for method in METHODS:
        attr_path = os.path.join(ds_path, f"attributions_{method}.pt")
        data = torch.load(attr_path, map_location="cpu", weights_only=False)
        cache[(ds_label, method)] = {r: compute_entropies(data[r]) for r in REGIONS}


# ── combined figure  (2 rows × 4 cols) ───────────────────────────────────────

fig, axes = plt.subplots(
    len(DATASETS), len(METHODS),
    figsize=(18, 9),
)
fig.suptitle("ROC curves — attribution entropy as region separator\n(CIFAR-10 top, Fashion-MNIST bottom)",
             fontsize=13, y=1.01)

for row_idx, (ds_label, _) in enumerate(DATASETS.items()):
    for col_idx, method in enumerate(METHODS):
        ax      = axes[row_idx][col_idx]
        ent     = cache[(ds_label, method)]
        is_last_row = row_idx == len(DATASETS) - 1
        ylabel  = f"{ds_label}\nTPR" if col_idx == 0 else ""
        draw_subplot(ax, ent,
                     title=METHOD_LABELS[method] if row_idx == 0 else "",
                     xlabel=is_last_row,
                     ylabel=ylabel)

plt.tight_layout()
out_path = "results/roc_entropy_exp1.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved → {out_path}")
plt.show()
