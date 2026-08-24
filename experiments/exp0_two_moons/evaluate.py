"""
Evaluate Two Moons: per-zone attribution statistics and Spearman correlations.

Three zones are defined:
  in_distribution  — grid points with training data nearby (not patch, not OOD)
  patch            — sparse support: training data deleted in this rectangle
  ood              — no training data within OOD_MIN_DIST (outer grid edges)

For each attribution method and metric, we report mean values per zone and
rank correlations against the ensemble-based ground-truth uncertainty.

Usage:
    uv run python experiments/exp0_two_moons/evaluate.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import RESULTS_DIR, GRID_SIZE, SPARSE_PATCH, OOD_MIN_DIST
from dataset import make_dataset, make_grid

METHODS = ["graddot", "gradcos", "influence", "dualxda"]
ZONE_COLORS = {"in_dist": "#4c9be8", "patch": "#e07b54", "ood": "#7bc47b"}
ZONE_LABELS = {"in_dist": "In-distribution", "patch": "Sparse patch (sparse support)", "ood": f"OOD (dist > {OOD_MIN_DIST})"}


def load(name: str) -> np.ndarray:
    return np.load(os.path.join(RESULTS_DIR, f"{name}.npy"))


def dist_to_nearest(X_train: np.ndarray, grid: np.ndarray) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(X_train)
    dists, _ = nn.kneighbors(grid)
    return dists[:, 0]


def make_zones(X_train: np.ndarray, grid: np.ndarray):
    """Return (patch_mask, ood_mask, id_mask, nn_dist) for the evaluation grid."""
    nn_dist = dist_to_nearest(X_train, grid)
    x, y    = grid[:, 0], grid[:, 1]
    patch   = (
        (x >= SPARSE_PATCH["x_min"]) & (x <= SPARSE_PATCH["x_max"]) &
        (y >= SPARSE_PATCH["y_min"]) & (y <= SPARSE_PATCH["y_max"])
    )
    ood    = (nn_dist > OOD_MIN_DIST) & ~patch
    in_dist = ~patch & ~ood
    return patch, ood, in_dist, nn_dist


def zone_means(arr: np.ndarray, patch, ood, in_dist) -> dict:
    return {
        "in_dist": float(arr[in_dist].mean()),
        "patch":   float(arr[patch].mean()),
        "ood":     float(arr[ood].mean()),
    }


def run():
    X_train, y_train, _, _, _ = make_dataset()
    grid, xx, yy = make_grid(GRID_SIZE)

    ale_ens = load("aleatoric_ensemble")
    epi_ens = load("epistemic_ensemble")
    patch, ood, in_dist, nn_dist = make_zones(X_train, grid)

    print(f"\nZone sizes:  in_dist={in_dist.sum()}  patch={patch.sum()}  ood={ood.sum()}")

    # ── Baseline zone means ───────────────────────────────────────────────────
    print("\n── Baseline (ensemble) zone means ──")
    for name, arr in [("aleatoric", ale_ens), ("epistemic", epi_ens), ("nn_dist", nn_dist)]:
        zm = zone_means(arr, patch, ood, in_dist)
        print(f"  {name:<12}  in_dist={zm['in_dist']:.4f}  patch={zm['patch']:.4f}  ood={zm['ood']:.4f}")

    # ── Per-method zone means + correlations ──────────────────────────────────
    print(f"\n── Attribution metrics by zone ──")
    print(f"  Three-way prediction:")
    print(f"    aleatoric (in_dist boundary)  → moderate mean_abs,  high entropy")
    print(f"    epistemic sparse (patch)      → HIGH   mean_abs,    low  entropy")
    print(f"    epistemic OOD                 → LOW    mean_abs,    high entropy")

    header = f"\n{'Method':<12} {'metric':<10} {'in_dist':>10} {'patch':>10} {'ood':>10}  {'ρ↔epi':>8} {'ρ↔ale':>8} {'ρ↔nn':>8}"
    print(header)
    print("─" * len(header))

    for method in METHODS:
        try:
            ent  = load(f"entropy_{method}")
            mabs = load(f"mean_abs_{method}")
        except FileNotFoundError:
            print(f"{method:<12}  [no data]")
            continue

        for label, arr in [("entropy", ent), ("mean_abs", mabs)]:
            zm = zone_means(arr, patch, ood, in_dist)
            r_epi, _ = spearmanr(arr, epi_ens)
            r_ale, _ = spearmanr(arr, ale_ens)
            r_nn,  _ = spearmanr(arr, nn_dist)
            name_col = method if label == "entropy" else ""
            print(f"{name_col:<12} {label:<10} {zm['in_dist']:>10.4f} {zm['patch']:>10.4f} {zm['ood']:>10.4f}  {r_epi:>8.3f} {r_ale:>8.3f} {r_nn:>8.3f}")
        print()

    # ── Plots ─────────────────────────────────────────────────────────────────
    _plot_zones(ale_ens, epi_ens, nn_dist, patch, ood, in_dist, X_train, y_train, xx, yy)
    _plot_attribution_zones(patch, ood, in_dist, X_train, y_train, xx, yy)


def _plot_zones(ale_ens, epi_ens, nn_dist, patch, ood, in_dist, X_train, y_train, xx, yy):
    """Baseline uncertainty maps with zone overlays."""
    grid_shape = xx.shape

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle("Ground-truth uncertainty + zone definitions", fontsize=12)

    zone_overlay = np.zeros(len(patch))
    zone_overlay[in_dist] = 0
    zone_overlay[patch]   = 1
    zone_overlay[ood]     = 2

    for ax, vals, title, cmap in zip(
        axes,
        [ale_ens, epi_ens, nn_dist],
        ["Ensemble aleatoric", "Ensemble epistemic", "Dist to nearest train point"],
        ["hot_r", "hot_r", "Blues"],
    ):
        im = ax.contourf(xx, yy, vals.reshape(grid_shape), levels=50, cmap=cmap, alpha=0.80)
        plt.colorbar(im, ax=ax)
        # Zone outlines
        ax.contour(xx, yy, (patch).reshape(grid_shape).astype(float),
                   levels=[0.5], colors=["#e07b54"], linewidths=1.5, linestyles="--")
        ax.contour(xx, yy, (ood).reshape(grid_shape).astype(float),
                   levels=[0.5], colors=["#7bc47b"], linewidths=1.5, linestyles=":")
        ax.scatter(X_train[y_train==0, 0], X_train[y_train==0, 1], c="steelblue", s=4, alpha=0.4)
        ax.scatter(X_train[y_train==1, 0], X_train[y_train==1, 1], c="tomato",    s=4, alpha=0.4)
        ax.set_title(title)

    legend_handles = [
        mpatches.Patch(edgecolor="#e07b54", facecolor="none", linestyle="--", linewidth=1.5, label="Sparse patch (sparse support)"),
        mpatches.Patch(edgecolor="#7bc47b", facecolor="none", linestyle=":",  linewidth=1.5, label=f"OOD zone (dist > {OOD_MIN_DIST})"),
    ]
    axes[-1].legend(handles=legend_handles, fontsize=8, loc="lower right")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "ground_truth_zones.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def _plot_attribution_zones(patch, ood, in_dist, X_train, y_train, xx, yy):
    """Per-zone bar charts for each attribution metric and method."""
    metrics = ["entropy", "mean_abs"]
    metric_labels = {"entropy": "Attribution entropy", "mean_abs": "Mean |attribution|"}
    zones  = ["in_dist", "patch", "ood"]

    available = []
    data = {}
    for method in METHODS:
        try:
            data[method] = {
                "entropy":  load(f"entropy_{method}"),
                "mean_abs": load(f"mean_abs_{method}"),
            }
            available.append(method)
        except FileNotFoundError:
            pass

    if not available:
        return

    fig, axes = plt.subplots(len(metrics), len(available),
                              figsize=(4 * len(available), 3.5 * len(metrics)))
    fig.suptitle("Mean attribution metric by uncertainty zone", fontsize=12)

    for row, metric in enumerate(metrics):
        for col, method in enumerate(available):
            ax  = axes[row][col]
            arr = data[method][metric]
            zm  = zone_means(arr, patch, ood, in_dist)
            vals   = [zm[z] for z in zones]
            colors = [ZONE_COLORS[z] for z in zones]
            bars = ax.bar(zones, vals, color=colors, edgecolor="black", linewidth=0.6)
            ax.set_title(f"{method} — {metric_labels[metric]}", fontsize=9)
            ax.set_ylabel(metric_labels[metric], fontsize=8)
            ax.set_xticks(range(len(zones)))
            ax.set_xticklabels(["in-dist", "patch\n(sparse)", "OOD"], fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            # Annotate bars
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002 * max(vals),
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "attribution_zone_bars.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


if __name__ == "__main__":
    run()
