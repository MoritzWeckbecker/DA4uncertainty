"""
Evaluate attribution-based uncertainty scores for Fashion-MNIST Experiment 1.

For each attribution method, for each region (noisy / sparse / clean):
  - Computes abs_entropy, pos_fraction, mean_abs per test sample
  - Plots violin + box distributions across regions
  - Prints a summary table

Usage:
    uv run python experiments/exp1_fmnist/evaluate.py [--method graddot|influence|dualxda|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from config import RESULTS_DIR
from src.metrics import compute_all

REGIONS  = ["noisy", "sparse", "clean", "ood"]
METHODS  = ["graddot", "gradcos", "influence", "dualxda"]
REGION_COLORS = {"noisy": "#e07b54", "sparse": "#5b8db8", "clean": "#6aab6a", "ood": "#9b59b6"}

METRIC_LABELS = {
    "abs_entropy":     "Entropy of |attribution|",
    "pos_fraction":    "Positive fraction",
    "mean_abs":        "Mean |attribution|",
    "mean_signed":     "Mean attribution (signed)",
    "var_attribution": "Variance of attribution",
}
METRIC_EXPECTED = {
    "abs_entropy":     "↑ noisy (aleatoric, flat diffuse)  |  ↓ sparse (concentrated)  |  ↑ ood (flat near-zero)",
    "pos_fraction":    "~0.5 noisy & ood  |  varies sparse",
    "mean_abs":        "moderate noisy  |  ↑ sparse (few large)  |  ↓ ood (near-zero)",
    "mean_signed":     "~0 if balanced  |  negative = net opponents  |  positive = net proponents",
    "var_attribution": "↑ sparse (few large values)  |  ↓ ood (flat near-zero)  |  moderate noisy",
}


def load_attributions(method: str) -> dict:
    path = os.path.join(RESULTS_DIR, f"attributions_{method}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No attribution file at {path}. Run run_attribution.py first.")
    return torch.load(path, map_location="cpu")


def compute_metrics(data: dict) -> dict[str, dict[str, list]]:
    """Returns {metric: {region: [values]}}"""
    out = {m: {r: [] for r in REGIONS} for m in METRIC_LABELS}
    for region in REGIONS:
        scores_matrix = data[region]   # (N_test, N_train)
        for i in range(scores_matrix.shape[0]):
            m = compute_all(scores_matrix[i])
            for key, val in m.items():
                out[key][region].append(val)
    return out


def print_table(metrics: dict[str, dict[str, list]], method: str):
    print(f"\n── {method.upper()} ──")
    header = f"{'Metric':<25} {'noisy':>10} {'sparse':>10} {'clean':>10}   Expected"
    print(header)
    print("─" * len(header))
    for key, label in METRIC_LABELS.items():
        row = f"{label:<25}"
        for region in REGIONS:
            vals = metrics[key][region]
            row += f"  {np.mean(vals):>8.4f}"
        row += f"   {METRIC_EXPECTED[key]}"
        print(row)


def plot_metrics(metrics: dict[str, dict[str, list]], method: str):
    fig, axes = plt.subplots(1, 5, figsize=(22, 4))
    fig.suptitle(f"Attribution-based uncertainty scores  —  {method}", fontsize=13)

    for ax, (key, label) in zip(axes, METRIC_LABELS.items()):
        data_per_region = [metrics[key][r] for r in REGIONS]
        parts = ax.violinplot(data_per_region, positions=range(len(REGIONS)),
                              showmedians=True, showextrema=False)
        for pc, region in zip(parts["bodies"], REGIONS):
            pc.set_facecolor(REGION_COLORS[region])
            pc.set_alpha(0.7)
        parts["cmedians"].set_color("black")
        ax.boxplot(data_per_region, positions=range(len(REGIONS)),
                   widths=0.15, patch_artist=False,
                   medianprops=dict(color="black", linewidth=0),
                   whiskerprops=dict(linewidth=0.8),
                   capprops=dict(linewidth=0.8),
                   flierprops=dict(marker=".", markersize=3, alpha=0.5))
        ax.set_xticks(range(len(REGIONS)))
        ax.set_xticklabels(REGIONS)
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(RESULTS_DIR, f"metrics_{method}.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot → {out_path}")


def run(method: str):
    data    = load_attributions(method)
    metrics = compute_metrics(data)
    print_table(metrics, method)
    plot_metrics(metrics, method)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="all",
                        choices=["graddot", "gradcos", "influence", "dualxda", "all"])
    args = parser.parse_args()

    methods = METHODS if args.method == "all" else [args.method]
    for m in methods:
        try:
            run(m)
        except FileNotFoundError as e:
            print(f"[SKIP] {e}")
