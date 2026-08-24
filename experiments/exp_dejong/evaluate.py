"""
Evaluate deJong sweep results.

For each (experiment, method, region, metric) computes the Pearson correlation
coefficient between the mean attribution metric and the manipulation variable:

  Exp 1:  ρ(metric, −accuracy)   — higher -acc ↔ more epistemic uncertainty
  Exp 2:  ρ(metric,  noise_rate) — higher noise ↔ more aleatoric uncertainty

Consistency criteria (from de Jong et al.):
  Exp 1  EU metrics on OOD/sparse regions  → ρ should be high (↑)
  Exp 2  AU metrics on noisy regions       → ρ should be high (↑)

Orthogonality criteria:
  Exp 1  AU metrics on noisy regions       → ρ should be near zero
  Exp 2  EU metrics on OOD/sparse regions  → ρ should be near zero

Outputs:
  - Printed correlation tables (one per method per experiment)
  - Line plots: metric mean vs. sweep level, one line per region  →  exp{N}_lines_{method}.png
  - Heatmap:   ρ(region × metric) per method                     →  exp{N}_heatmap_{method}.png

Usage:
    uv run python experiments/exp_dejong/evaluate.py --experiment 1
    uv run python experiments/exp_dejong/evaluate.py --experiment 2
    uv run python experiments/exp_dejong/evaluate.py --experiment all
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import torch

from config import (
    DATASET_FRACTIONS, NOISE_RATES,
    METHODS, REGIONS, METRIC_NAMES, RESULTS_DIR,
)

REGION_COLORS = {"noisy": "#e07b54", "sparse": "#5b8db8", "clean": "#6aab6a", "ood": "#9b59b6"}
METRIC_LABELS = {
    "abs_entropy":     "Entropy |attr|",
    "pos_fraction":    "Pos. fraction",
    "mean_abs":        "Mean |attr|",
    "mean_signed":     "Mean attr (signed)",
    "var_attribution": "Var(attr)",
}

# Regions we expect to be sensitive to each experiment's manipulation
EU_REGIONS = ["sparse", "ood"]    # expected to respond in exp1 (dataset size)
AU_REGIONS = ["noisy"]            # expected to respond in exp2 (label noise)


# ── Loading ───────────────────────────────────────────────────────────────────

def load_results(experiment: int, method: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, f"exp{experiment}_{method}.pt")
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


# ── Correlation analysis ──────────────────────────────────────────────────────

def compute_correlations(results: dict, experiment: int) -> dict[str, dict[str, float]]:
    """
    Returns {region: {metric: rho}} where rho = Pearson ρ with the
    manipulation variable:
      Exp 1 → −accuracy  (so EU metrics should give positive ρ)
      Exp 2 →  noise_rate (so AU metrics should give positive ρ)
    """
    accs   = np.array(results["accuracies"])
    levels = np.array(results["fraction" if experiment == 1 else "noise_rate"])
    x      = -accs if experiment == 1 else levels

    corrs = {}
    for region in REGIONS:
        corrs[region] = {}
        for metric in METRIC_NAMES:
            y = np.array(results["metrics"][region][metric])
            if len(y) < 3:
                corrs[region][metric] = float("nan")
            else:
                xi = x[:len(y)]
                rho = float(np.corrcoef(xi, y)[0, 1])
                corrs[region][metric] = rho
    return corrs


# ── Printing ──────────────────────────────────────────────────────────────────

def print_table(corrs: dict, method: str, experiment: int):
    x_label = "ρ(metric, −acc)" if experiment == 1 else "ρ(metric, noise)"
    print(f"\n── Exp {experiment}  {method.upper()}  [{x_label}] ──")
    header = f"{'Metric':<22}" + "".join(f"  {r:>8}" for r in REGIONS)
    print(header)
    print("─" * len(header))
    for metric in METRIC_NAMES:
        row = f"{METRIC_LABELS[metric]:<22}"
        for region in REGIONS:
            v = corrs[region][metric]
            row += f"  {v:>8.3f}" if not np.isnan(v) else f"  {'nan':>8}"
        print(row)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_lines(results: dict, method: str, experiment: int):
    """
    Line plot: metric mean vs. sweep level, one line per region.
    One subplot per metric.
    """
    levels  = results["fraction" if experiment == 1 else "noise_rate"]
    n_done  = len(results["accuracies"])
    x       = levels[:n_done]
    x_label = "Training set fraction" if experiment == 1 else "Label noise rate"

    fig, axes = plt.subplots(1, len(METRIC_NAMES), figsize=(22, 4))
    title = (f"Exp {experiment} — {'Dataset size sweep' if experiment == 1 else 'Label noise sweep'}"
             f"  |  {method.upper()}")
    fig.suptitle(title, fontsize=12)

    for ax, metric in zip(axes, METRIC_NAMES):
        for region in REGIONS:
            y = results["metrics"][region][metric][:n_done]
            ax.plot(x, y, marker="o", label=region, color=REGION_COLORS[region], linewidth=1.8)
        ax.set_xlabel(x_label)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(METRIC_LABELS[metric])
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"exp{experiment}_lines_{method}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


def plot_heatmap(corrs: dict, method: str, experiment: int):
    """
    Heatmap: ρ values with regions on x-axis and metrics on y-axis.
    Red = negative ρ, white = 0, blue = positive ρ.
    """
    data = np.array([[corrs[r][m] for r in REGIONS] for m in METRIC_NAMES])

    fig, ax = plt.subplots(figsize=(6, 4))
    x_label = "ρ(metric, −acc)" if experiment == 1 else "ρ(metric, noise)"
    ax.set_title(f"Exp {experiment}  {method.upper()}  [{x_label}]", fontsize=11)

    im = ax.imshow(data, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
    ax.set_xticks(range(len(REGIONS)))
    ax.set_xticklabels(REGIONS)
    ax.set_yticks(range(len(METRIC_NAMES)))
    ax.set_yticklabels([METRIC_LABELS[m] for m in METRIC_NAMES])

    for i, metric in enumerate(METRIC_NAMES):
        for j, region in enumerate(REGIONS):
            v = corrs[region][metric]
            ax.text(j, i, f"{v:.2f}" if not np.isnan(v) else "—",
                    ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.5 else "black")

    plt.colorbar(im, ax=ax, label="Pearson ρ")
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"exp{experiment}_heatmap_{method}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


def plot_combined_heatmaps(all_corrs: dict, experiment: int, available_methods: list[str]):
    """
    Side-by-side heatmaps for all methods in one figure.
    """
    n = len(available_methods)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4), squeeze=False)
    x_label = "ρ(metric, −acc)" if experiment == 1 else "ρ(metric, noise)"
    fig.suptitle(f"Exp {experiment} — all methods  [{x_label}]", fontsize=12)

    for ax, method in zip(axes[0], available_methods):
        corrs = all_corrs[method]
        data  = np.array([[corrs[r][m] for r in REGIONS] for m in METRIC_NAMES])
        im    = ax.imshow(data, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
        ax.set_title(method.upper())
        ax.set_xticks(range(len(REGIONS)))
        ax.set_xticklabels(REGIONS, fontsize=9)
        ax.set_yticks(range(len(METRIC_NAMES)))
        ax.set_yticklabels([METRIC_LABELS[m] for m in METRIC_NAMES], fontsize=9)
        for i, metric in enumerate(METRIC_NAMES):
            for j, region in enumerate(REGIONS):
                v = corrs[region][metric]
                ax.text(j, i, f"{v:.2f}" if not np.isnan(v) else "—",
                        ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > 0.5 else "black")
        plt.colorbar(im, ax=ax, label="ρ")

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"exp{experiment}_heatmap_all.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Orchestration ─────────────────────────────────────────────────────────────

def evaluate_experiment(experiment: int):
    available = []
    all_corrs = {}

    for method in METHODS:
        results = load_results(experiment, method)
        if results is None:
            print(f"[SKIP] No results for exp{experiment}/{method}")
            continue
        n_done = len(results["accuracies"])
        levels = DATASET_FRACTIONS if experiment == 1 else NOISE_RATES
        if n_done < len(levels):
            print(f"[WARN] exp{experiment}/{method}: only {n_done}/{len(levels)} levels done — partial results")

        corrs = compute_correlations(results, experiment)
        print_table(corrs, method, experiment)
        plot_lines(results, method, experiment)
        plot_heatmap(corrs, method, experiment)
        all_corrs[method] = corrs
        available.append(method)

    if len(available) > 1:
        plot_combined_heatmaps(all_corrs, experiment, available)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all", choices=["1", "2", "all"])
    args = parser.parse_args()

    experiments = [1, 2] if args.experiment == "all" else [int(args.experiment)]
    for exp in experiments:
        evaluate_experiment(exp)
