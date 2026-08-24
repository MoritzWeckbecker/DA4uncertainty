"""
Visualisations for the clean deJong sweep experiments.

Produces one figure per experiment (+ a combined overview):

  clean_dejong_exp{N}_grid.png
      Rows = methods, columns = metrics.
      Each cell: one line showing the metric mean vs. sweep level,
      secondary y-axis for test accuracy.
      ONE line per metric — no region splitting.

  clean_dejong_overview.png
      Side-by-side summary for both experiments using a single representative
      metric, styled after de Jong et al. Fig. 2.

Usage:
    uv run python experiments/clean_dejong/plot.py [--experiment 1|2|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import torch

from config import (
    DATASET_FRACTIONS, NOISE_RATES,
    METHODS, METRIC_NAMES, RESULTS_DIR,
)

METHOD_LABEL = {"graddot": "GradDot", "gradcos": "GradCos",
                "influence": "Influence", "dualxda": "DualXDA"}
METRIC_COLOR = {
    "abs_entropy":     "#e07b54",
    "pos_fraction":    "#5b8db8",
    "mean_abs":        "#6aab6a",
    "mean_signed":     "#9b59b6",
    "var_attribution": "#c0a020",
}
METRIC_LABEL = {
    "abs_entropy":     "Entropy |attr|",
    "pos_fraction":    "Positive fraction",
    "mean_abs":        "Mean |attr|",
    "mean_signed":     "Mean attr (signed)",
    "var_attribution": "Var(attr)",
}
ACC_COLOR  = "#333333"
GRID_ALPHA = 0.25


# ── Helpers ───────────────────────────────────────────────────────────────────

def load(experiment: int, method: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, f"exp{experiment}_{method}.pt")
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def levels_and_accs(results: dict, experiment: int):
    key    = "fraction" if experiment == 1 else "noise_rate"
    levels = np.array(results[key])
    accs   = np.array(results["accuracies"])
    n      = len(accs)
    return levels[:n], accs


def pearson(x, y) -> float:
    if len(y) < 3:
        return float("nan")
    return float(np.corrcoef(x[:len(y)], y)[0, 1])


def load_available(experiment: int) -> dict[str, dict]:
    out = {}
    for method in METHODS:
        r = load(experiment, method)
        if r is not None:
            out[method] = r
        else:
            print(f"[SKIP] exp{experiment}/{method} — no result file")
    return out


# ── Figure: line grid (methods × metrics) ────────────────────────────────────

def plot_line_grid(experiment: int, available: dict[str, dict]):
    n_methods = len(available)
    n_metrics = len(METRIC_NAMES)
    x_label   = "Training-set fraction" if experiment == 1 else "Label-noise rate"
    exp_label = ("Dataset-size sweep  —  epistemic manipulation"
                 if experiment == 1 else
                 "Label-noise sweep  —  aleatoric manipulation")

    fig, axes = plt.subplots(
        n_methods, n_metrics,
        figsize=(4.2 * n_metrics, 3.0 * n_methods),
        squeeze=False,
    )
    fig.suptitle(
        f"Experiment {experiment}: {exp_label}\n"
        r"Grey dashed = test accuracy (right axis)",
        fontsize=12, y=1.01,
    )

    for row, (method, results) in enumerate(available.items()):
        levels, accs = levels_and_accs(results, experiment)
        x_neg = -accs if experiment == 1 else levels

        for col, metric in enumerate(METRIC_NAMES):
            ax  = axes[row][col]
            ax2 = ax.twinx()

            y   = np.array(results["metrics"][metric])[:len(levels)]
            rho = pearson(x_neg, y)

            ax.plot(levels, y,
                    color=METRIC_COLOR[metric], linewidth=2.2,
                    marker="o", markersize=5,
                    label=f"ρ = {rho:+.2f}")
            ax.fill_between(levels, y, alpha=0.12, color=METRIC_COLOR[metric])

            ax2.plot(levels, accs,
                     color=ACC_COLOR, linewidth=1.4, linestyle="--",
                     marker="x", markersize=4)
            ax2.set_ylabel("Accuracy", fontsize=7.5, color=ACC_COLOR)
            ax2.tick_params(axis="y", labelcolor=ACC_COLOR, labelsize=7)
            ax2.set_ylim(0, 1.05)

            ax.set_title(METRIC_LABEL[metric], fontsize=9, pad=4)
            ax.set_xlabel(x_label, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=GRID_ALPHA)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)

            if experiment == 1:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(
                    mticker.PercentFormatter(xmax=1.0, decimals=0))

            if col == 0:
                ax.set_ylabel(METHOD_LABEL[method], fontsize=9,
                              labelpad=6, fontweight="bold")

            ax.legend(fontsize=8, loc="upper left", framealpha=0.8)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"clean_dejong_exp{experiment}_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Figure: correlation summary (methods × metrics, single heatmap row) ──────

def plot_corr_summary(experiment: int, available: dict[str, dict]):
    n_methods = len(available)
    x_label   = "ρ(metric, −accuracy)" if experiment == 1 else "ρ(metric, noise rate)"
    exp_label = "Dataset-size sweep" if experiment == 1 else "Label-noise sweep"

    fig, axes = plt.subplots(1, n_methods, figsize=(4.5 * n_methods, 3.0), squeeze=False)
    fig.suptitle(
        f"Experiment {experiment}: {exp_label}  —  {x_label}\n"
        "Consistency requires |ρ| close to 1; orthogonality is not tested here "
        "(no region split).",
        fontsize=10, y=1.04,
    )

    for col, (method, results) in enumerate(available.items()):
        ax     = axes[0][col]
        levels, accs = levels_and_accs(results, experiment)
        x_neg  = -accs if experiment == 1 else levels

        rhos = np.array([
            pearson(x_neg, np.array(results["metrics"][m])[:len(levels)])
            for m in METRIC_NAMES
        ]).reshape(-1, 1)   # (n_metrics, 1)

        im = ax.imshow(rhos, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")
        for i, metric in enumerate(METRIC_NAMES):
            v = rhos[i, 0]
            ax.text(0, i, f"{v:+.2f}" if not np.isnan(v) else "—",
                    ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.6 else "black",
                    fontweight="bold" if abs(v) > 0.8 else "normal")

        ax.set_title(METHOD_LABEL[method], fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks(range(len(METRIC_NAMES)))
        ax.set_yticklabels([METRIC_LABEL[m] for m in METRIC_NAMES], fontsize=9)
        for tick, metric in zip(ax.get_yticklabels(), METRIC_NAMES):
            tick.set_color(METRIC_COLOR[metric])
        plt.colorbar(im, ax=ax, fraction=0.15, pad=0.04, label="Pearson ρ")

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"clean_dejong_exp{experiment}_corr.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Figure: overview — both experiments side by side (mirrors de Jong Fig. 2) ─

def plot_overview(available_exp1: dict, available_exp2: dict):
    """
    For each method: two side-by-side panels showing abs_entropy vs. the
    manipulation variable.  Accuracy on secondary axis.
    Closest equivalent to de Jong Fig. 3 / Fig. 4 but using attribution metrics.
    """
    all_methods = sorted(set(available_exp1) | set(available_exp2))
    n = len(all_methods)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 2, figsize=(11, 3.2 * n), squeeze=False)
    fig.suptitle(
        "Clean deJong experiments — attribution metric response to EU and AU manipulations\n"
        "Colours = metrics  |  Grey dashed = accuracy",
        fontsize=12, y=1.01,
    )

    for row, method in enumerate(all_methods):
        for col, (experiment, available) in enumerate([(1, available_exp1), (2, available_exp2)]):
            ax  = axes[row][col]
            ax2 = ax.twinx()

            if method not in available:
                ax.set_title(f"{METHOD_LABEL.get(method, method)}  (no data)")
                continue

            results      = available[method]
            levels, accs = levels_and_accs(results, experiment)
            x_label      = ("Training-set fraction" if experiment == 1
                             else "Label-noise rate")
            x_neg        = -accs if experiment == 1 else levels

            for metric in METRIC_NAMES:
                y   = np.array(results["metrics"][metric])[:len(levels)]
                rho = pearson(x_neg, y)
                ax.plot(levels, y,
                        color=METRIC_COLOR[metric], linewidth=1.8,
                        marker="o", markersize=4,
                        label=f"{METRIC_LABEL[metric]}  (ρ={rho:+.2f})")

            ax2.plot(levels, accs, color=ACC_COLOR, linewidth=1.3,
                     linestyle="--", marker="x", markersize=4, label="Accuracy")
            ax2.set_ylabel("Accuracy", fontsize=8, color=ACC_COLOR)
            ax2.tick_params(axis="y", labelcolor=ACC_COLOR, labelsize=7)
            ax2.set_ylim(0, 1.05)

            exp_title = ("Exp 1: Dataset-size sweep" if experiment == 1
                         else "Exp 2: Label-noise sweep")
            ax.set_title(f"{exp_title}", fontsize=9)
            ax.set_xlabel(x_label, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=GRID_ALPHA)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)

            if experiment == 1:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(
                    mticker.PercentFormatter(xmax=1.0, decimals=0))

            if col == 0:
                ax.set_ylabel(METHOD_LABEL.get(method, method), fontsize=9,
                              labelpad=6, fontweight="bold")

            if row == 0 and col == 0:
                lines1, labs1 = ax.get_legend_handles_labels()
                lines2, labs2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labs1 + labs2,
                          fontsize=7, loc="upper left", framealpha=0.85,
                          ncol=1)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "clean_dejong_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(experiment: int):
    available = load_available(experiment)
    if not available:
        print(f"No results for experiment {experiment}.")
        return
    plot_line_grid(experiment, available)
    plot_corr_summary(experiment, available)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="all", choices=["1", "2", "all"])
    args = parser.parse_args()

    experiments = [1, 2] if args.experiment == "all" else [int(args.experiment)]
    available_exp = {}
    for exp in experiments:
        run(exp)
        available_exp[exp] = load_available(exp)

    if 1 in available_exp and 2 in available_exp:
        plot_overview(available_exp[1], available_exp[2])
