"""
Visualisations styled after de Jong et al. (2026), Figures 3 & 4.

For each experiment produces two figures:

  1. dejong_exp{N}_grid.png
     Grid of line plots (rows = methods, columns = metrics).
     Each cell: metric mean vs. sweep level, one coloured line per region.
     Secondary y-axis: test accuracy (grey dashed).
     Mirrors de Jong Fig. 3 / Fig. 4.

  2. dejong_exp{N}_corr.png
     Correlation summary: Pearson ρ(metric, manipulation variable) displayed
     as a colour-coded grid (regions × metrics, one panel per method).
     Red = negative ρ, blue = positive ρ.
     Mirrors the per-method analysis in de Jong Table 2 / Fig. 6.

Usage:
    uv run python experiments/exp_dejong/plot_dejong.py [--experiment 1|2|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import torch

from config import (
    DATASET_FRACTIONS, NOISE_RATES,
    METHODS, REGIONS, METRIC_NAMES, RESULTS_DIR,
)

# ── Visual constants ──────────────────────────────────────────────────────────
REGION_COLOR  = {"noisy": "#e07b54", "sparse": "#5b8db8", "clean": "#6aab6a", "ood": "#9b59b6"}
REGION_LABEL  = {"noisy": "Noisy (AU↑)", "sparse": "Sparse (EU↑)",
                 "clean": "Clean",        "ood":    "OOD (EU↑)"}
METHOD_LABEL  = {"graddot": "GradDot", "gradcos": "GradCos",
                 "influence": "Influence", "dualxda": "DualXDA"}
METRIC_LABEL  = {
    "abs_entropy":     "Entropy |attr|",
    "pos_fraction":    "Positive fraction",
    "mean_abs":        "Mean |attr|",
    "mean_signed":     "Mean attr (signed)",
    "var_attribution": "Var(attr)",
}
ACC_COLOR  = "#444444"
ACC_LABEL  = "Test accuracy"
GRID_ALPHA = 0.25

# Regions expected to be sensitive to each experiment's manipulation
EU_REGIONS = {"sparse", "ood"}   # respond to dataset size (Exp 1)
AU_REGIONS = {"noisy"}           # respond to label noise   (Exp 2)


# ── Data loading & helpers ────────────────────────────────────────────────────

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


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(y) < 3:
        return float("nan")
    return float(np.corrcoef(x[:len(y)], y)[0, 1])


# ── Figure 1: Line-plot grid  (mirrors de Jong Fig. 3 / 4) ───────────────────

def plot_line_grid(experiment: int, available: dict[str, dict]):
    """
    Rows = methods, Columns = metrics.
    Primary y: attribution metric per region (coloured lines).
    Secondary y: test accuracy (grey dashed).
    """
    n_methods = len(available)
    n_metrics = len(METRIC_NAMES)
    exp_label = "Dataset-size sweep  —  epistemic manipulation" if experiment == 1 \
                else "Label-noise sweep  —  aleatoric manipulation"
    x_label   = "Training-set fraction" if experiment == 1 else "Label-noise rate"

    fig, axes = plt.subplots(
        n_methods, n_metrics,
        figsize=(4.2 * n_metrics, 3.2 * n_methods),
        squeeze=False,
    )
    fig.suptitle(
        f"Experiment {experiment}: {exp_label}\n"
        r"Each line = region; grey dashed = test accuracy (right axis)",
        fontsize=12, y=1.01,
    )

    for row, (method, results) in enumerate(available.items()):
        levels, accs = levels_and_accs(results, experiment)
        x_neg = -accs if experiment == 1 else levels  # direction of manipulation proxy

        for col, metric in enumerate(METRIC_NAMES):
            ax   = axes[row][col]
            ax2  = ax.twinx()

            # ── Metric lines (one per region) ─────────────────────────────
            for region in REGIONS:
                y = np.array(results["metrics"][region][metric])[:len(levels)]
                rho = pearson(x_neg, y)
                lbl = f"{REGION_LABEL[region]}  (ρ={rho:+.2f})"
                ax.plot(levels, y,
                        color=REGION_COLOR[region], linewidth=1.8,
                        marker="o", markersize=4, label=lbl, zorder=3)

            # ── Accuracy on secondary axis ────────────────────────────────
            ax2.plot(levels, accs,
                     color=ACC_COLOR, linewidth=1.5, linestyle="--",
                     marker="x", markersize=5, label=ACC_LABEL, zorder=2)
            ax2.set_ylabel("Accuracy", fontsize=8, color=ACC_COLOR)
            ax2.tick_params(axis="y", labelcolor=ACC_COLOR, labelsize=7)
            ax2.set_ylim(0, 1.05)

            # ── Formatting ────────────────────────────────────────────────
            ax.set_title(METRIC_LABEL[metric], fontsize=9, pad=4)
            ax.set_xlabel(x_label, fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(alpha=GRID_ALPHA)
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)

            if experiment == 1:
                ax.set_xscale("log")
                ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))

            # Row label on first column
            if col == 0:
                ax.set_ylabel(METHOD_LABEL[method], fontsize=9, labelpad=6,
                              fontweight="bold")

            # Legend on first row only, first column
            if row == 0 and col == 0:
                lines1, labs1 = ax.get_legend_handles_labels()
                lines2, labs2 = ax2.get_legend_handles_labels()
                ax.legend(lines1 + lines2, labs1 + labs2,
                          fontsize=6.5, loc="upper left",
                          framealpha=0.8, handlelength=1.5)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"dejong_exp{experiment}_grid.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Figure 2: Correlation summary  (mirrors de Jong Fig. 6 / Table 2) ────────

def plot_corr_summary(experiment: int, available: dict[str, dict]):
    """
    One panel per method.  Rows = regions, Columns = metrics.
    Cell colour = Pearson ρ(metric, manipulation proxy).
    Annotated with ρ value; green outline = |ρ| > 0.8.
    """
    n_methods = len(available)
    x_label   = "ρ(metric, −accuracy)" if experiment == 1 else "ρ(metric, noise rate)"
    exp_label = ("Dataset-size sweep" if experiment == 1 else "Label-noise sweep")

    fig, axes = plt.subplots(
        1, n_methods,
        figsize=(4.5 * n_methods, 3.8),
        squeeze=False,
    )
    fig.suptitle(
        f"Experiment {experiment}: {exp_label}  —  {x_label}\n"
        "Consistency: diagonal-region ρ should be large |positive|.  "
        "Orthogonality: off-diagonal ρ should be near zero.",
        fontsize=10, y=1.03,
    )

    for col, (method, results) in enumerate(available.items()):
        ax     = axes[0][col]
        levels, accs = levels_and_accs(results, experiment)
        x_neg  = -accs if experiment == 1 else levels

        # Build matrix: rows = regions, cols = metrics
        mat = np.full((len(REGIONS), len(METRIC_NAMES)), np.nan)
        for r_idx, region in enumerate(REGIONS):
            for m_idx, metric in enumerate(METRIC_NAMES):
                y = np.array(results["metrics"][region][metric])
                mat[r_idx, m_idx] = pearson(x_neg, y)

        im = ax.imshow(mat, vmin=-1, vmax=1, cmap="RdBu", aspect="auto")

        # ── Cell annotations ──────────────────────────────────────────────
        for r_idx, region in enumerate(REGIONS):
            for m_idx, metric in enumerate(METRIC_NAMES):
                v = mat[r_idx, m_idx]
                if np.isnan(v):
                    txt = "—"
                else:
                    txt = f"{v:+.2f}"
                    # Highlight cells with |ρ| > 0.8
                    if abs(v) > 0.8:
                        rect = plt.Rectangle(
                            (m_idx - 0.48, r_idx - 0.48), 0.96, 0.96,
                            linewidth=1.5, edgecolor="#2ecc71" if v > 0 else "#e74c3c",
                            facecolor="none", zorder=5,
                        )
                        ax.add_patch(rect)
                ax.text(m_idx, r_idx, txt,
                        ha="center", va="center", fontsize=7.5,
                        color="white" if abs(v) > 0.6 else "black",
                        fontweight="bold" if abs(v) > 0.8 else "normal")

        # ── Axes labels ───────────────────────────────────────────────────
        ax.set_title(METHOD_LABEL[method], fontsize=10, fontweight="bold", pad=6)
        ax.set_xticks(range(len(METRIC_NAMES)))
        ax.set_xticklabels([METRIC_LABEL[m] for m in METRIC_NAMES],
                           rotation=30, ha="right", fontsize=7.5)
        ax.set_yticks(range(len(REGIONS)))
        ax.set_yticklabels(
            [REGION_LABEL[r] for r in REGIONS], fontsize=8,
        )

        # Colour the y-tick labels by region
        for tick, region in zip(ax.get_yticklabels(), REGIONS):
            tick.set_color(REGION_COLOR[region])

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                     label="Pearson ρ", orientation="vertical")

    # ── Expected-behaviour annotations ───────────────────────────────────────
    note_eu = "Green border = |ρ| > 0.8"
    fig.text(0.5, -0.04,
             f"Consistency: EU/AU-sensitive regions should show |ρ| > 0.8 with the "
             f"manipulation proxy.  Orthogonality: other regions should show ρ ≈ 0.  "
             f"({note_eu})",
             ha="center", fontsize=7.5, style="italic", color="#555555")

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"dejong_exp{experiment}_corr.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Figure 3: Expected-vs-observed summary  (mirrors de Jong Fig. 2) ─────────

def plot_expected_vs_observed(available_exp1: dict, available_exp2: dict):
    """
    2×1 summary figure: how a single representative metric (abs_entropy) tracks
    the manipulation proxy across all methods and regions.
    Left panel = Exp 1 (EU manipulation), Right panel = Exp 2 (AU manipulation).
    Shaded bands distinguish EU regions (sparse/ood) from AU region (noisy).
    """
    metric = "abs_entropy"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    for ax, experiment, available, x_label, title in [
        (axes[0], 1, available_exp1,
         "Training-set fraction",
         "Experiment 1: Dataset-size sweep  (EU manipulation)"),
        (axes[1], 2, available_exp2,
         "Label-noise rate",
         "Experiment 2: Label-noise sweep  (AU manipulation)"),
    ]:
        if not available:
            ax.set_title(title + "\n(no data)")
            continue

        # Use the first available method as representative (usually graddot)
        method     = list(available.keys())[0]
        results    = available[method]
        levels, accs = levels_and_accs(results, experiment)
        ax2 = ax.twinx()

        # Background shading: which region is being "manipulated"
        ax.axhspan(*ax.get_ylim(), alpha=0)   # placeholder — drawn after data

        for region in REGIONS:
            y = np.array(results["metrics"][region][metric])[:len(levels)]
            ls = "-" if region in (EU_REGIONS if experiment == 1 else AU_REGIONS) else "--"
            lw = 2.2 if region in (EU_REGIONS if experiment == 1 else AU_REGIONS) else 1.3
            ax.plot(levels, y, color=REGION_COLOR[region], lw=lw, ls=ls,
                    marker="o", markersize=4, label=REGION_LABEL[region])

        ax2.plot(levels, accs, color=ACC_COLOR, lw=1.5, ls=":", marker="x",
                 markersize=5, label=ACC_LABEL)
        ax2.set_ylabel("Test accuracy", fontsize=9, color=ACC_COLOR)
        ax2.tick_params(axis="y", labelcolor=ACC_COLOR, labelsize=8)
        ax2.set_ylim(0, 1.05)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel(x_label, fontsize=9)
        ax.set_ylabel(f"{METRIC_LABEL[metric]}  ({METHOD_LABEL[method]})", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=GRID_ALPHA)
        ax.set_zorder(ax2.get_zorder() + 1)
        ax.patch.set_visible(False)

        if experiment == 1:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))

        lines1, labs1 = ax.get_legend_handles_labels()
        lines2, labs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labs1 + labs2,
                  fontsize=8, loc="upper left", framealpha=0.85)

        # Expected-behaviour annotation
        if experiment == 1:
            note = "Expected: EU regions (sparse, OOD) ↑ with −accuracy\nAU region (noisy) should be flat"
        else:
            note = "Expected: AU region (noisy) ↑ with noise\nEU regions (sparse, OOD) should be flat"
        ax.text(0.98, 0.03, note, transform=ax.transAxes,
                fontsize=7, ha="right", va="bottom", color="#555",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    fig.suptitle(
        f"Overview — Entropy of |attribution| tracks both EU and AU manipulations\n"
        f"Orthogonality requires each region to respond to its own manipulation only",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, "dejong_overview.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


# ── Orchestration ─────────────────────────────────────────────────────────────

def load_available(experiment: int) -> dict[str, dict]:
    out = {}
    for method in METHODS:
        r = load(experiment, method)
        if r is not None:
            out[method] = r
        else:
            print(f"[SKIP] exp{experiment}/{method} — no result file")
    return out


def run(experiment: int):
    available = load_available(experiment)
    if not available:
        print(f"No results for experiment {experiment}. Run sweep.py first.")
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

    # Overview figure comparing both experiments side by side
    if 1 in available_exp and 2 in available_exp:
        plot_expected_vs_observed(available_exp[1], available_exp[2])
