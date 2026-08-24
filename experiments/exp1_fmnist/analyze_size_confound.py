"""
Size-confound analysis for exp1_fmnist / exp1_cifar10.

Tests whether entropy differences between uncertainty regions are driven by
the number of training examples per region rather than genuine uncertainty.

Approach
--------
The attribution matrix attr[region] is (N_test, N_train).  We already have
the full attribution scores — no retraining needed.  We subsample training
columns so each region contributes an equal number of training samples
(n_balanced = size of smallest region), then recompute entropy on the
balanced subset.

If entropy differences shrink substantially after balancing, class-size
imbalance is a major confound.  If differences persist, they reflect a
genuine signal.

Output
------
  results/exp1_{dataset}/size_confound_{method}.png   — original vs balanced violin plots
  results/exp1_{dataset}/size_confound_summary.png    — mean entropy per region, all methods

Usage:
    uv run python experiments/exp1_fmnist/analyze_size_confound.py
    uv run python experiments/exp1_fmnist/analyze_size_confound.py --dataset cifar
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

SEED = 42
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

METHODS  = ["graddot", "gradcos", "influence", "dualxda"]
REGIONS  = ["noisy", "sparse", "clean"]
REGION_COLORS = {
    "noisy":  "#e07b54",
    "sparse": "#5b8db8",
    "clean":  "#6aab6a",
}


# ── Metric ────────────────────────────────────────────────────────────────────

def entropy(s: np.ndarray) -> float:
    a = np.abs(s)
    total = a.sum()
    if total < 1e-12:
        return 0.0
    p = a / total
    return -np.sum(p * np.log(p + 1e-12))


# ── Core analysis ─────────────────────────────────────────────────────────────

def analyze(method: str, rng: np.random.Generator, results_dir: str) -> dict:
    """
    Returns {
        'region_sizes': {region: int},
        'n_balanced': int,
        'original':  {region: [float]},   # entropy per test sample, full train set
        'balanced':  {region: [float]},   # entropy per test sample, balanced subsample
    }
    """
    path = os.path.join(results_dir, f"attributions_{method}.pt")
    if not os.path.exists(path):
        print(f"  [SKIP] {method} — {path} not found")
        return None

    data         = torch.load(path, map_location="cpu", weights_only=False)
    train_regions = data["train_regions"]   # list[str], length N_train

    # Build per-region column indices
    region_idx = {r: np.where(np.array(train_regions) == r)[0]
                  for r in REGIONS}
    region_sizes = {r: len(region_idx[r]) for r in REGIONS}
    n_balanced   = min(region_sizes.values())

    print(f"\n── {method.upper()} ──")
    print(f"   Training set per region: {region_sizes}")
    print(f"   Balanced to: {n_balanced} per region")

    # Subsample balanced column indices (fixed seed per method)
    bal_idx = {r: rng.choice(region_idx[r], size=n_balanced, replace=False)
               for r in REGIONS}
    all_bal_idx = np.sort(np.concatenate(list(bal_idx.values())))

    result = {
        "region_sizes": region_sizes,
        "n_balanced":   n_balanced,
        "original":     {r: [] for r in REGIONS},
        "balanced":     {r: [] for r in REGIONS},
    }

    for region in REGIONS:
        scores_matrix = data[region].numpy()   # (N_test, N_train)
        for i in range(scores_matrix.shape[0]):
            s_full = scores_matrix[i]
            s_bal  = scores_matrix[i][all_bal_idx]
            result["original"][region].append(entropy(s_full))
            result["balanced"][region].append(entropy(s_bal))

    # Print mean summary
    for region in REGIONS:
        o = np.mean(result["original"][region])
        b = np.mean(result["balanced"][region])
        print(f"   {region:7s}  original entropy={o:.3f}  balanced={b:.3f}  "
              f"Δ={b-o:+.3f}")

    return result


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_method(result: dict, method: str, results_dir: str):
    """Side-by-side violin: original (left) vs balanced (right) per region."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    fig.suptitle(
        f"{method} — attribution entropy: original vs size-balanced training set",
        fontsize=11,
    )

    for ax, key, title in zip(
        axes,
        ["original", "balanced"],
        [f"Original\n(noisy={result['region_sizes']['noisy']:,}  "
         f"clean={result['region_sizes']['clean']:,}  "
         f"sparse={result['region_sizes']['sparse']:,})",
         f"Balanced\n({result['n_balanced']:,} per region)"],
    ):
        vals   = [result[key][r] for r in REGIONS]
        colors = [REGION_COLORS[r] for r in REGIONS]
        parts  = ax.violinplot(vals, positions=range(len(REGIONS)),
                               showmedians=True, showextrema=False)
        for pc, col in zip(parts["bodies"], colors):
            pc.set_facecolor(col)
            pc.set_alpha(0.75)
        parts["cmedians"].set_color("black")
        ax.boxplot(vals, positions=range(len(REGIONS)),
                   widths=0.12, patch_artist=False,
                   medianprops=dict(color="black", linewidth=0),
                   whiskerprops=dict(linewidth=0.8),
                   capprops=dict(linewidth=0.8),
                   flierprops=dict(marker=".", markersize=3, alpha=0.4))
        ax.set_xticks(range(len(REGIONS)))
        ax.set_xticklabels(REGIONS)
        ax.set_ylabel("Entropy H(|s|/Σ|s|)")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(results_dir, f"size_confound_{method}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


def plot_summary(all_results: dict, results_dir: str):
    """Mean entropy per region across all methods, original vs balanced."""
    n_methods = len(all_results)
    fig, axes = plt.subplots(1, n_methods, figsize=(4.5 * n_methods, 4), sharey=True)
    if n_methods == 1:
        axes = [axes]

    for ax, (method, result) in zip(axes, all_results.items()):
        x = np.arange(len(REGIONS))
        w = 0.35
        orig_means = [np.mean(result["original"][r]) for r in REGIONS]
        bal_means  = [np.mean(result["balanced"][r])  for r in REGIONS]

        bars1 = ax.bar(x - w/2, orig_means, width=w,
                       color=[REGION_COLORS[r] for r in REGIONS],
                       alpha=0.9, label="Original")
        bars2 = ax.bar(x + w/2, bal_means, width=w,
                       color=[REGION_COLORS[r] for r in REGIONS],
                       alpha=0.45, label="Balanced", hatch="//")

        ax.set_xticks(x)
        ax.set_xticklabels(REGIONS)
        ax.set_title(method, fontsize=11, fontweight="bold")
        ax.set_ylabel("Mean entropy")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Attribution entropy: original training set vs size-balanced subset\n"
        "(solid = original sizes, hatched = equal 1,200 per region)",
        fontsize=11, y=1.02,
    )
    plt.tight_layout()
    out = os.path.join(results_dir, "size_confound_summary.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved summary → {out}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="fmnist", choices=["fmnist", "cifar"],
                        help="Which exp1 dataset to analyse (default: fmnist)")
    parser.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = parser.parse_args()

    dir_name = "exp1_fmnist" if args.dataset == "fmnist" else "exp1_cifar10"
    RESULTS_DIR = os.path.join(ROOT, "results", dir_name)

    rng = np.random.default_rng(SEED)
    all_results = {}
    for m in args.methods:
        r = analyze(m, rng, RESULTS_DIR)
        if r is not None:
            all_results[m] = r
            plot_method(r, m, RESULTS_DIR)

    if all_results:
        plot_summary(all_results, RESULTS_DIR)
    print("\nDone.")
