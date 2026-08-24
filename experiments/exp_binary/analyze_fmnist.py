"""
Analyze FMNIST exp_binary results.

For each sweep (noise, subset), for each method, computes per test sample:
  - attribution entropy   : H( |s| / sum|s| )  over training samples
  - attribution variance  : Var(s)              over training samples
  - self-attribution      : loaded from self_attr_{method}.pt

Averages each metric over the 6 sub-groups (A–F), then plots vs the sweep
parameter.  One figure per sweep type, layout: rows = metrics, cols = methods.

Usage:
    uv run python experiments/exp_binary/analyze_fmnist.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import NOISE_RATES, SUBSET_FRACS, METHODS, RESULTS_DIR

DATASET      = "fmnist"
SUBCLASSES   = list("ABCDEF")
SUBCLASS_IDX = list(range(6))
COLORS       = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
METRICS      = ["entropy", "variance", "self_attr"]
METRIC_LABELS = {
    "entropy":   "Attribution entropy\n$H(|s|/\\Sigma|s|)$",
    "variance":  "Attribution variance\n$\\mathrm{Var}(s)$",
    "self_attr": "Self-attribution\n$s(z,z)$",
}

# ── Metric helpers ────────────────────────────────────────────────────────────

def attribution_entropy(s: torch.Tensor) -> float:
    """Shannon entropy of normalised absolute attribution distribution."""
    a = s.abs().float()
    a = a / (a.sum() + 1e-12)
    return -(a * (a + 1e-12).log()).sum().item()


def attribution_variance(s: torch.Tensor) -> float:
    return s.float().var().item()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_sweep(sweep_type: str):
    """
    Returns:
      levels      : list[float]           sweep parameter values
      subclasses  : torch.Tensor (N_test,) int 0-5
      data        : {method: {metric: {subclass: list[float]}}}
                    inner list has one value per level
    """
    levels = NOISE_RATES if sweep_type == "noise" else SUBSET_FRACS
    base   = os.path.join(RESULTS_DIR, DATASET, f"{sweep_type}_sweep")

    # Fixed sub-class labels
    sc_path = os.path.join(RESULTS_DIR, DATASET, "fixed_test_samples.pt")
    d       = torch.load(sc_path, map_location="cpu", weights_only=False)
    subclasses = d["test_subclasses"]   # (N_test,)

    data = {m: {metric: {sc: [] for sc in SUBCLASS_IDX} for metric in METRICS}
            for m in METHODS}

    for level in levels:
        level_str = f"{level:.2f}"
        level_dir = os.path.join(base, f"level_{level_str}")

        for method in METHODS:
            attr_path      = os.path.join(level_dir, f"attr_{method}.pt")
            self_attr_path = os.path.join(level_dir, f"self_attr_{method}.pt")

            if not os.path.exists(attr_path):
                # fill NaN for missing levels
                for metric in METRICS:
                    for sc in SUBCLASS_IDX:
                        data[method][metric][sc].append(float("nan"))
                continue

            attr = torch.load(attr_path, map_location="cpu", weights_only=False)  # (N_test, N_train)
            self_sc = None
            if method != "dualxda" and os.path.exists(self_attr_path):
                self_sc = torch.load(self_attr_path, map_location="cpu", weights_only=False)  # (N_test,)

            for sc in SUBCLASS_IDX:
                mask = (subclasses == sc).nonzero(as_tuple=True)[0]
                sc_attr = attr[mask]    # (n_sc, N_train)

                ent  = np.mean([attribution_entropy(sc_attr[i]) for i in range(len(sc_attr))])
                var  = np.mean([attribution_variance(sc_attr[i]) for i in range(len(sc_attr))])

                data[method]["entropy"][sc].append(float(ent))
                data[method]["variance"][sc].append(float(var))

                if self_sc is not None:
                    sa = float(self_sc[mask].float().mean().item())
                else:
                    sa = float("nan")
                data[method]["self_attr"][sc].append(sa)

    return levels, subclasses, data


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_sweep(sweep_type: str, save_dir: str):
    levels, subclasses, data = load_sweep(sweep_type)
    x_label = "Noise rate $x$" if sweep_type == "noise" else "Subset fraction $y$"

    n_rows = len(METRICS)
    n_cols = len(METHODS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.5 * n_rows),
                             sharex=True)

    for row, metric in enumerate(METRICS):
        for col, method in enumerate(METHODS):
            ax = axes[row][col]
            for sc, letter, color in zip(SUBCLASS_IDX, SUBCLASSES, COLORS):
                values = data[method][metric][sc]
                ax.plot(levels, values, marker="o", color=color, label=letter,
                        linewidth=1.8, markersize=4)
            if row == 0:
                ax.set_title(method, fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel(x_label, fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

    # Single legend
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Sub-class", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), fontsize=9)

    title = ("FMNIST — noise sweep (y=100%, x varies)"
             if sweep_type == "noise"
             else "FMNIST — subset sweep (x=0%, y varies)")
    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    out = os.path.join(save_dir, f"fmnist_{sweep_type}_sweep.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved → {out}")
    out_png = out.replace(".pdf", ".png")
    fig.savefig(out_png, bbox_inches="tight", dpi=150)
    print(f"Saved → {out_png}")
    plt.close(fig)


if __name__ == "__main__":
    save_dir = os.path.join(RESULTS_DIR, DATASET, "plots")
    plot_sweep("noise",  save_dir)
    plot_sweep("subset", save_dir)
    print("Done.")
