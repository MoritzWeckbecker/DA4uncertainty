"""
New attribution-based uncertainty metrics for exp_binary FMNIST.

Four metrics computed per test sample using only attribution scores + binary
training labels (no sub-class knowledge required):

  effective_support_size : 1 / Σ p_i²   where p_i = |s_i| / Σ|s_j|
  label_alignment        : Pearson ρ(s_i, 2·[y_i == y_test] − 1)
  proponent_imbalance    : (Σmax(s,0) − Σmax(−s,0)) / Σ|s|
  topk_purity            : fraction of top-50 |s| attributors sharing test label

All metrics are averaged over test samples within each sub-class (A–F) and
plotted vs the sweep parameter.  One figure per sweep type.

Usage:
    uv run python experiments/exp_binary/analyze_new_metrics.py [--dataset fmnist|cifar]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    NOISE_RATES, SUBSET_FRACS, METHODS, RESULTS_DIR, SEED,
    N_FMNIST, N_CIFAR,
)
from dataset import BinarySubclassDataset

SUBCLASSES   = list("ABCDEF")
SUBCLASS_IDX = list(range(6))
COLORS       = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]

TOPK = 50

METRICS = ["eff_support", "label_align", "prop_imbalance", "topk_purity"]
METRIC_LABELS = {
    "eff_support":    f"Eff. support size\n$1/\\Sigma p_i^2$",
    "label_align":    "Label alignment\n$\\rho(s_i,\\,2[y_i{=}y_{{\\rm test}}]{-}1)$",
    "prop_imbalance": "Proponent imbalance\n$(m^+{-}m^-)/(m^+{+}m^-)$",
    "topk_purity":    f"Top-{TOPK} label purity\n"
                      f"$|\\{{i\\in\\mathrm{{top{TOPK}}}:y_i=y_{{\\rm test}}\\}}|/{TOPK}$",
}


# ── Metric implementations ────────────────────────────────────────────────────

def effective_support_size(s: torch.Tensor) -> float:
    """Inverse Simpson concentration of |s|. Measures how many training
    samples effectively contribute to the attribution."""
    a = s.abs().float()
    total = a.sum().item()
    if total < 1e-12:
        return float(len(s))
    p = a / total
    return (1.0 / (p ** 2).sum()).item()


def label_alignment(s: torch.Tensor, y_train: torch.Tensor, y_test: int) -> float:
    """Pearson correlation between attribution scores and the expected-sign
    vector (+1 if y_train_i == y_test, −1 otherwise).

    High → proponents have matching labels; low/negative → confused model."""
    s_np  = s.float().numpy()
    exp   = (2.0 * (y_train == y_test).float().numpy() - 1.0)
    if s_np.std() < 1e-12 or exp.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(s_np, exp)[0, 1])


def proponent_imbalance(s: torch.Tensor) -> float:
    """(pos_mass − neg_mass) / total_mass ∈ [−1, +1].

    +1 → all proponents; −1 → all opponents; 0 → perfectly balanced."""
    s_f = s.float()
    pos = s_f.clamp(min=0).sum().item()
    neg = (-s_f).clamp(min=0).sum().item()
    total = pos + neg
    if total < 1e-12:
        return 0.0
    return (pos - neg) / total


def topk_purity(s: torch.Tensor, y_train: torch.Tensor, y_test: int,
                k: int = TOPK) -> float:
    """Fraction of top-k |s| training samples that share the test label."""
    k = min(k, len(s))
    idx = s.abs().topk(k).indices
    return (y_train[idx] == y_test).float().mean().item()


# ── Dataset reconstruction ────────────────────────────────────────────────────

def get_train_labels(dataset_name: str, sweep_type: str, level: float) -> torch.Tensor:
    """Rebuild BinarySubclassDataset for the given level and return its
    (possibly noisy) training labels.  Uses the same seed as the sweep so
    the label assignments are identical to what the model was trained on."""
    n = N_FMNIST if dataset_name == "fmnist" else N_CIFAR
    noise_rate  = level if sweep_type == "noise" else 0.0
    subset_frac = 1.0   if sweep_type == "noise" else level
    ds = BinarySubclassDataset(
        dataset_name, n=n,
        noise_rate=noise_rate, subset_frac=subset_frac,
        train=True, seed=SEED,
    )
    return ds.targets   # (N_train,) with noise applied


# ── Data loading ──────────────────────────────────────────────────────────────

def load_sweep(dataset_name: str, sweep_type: str):
    levels = NOISE_RATES if sweep_type == "noise" else SUBSET_FRACS
    base   = os.path.join(RESULTS_DIR, dataset_name, f"{sweep_type}_sweep")

    sc_path = os.path.join(RESULTS_DIR, dataset_name, "fixed_test_samples.pt")
    d       = torch.load(sc_path, map_location="cpu", weights_only=False)
    subclasses = d["test_subclasses"]   # (N_test,)
    test_y     = d["test_y_binary"]     # (N_test,)

    data = {m: {metric: {sc: [] for sc in SUBCLASS_IDX} for metric in METRICS}
            for m in METHODS}

    for level in levels:
        level_str = f"{level:.2f}"
        level_dir = os.path.join(base, f"level_{level_str}")
        print(f"  processing level {level_str}…", end=" ", flush=True)

        y_train = get_train_labels(dataset_name, sweep_type, level)

        for method in METHODS:
            attr_path = os.path.join(level_dir, f"attr_{method}.pt")

            if not os.path.exists(attr_path):
                for metric in METRICS:
                    for sc in SUBCLASS_IDX:
                        data[method][metric][sc].append(float("nan"))
                continue

            attr = torch.load(attr_path, map_location="cpu", weights_only=False)

            for sc in SUBCLASS_IDX:
                mask  = (subclasses == sc).nonzero(as_tuple=True)[0]
                s_mat = attr[mask].float()       # (n_sc, N_train)
                y_sc  = test_y[mask]             # (n_sc,)

                eff_vals, la_vals, pi_vals, tp_vals = [], [], [], []
                for i in range(len(s_mat)):
                    s_i    = s_mat[i]
                    y_test = int(y_sc[i].item())
                    eff_vals.append(effective_support_size(s_i))
                    la_vals.append(label_alignment(s_i, y_train, y_test))
                    pi_vals.append(proponent_imbalance(s_i))
                    tp_vals.append(topk_purity(s_i, y_train, y_test))

                data[method]["eff_support"][sc].append(float(np.mean(eff_vals)))
                data[method]["label_align"][sc].append(float(np.nanmean(la_vals)))
                data[method]["prop_imbalance"][sc].append(float(np.mean(pi_vals)))
                data[method]["topk_purity"][sc].append(float(np.mean(tp_vals)))

        print("done")

    return levels, data

def load_sweep_seed(dataset_name: str, sweep_type: str, seed: int):
    levels = NOISE_RATES if sweep_type == "noise" else SUBSET_FRACS
    base   = os.path.join(RESULTS_DIR, dataset_name, f"{sweep_type}_sweep", str(seed))

    sc_path = os.path.join(RESULTS_DIR, dataset_name, "fixed_test_samples.pt")
    d       = torch.load(sc_path, map_location="cpu", weights_only=False)
    subclasses = d["test_subclasses"]   # (N_test,)
    test_y     = d["test_y_binary"]     # (N_test,)

    data = {m: {metric: {sc: [] for sc in SUBCLASS_IDX} for metric in METRICS}
            for m in METHODS}

    for level in levels:
        level_str = f"{level:.2f}"
        level_dir = os.path.join(base, f"level_{level_str}")
        print(f"  processing level {level_str}…", end=" ", flush=True)

        y_train = get_train_labels(dataset_name, sweep_type, level)

        for method in METHODS:
            attr_path = os.path.join(level_dir, f"attr_{method}.pt")

            if not os.path.exists(attr_path):
                for metric in METRICS:
                    for sc in SUBCLASS_IDX:
                        data[method][metric][sc].append(float("nan"))
                continue

            attr = torch.load(attr_path, map_location="cpu", weights_only=False)

            for sc in SUBCLASS_IDX:
                mask  = (subclasses == sc).nonzero(as_tuple=True)[0]
                s_mat = attr[mask].float()       # (n_sc, N_train)
                y_sc  = test_y[mask]             # (n_sc,)

                eff_vals, la_vals, pi_vals, tp_vals = [], [], [], []
                for i in range(len(s_mat)):
                    s_i    = s_mat[i]
                    y_test = int(y_sc[i].item())
                    eff_vals.append(effective_support_size(s_i))
                    la_vals.append(label_alignment(s_i, y_train, y_test))
                    pi_vals.append(proponent_imbalance(s_i))
                    tp_vals.append(topk_purity(s_i, y_train, y_test))

                data[method]["eff_support"][sc].append(float(np.mean(eff_vals)))
                data[method]["label_align"][sc].append(float(np.nanmean(la_vals)))
                data[method]["prop_imbalance"][sc].append(float(np.mean(pi_vals)))
                data[method]["topk_purity"][sc].append(float(np.mean(tp_vals)))

        print("done")

    return levels, data


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_sweep(dataset_name: str, sweep_type: str, save_dir: str):
    print(f"\nLoading {dataset_name} {sweep_type} sweep…")
    levels, data = load_sweep(dataset_name, sweep_type)
    x_label = "Noise rate $x$" if sweep_type == "noise" else "Subset fraction $y$"

    n_rows = len(METRICS)
    n_cols = len(METHODS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.5 * n_rows),
                             sharex=True)

    subset = [0,1] if sweep_type=="noise" else [3,4]
    for row, metric in enumerate(METRICS):
        for col, method in enumerate(METHODS):
            ax = axes[row][col]
            for sc, letter, color in zip(SUBCLASS_IDX, SUBCLASSES, COLORS):
                if sc in subset:


                    vals = data[method][metric][sc]
                    ax.plot(levels, vals, marker="o", color=color, label=letter,
                            linewidth=1.8, markersize=4)
            if row == 0:
                ax.set_title(method, fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel(x_label, fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

    handles, labels_leg = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, title="Sub-class", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), fontsize=9)

    title = (f"{dataset_name.upper()} — noise sweep (y=100%, x varies)"
             if sweep_type == "noise"
             else f"{dataset_name.upper()} — subset sweep (x=0%, y varies)")
    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    stem = f"{dataset_name}_{sweep_type}_sweep_new_metrics_subset"
    for ext in (".pdf", ".png"):
        out = os.path.join(save_dir, stem + ext)
        fig.savefig(out, bbox_inches="tight", **({"dpi": 150} if ext == ".png" else {}))
        print(f"Saved → {out}")
    plt.close(fig)

def plot_sweep_seed(dataset_name: str, sweep_type: str, save_dir: str, seed_range: int = 5):
    print(f"\nLoading {dataset_name} {sweep_type} sweep…")
    levels = load_sweep_seed(dataset_name, sweep_type, 0)[0]
    d = {}
    for seed in range(seed_range):
        d[seed] = load_sweep_seed(dataset_name, sweep_type, seed)[1]
    x_label = "Noise rate $x$" if sweep_type == "noise" else "Subset fraction $y$"

    n_rows = len(METRICS)
    n_cols = len(METHODS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.5 * n_rows),
                             sharex=True)

    #subset = [0,1] if sweep_type=="noise" else [3,4]
    for row, metric in enumerate(METRICS):
        for col, method in enumerate(METHODS):
            ax = axes[row][col]
            for sc, letter, color in zip(SUBCLASS_IDX, SUBCLASSES, COLORS):
                #if sc in subset:
                vals = np.zeros(len(levels))
                for seed in range(seed_range):
                    vals += d[seed][method][metric][sc]
                vals /= seed_range
                ax.plot(levels, vals, marker="o", color=color, label=letter,
                        linewidth=1.8, markersize=4)
            if row == 0:
                ax.set_title(method, fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel(x_label, fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

    handles, labels_leg = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, title="Sub-class", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), fontsize=9)

    title = (f"{dataset_name.upper()} — noise sweep (y=100%, x varies)"
             if sweep_type == "noise"
             else f"{dataset_name.upper()} — subset sweep (x=0%, y varies)")
    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    stem = f"{dataset_name}_{sweep_type}_sweep_new_metrics_seed_range_{seed_range}"
    for ext in (".pdf", ".png"):
        out = os.path.join(save_dir, stem + ext)
        fig.savefig(out, bbox_inches="tight", **({"dpi": 150} if ext == ".png" else {}))
        print(f"Saved → {out}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="fmnist", choices=["fmnist", "cifar"])
    args = parser.parse_args()

    save_dir = os.path.join(RESULTS_DIR, args.dataset, "plots")
    # plot_sweep(args.dataset, "noise",  save_dir)
    # plot_sweep(args.dataset, "subset", save_dir)
    plot_sweep_seed(args.dataset, "noise",  save_dir, 5)
    print("Done.")
