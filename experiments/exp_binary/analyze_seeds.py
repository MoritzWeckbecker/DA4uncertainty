"""
Seed-averaged analysis for exp_binary FMNIST sweeps.

Computes all metrics for seeds 0–4, averages across seeds, and plots
the two most informative sub-classes per sweep type:
  noise  sweep → A (clean) and B (noisy)
  subset sweep → A (clean) and D (sparse)

Old metrics (no training labels needed):
  entropy    : H(|s|/Σ|s|)
  variance   : Var(s)
  self_attr  : loaded from self_attr_{method}.pt  (nan for dualxda)

New metrics (uses binary training labels, not sub-class labels):
  eff_support    : 1 / Σ p_i²   where p_i = |s_i|/Σ|s_j|
  label_align    : Pearson ρ(s_i, 2·[y_i==y_test]−1)
  prop_imbalance : (Σmax(s,0) − Σmax(−s,0)) / Σ|s|
  topk_purity    : fraction of top-50 |s| attributors sharing test label

Usage:
    uv run python experiments/exp_binary/analyze_seeds.py               # noise sweep
    uv run python experiments/exp_binary/analyze_seeds.py --sweep subset
    uv run python experiments/exp_binary/analyze_seeds.py --seeds 0 1 2 3 4
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import NOISE_RATES, SUBSET_FRACS, METHODS, RESULTS_DIR, N_FMNIST
from dataset import BinarySubclassDataset

DATASET = "fmnist"
TOPK    = 50

OLD_METRICS = ["entropy", "variance", "self_attr", "mean_abs"]
NEW_METRICS = ["eff_support", "label_align", "prop_imbalance", "topk_purity"]
ALL_METRICS = OLD_METRICS + NEW_METRICS

METRIC_LABELS = {
    "entropy":        "Attribution entropy\n$H(|s|/\\Sigma|s|)$",
    "variance":       "Attribution variance\n$\\mathrm{Var}(s)$",
    "self_attr":      "Self-attribution\n$s(z,z)$",
    "mean_abs":       "Mean |attribution|\n$\\frac{1}{N}\\Sigma|s_i|$",
    "eff_support":    "Eff. support size\n$1/\\Sigma p_i^2$",
    "label_align":    "Label alignment\n$\\rho(s_i,\\,2[y_i{=}y_{\\rm test}]{-}1)$",
    "prop_imbalance": "Proponent imbalance\n$(m^+{-}m^-)/(m^+{+}m^-)$",
    "topk_purity":    f"Top-{TOPK} label purity",
}

# Sweep-specific settings
SWEEP_CFG = {
    "noise": {
        "levels":      NOISE_RATES,
        "x_label":     "Noise rate $x$",
        "plot_scs":    [0, 1],        # A, B
        "plot_letters":["A", "B"],
        "plot_colors": ["tab:blue", "tab:orange"],
        "title_tmpl":  "FMNIST noise sweep — sub-classes A & B — mean over seeds {seeds}",
        "stem_tmpl":   "fmnist_noise_AB_seeds{seeds}",
        # get_train_labels kwargs: vary noise_rate, fix subset_frac=1.0
        "train_kw":    lambda level: {"noise_rate": level, "subset_frac": 1.0},
    },
    "subset": {
        "levels":      SUBSET_FRACS,
        "x_label":     "Subset fraction $y$",
        "plot_scs":    [0, 3],        # A, D
        "plot_letters":["A", "D"],
        "plot_colors": ["tab:blue", "tab:green"],
        "title_tmpl":  "FMNIST subset sweep — sub-classes A & D — mean over seeds {seeds}",
        "stem_tmpl":   "fmnist_subset_AD_seeds{seeds}",
        # get_train_labels kwargs: vary subset_frac, fix noise_rate=0.0
        "train_kw":    lambda level: {"noise_rate": 0.0, "subset_frac": level},
    },
}


# ── Metric implementations ────────────────────────────────────────────────────

def _entropy(s: torch.Tensor) -> float:
    a = s.abs().float()
    a = a / (a.sum() + 1e-12)
    return -(a * (a + 1e-12).log()).sum().item()

def _variance(s: torch.Tensor) -> float:
    return s.float().var().item()

def _mean_abs(s: torch.Tensor) -> float:
    return s.float().abs().mean().item()

def _eff_support(s: torch.Tensor) -> float:
    a = s.abs().float()
    total = a.sum().item()
    if total < 1e-12:
        return float(len(s))
    p = a / total
    return (1.0 / (p ** 2).sum()).item()

def _label_align(s: torch.Tensor, y_train: torch.Tensor, y_test: int) -> float:
    s_np = s.float().numpy()
    exp  = (2.0 * (y_train == y_test).float().numpy() - 1.0)
    if s_np.std() < 1e-12 or exp.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(s_np, exp)[0, 1])

def _prop_imbalance(s: torch.Tensor) -> float:
    s_f = s.float()
    pos = s_f.clamp(min=0).sum().item()
    neg = (-s_f).clamp(min=0).sum().item()
    total = pos + neg
    if total < 1e-12:
        return 0.0
    return (pos - neg) / total

def _topk_purity(s: torch.Tensor, y_train: torch.Tensor, y_test: int, k: int = TOPK) -> float:
    k = min(k, len(s))
    idx = s.abs().topk(k).indices
    return (y_train[idx] == y_test).float().mean().item()


# ── Training label reconstruction ─────────────────────────────────────────────

def get_train_labels(seed: int, noise_rate: float, subset_frac: float) -> torch.Tensor:
    """Reconstruct training labels for a given seed, noise level and subset frac."""
    ds = BinarySubclassDataset(
        DATASET, n=N_FMNIST,
        noise_rate=noise_rate, subset_frac=subset_frac,
        train=True, seed=seed,
    )
    return ds.targets  # (N_train,) with noise applied


# ── Per-seed loading ──────────────────────────────────────────────────────────

def load_one_seed(seed: int, sweep_type: str) -> dict:
    """
    Returns data[method][metric][sc] = list of floats (one per sweep level).
    sc values depend on sweep_type (noise: 0,1 / subset: 0,3).
    """
    cfg  = SWEEP_CFG[sweep_type]
    base = os.path.join(RESULTS_DIR, DATASET, f"{sweep_type}_sweep", str(seed))

    sc_path = os.path.join(RESULTS_DIR, DATASET, f"fixed_test_samples_seed{seed}.pt")
    d          = torch.load(sc_path, map_location="cpu", weights_only=False)
    subclasses = d["test_subclasses"]   # (N_test,)
    test_y     = d["test_y_binary"]     # (N_test,)

    plot_scs = cfg["plot_scs"]
    data = {m: {metric: {sc: [] for sc in plot_scs} for metric in ALL_METRICS}
            for m in METHODS}

    for level in cfg["levels"]:
        level_str = f"{level:.2f}"
        level_dir = os.path.join(base, f"level_{level_str}")

        kw      = cfg["train_kw"](level)
        y_train = get_train_labels(seed, **kw)

        for method in METHODS:
            attr_path      = os.path.join(level_dir, f"attr_{method}.pt")
            self_attr_path = os.path.join(level_dir, f"self_attr_{method}.pt")

            if not os.path.exists(attr_path):
                for metric in ALL_METRICS:
                    for sc in plot_scs:
                        data[method][metric][sc].append(float("nan"))
                continue

            attr = torch.load(attr_path, map_location="cpu", weights_only=False)

            self_sc_vals = None
            if method != "dualxda" and os.path.exists(self_attr_path):
                self_sc_vals = torch.load(self_attr_path, map_location="cpu",
                                          weights_only=False)  # (N_test,)

            for sc in plot_scs:
                mask  = (subclasses == sc).nonzero(as_tuple=True)[0]
                s_mat = attr[mask].float()   # (n_sc, N_train)
                y_sc  = test_y[mask]         # (n_sc,)

                ent_v, var_v, ma_v = [], [], []
                eff_v, la_v, pi_v, tp_v = [], [], [], []

                for i in range(len(s_mat)):
                    s_i    = s_mat[i]
                    y_test = int(y_sc[i].item())

                    ent_v.append(_entropy(s_i))
                    var_v.append(_variance(s_i))
                    ma_v.append(_mean_abs(s_i))
                    eff_v.append(_eff_support(s_i))
                    la_v.append(_label_align(s_i, y_train, y_test))
                    pi_v.append(_prop_imbalance(s_i))
                    tp_v.append(_topk_purity(s_i, y_train, y_test))

                sa_mean = float("nan")
                if self_sc_vals is not None:
                    sa_mean = float(self_sc_vals[mask].float().mean().item())

                data[method]["entropy"][sc].append(float(np.mean(ent_v)))
                data[method]["variance"][sc].append(float(np.mean(var_v)))
                data[method]["self_attr"][sc].append(sa_mean)
                data[method]["mean_abs"][sc].append(float(np.mean(ma_v)))
                data[method]["eff_support"][sc].append(float(np.mean(eff_v)))
                data[method]["label_align"][sc].append(float(np.nanmean(la_v)))
                data[method]["prop_imbalance"][sc].append(float(np.mean(pi_v)))
                data[method]["topk_purity"][sc].append(float(np.mean(tp_v)))

    return data


# ── Average across seeds ──────────────────────────────────────────────────────

def average_seeds(all_seed_data: list[dict], sweep_type: str) -> dict:
    plot_scs = SWEEP_CFG[sweep_type]["plot_scs"]
    avg = {}
    for method in METHODS:
        avg[method] = {}
        for metric in ALL_METRICS:
            avg[method][metric] = {}
            for sc in plot_scs:
                arrs = np.array([sd[method][metric][sc] for sd in all_seed_data],
                                dtype=float)  # (n_seeds, n_levels)
                avg[method][metric][sc] = list(np.nanmean(arrs, axis=0))
    return avg


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot(avg_data: dict, seeds: list[int], sweep_type: str, save_dir: str):
    cfg          = SWEEP_CFG[sweep_type]
    levels       = cfg["levels"]
    plot_scs     = cfg["plot_scs"]
    plot_letters = cfg["plot_letters"]
    plot_colors  = cfg["plot_colors"]

    n_rows = len(ALL_METRICS)
    n_cols = len(METHODS)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4 * n_cols, 3.2 * n_rows),
                             sharex=True)

    for row, metric in enumerate(ALL_METRICS):
        for col, method in enumerate(METHODS):
            ax = axes[row][col]
            for sc, letter, color in zip(plot_scs, plot_letters, plot_colors):
                vals = avg_data[method][metric][sc]
                ax.plot(levels, vals, marker="o", color=color, label=letter,
                        linewidth=2.0, markersize=5)
            if row == 0:
                ax.set_title(method, fontsize=11, fontweight="bold")
            if col == 0:
                ax.set_ylabel(METRIC_LABELS[metric], fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel(cfg["x_label"], fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)

    handles, labels_leg = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, title="Sub-class", loc="upper right",
               bbox_to_anchor=(1.0, 1.0), fontsize=10)

    seed_str = ",".join(map(str, seeds))
    fig.suptitle(cfg["title_tmpl"].format(seeds=f"{{{seed_str}}}"),
                 fontsize=12, y=1.01)
    fig.tight_layout()

    os.makedirs(save_dir, exist_ok=True)
    stem = cfg["stem_tmpl"].format(seeds="_".join(map(str, seeds)))
    for ext in (".pdf", ".png"):
        out = os.path.join(save_dir, stem + ext)
        fig.savefig(out, bbox_inches="tight", **({"dpi": 150} if ext == ".png" else {}))
        print(f"Saved → {out}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", default="noise", choices=["noise", "subset"],
                        help="Which sweep to analyse (default: noise)")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)),
                        help="Seed indices to average over (default: 0 1 2 3 4)")
    args = parser.parse_args()

    all_data = []
    for seed in args.seeds:
        print(f"\n── Seed {seed} ──")
        all_data.append(load_one_seed(seed, args.sweep))

    print("\nAveraging across seeds…")
    avg = average_seeds(all_data, args.sweep)

    save_dir = os.path.join(RESULTS_DIR, DATASET, "plots")
    plot(avg, args.seeds, args.sweep, save_dir)
    print("Done.")
