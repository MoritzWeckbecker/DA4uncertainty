"""
Ablation study for Experiment 1 (Fashion-MNIST).

Sweeps over two independent axes:
  1. NOISE_RATE  in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]  — aleatoric axis
     → Fixed SPARSE_FRACTION = 0.10
     → Measures entropy and pos_fraction for *noisy* test samples

  2. SPARSE_FRACTION in [0.02, 0.05, 0.10, 0.20, 0.50, 1.00]  — epistemic axis
     → Fixed NOISE_RATE = 0.30
     → Measures mean_abs for *sparse* test samples

For each parameter value, we retrain the model from scratch and compute
GradDot attributions (fastest method). Results are saved as JSON and plotted.

Usage:
    uv run python experiments/exp1_fmnist/ablation.py
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import config as cfg
from src.models import MLP
from src.metrics import compute_all

torch.manual_seed(cfg.SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ABLATION_DIR    = os.path.join(cfg.RESULTS_DIR, "ablation")
N_TEST_SAMPLES  = 100   # test samples per region per value
N_EPOCHS        = cfg.NUM_EPOCHS

NOISE_RATES      = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SPARSE_FRACTIONS = [0.02, 0.05, 0.10, 0.20, 0.50, 1.00]

_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,)),
])


# ── Inline dataset (avoids importing the fixed-config version) ────────────────

class FMNISTAblation(Dataset):
    def __init__(self, noise_rate: float, sparse_fraction: float):
        rng     = np.random.default_rng(cfg.SEED)
        base    = datasets.FashionMNIST(cfg.DATA_DIR, train=True, download=True, transform=_TRANSFORM)
        targets = np.array(base.targets)
        n       = len(targets)

        keep_mask = np.ones(n, dtype=bool)
        for cls in cfg.SPARSE_CLASSES:
            idx    = np.where(targets == cls)[0]
            n_keep = max(1, int(len(idx) * sparse_fraction))
            drop   = rng.choice(idx, size=len(idx) - n_keep, replace=False)
            keep_mask[drop] = False

        kept = np.where(keep_mask)[0]
        noisy = targets[kept].copy()
        for i, orig in enumerate(kept):
            if targets[orig] in cfg.NOISY_CLASSES and rng.random() < noise_rate:
                others = [c for c in range(cfg.NUM_CLASSES) if c != noisy[i]]
                noisy[i] = rng.choice(others)

        self.data    = torch.stack([base[i][0] for i in kept])
        self.targets = torch.tensor(noisy, dtype=torch.long)
        self.orig    = torch.tensor(targets[kept], dtype=torch.long)
        self.regions = [
            "noisy" if int(t) in cfg.NOISY_CLASSES else
            ("sparse" if int(t) in cfg.SPARSE_CLASSES else "clean")
            for t in self.orig
        ]

    def __len__(self): return len(self.targets)
    def __getitem__(self, i): return self.data[i], self.targets[i]


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(train_ds: Dataset) -> MLP:
    loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    model  = MLP(28*28, cfg.HIDDEN_DIMS, cfg.NUM_CLASSES).to(DEVICE)
    opt    = torch.optim.Adam(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    crit   = nn.CrossEntropyLoss()

    for _ in range(N_EPOCHS):
        model.train()
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        sched.step()

    model.eval()
    return model


# ── GradDot / GradCos attribution ────────────────────────────────────────────

def _grad_scores(model, train_ds, test_x, test_y, normalize: bool, eps: float = 1e-10):
    crit   = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]

    def grad_flat(x, y):
        model.zero_grad()
        crit(model(x.unsqueeze(0).to(DEVICE)), y.unsqueeze(0).to(DEVICE)).backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        return g / (g.norm() + eps) if normalize else g

    tg = torch.stack([grad_flat(test_x[i], test_y[i]) for i in range(len(test_x))])
    scores = []
    for x_b, y_b in DataLoader(train_ds, batch_size=256, shuffle=False):
        bg = torch.stack([grad_flat(x_b[i], y_b[i]) for i in range(len(x_b))])
        scores.append(tg @ bg.T)
    return torch.cat(scores, dim=1).cpu()


def graddot_scores(model, train_ds, test_x, test_y):
    return _grad_scores(model, train_ds, test_x, test_y, normalize=False)


def gradcos_scores(model, train_ds, test_x, test_y):
    """Cosine similarity version of GradDot. Scores ∈ [-1, 1]."""
    return _grad_scores(model, train_ds, test_x, test_y, normalize=True)


# ── Sample test indices ───────────────────────────────────────────────────────

def sample_test(region: str, n: int, rng):
    test_base = datasets.FashionMNIST(cfg.DATA_DIR, train=False, download=True, transform=_TRANSFORM)
    classes   = {"noisy": cfg.NOISY_CLASSES, "sparse": cfg.SPARSE_CLASSES, "clean": cfg.CLEAN_CLASSES}[region]
    cands     = [i for i, (_, y) in enumerate(test_base) if int(y) in classes]
    idx       = rng.choice(cands, size=min(n, len(cands)), replace=False)
    x = torch.stack([test_base[i][0] for i in idx])
    y = torch.tensor([test_base[i][1] for i in idx])
    return x, y


# ── Single ablation run ───────────────────────────────────────────────────────

def run_one(noise_rate: float, sparse_fraction: float, rng) -> tuple[dict, dict]:
    """Returns (graddot_results, gradcos_results) — one model train for both."""
    print(f"  noise={noise_rate:.2f}  sparse={sparse_fraction:.2f}", flush=True)
    train_ds = FMNISTAblation(noise_rate, sparse_fraction)
    model    = train_model(train_ds)

    gd_out, gc_out = {}, {}
    for region in ("noisy", "sparse", "clean"):
        x, y = sample_test(region, N_TEST_SAMPLES, rng)
        for out, scores in [
            (gd_out, graddot_scores(model, train_ds, x, y)),
            (gc_out, gradcos_scores(model, train_ds, x, y)),
        ]:
            out[region] = {
                k: float(np.mean([compute_all(scores[i])[k] for i in range(len(x))]))
                for k in ("abs_entropy", "pos_fraction", "mean_abs")
            }
    return gd_out, gc_out


# ── Sweep + plot ──────────────────────────────────────────────────────────────

def sweep_noise():
    print("\n=== Noise rate sweep ===")
    rng        = np.random.default_rng(cfg.SEED)
    gd_results = {}
    gc_results = {}
    for nr in NOISE_RATES:
        gd_results[nr], gc_results[nr] = run_one(nr, sparse_fraction=0.10, rng=rng)

    for fname, results in [("noise_sweep.json", gd_results), ("noise_sweep_gradcos.json", gc_results)]:
        with open(os.path.join(ABLATION_DIR, fname), "w") as f:
            json.dump(results, f, indent=2)

    for results, fname, title in [
        (gd_results, "ablation_noise.png",        "Effect of noise rate — GradDot"),
        (gc_results, "ablation_noise_gradcos.png", "Effect of noise rate — GradCos"),
    ]:
        _plot_sweep(
            param_values=NOISE_RATES,
            results=results,
            param_label="Noise rate (aleatoric ↑)",
            target_region="noisy",
            metrics=["abs_entropy", "pos_fraction"],
            fname=fname,
            title=title,
        )


def sweep_sparse():
    print("\n=== Sparse fraction sweep ===")
    rng        = np.random.default_rng(cfg.SEED)
    gd_results = {}
    gc_results = {}
    for sf in SPARSE_FRACTIONS:
        gd_results[sf], gc_results[sf] = run_one(noise_rate=0.30, sparse_fraction=sf, rng=rng)

    for fname, results in [("sparse_sweep.json", gd_results), ("sparse_sweep_gradcos.json", gc_results)]:
        with open(os.path.join(ABLATION_DIR, fname), "w") as f:
            json.dump(results, f, indent=2)

    for results, fname, title in [
        (gd_results, "ablation_sparse.png",        "Effect of sparse fraction — GradDot"),
        (gc_results, "ablation_sparse_gradcos.png", "Effect of sparse fraction — GradCos"),
    ]:
        _plot_sweep(
            param_values=SPARSE_FRACTIONS,
            results=results,
            param_label="Sparse fraction (epistemic ↑ as ↓)",
            target_region="sparse",
            metrics=["mean_abs"],
            fname=fname,
            title=title,
            invert_x=True,
        )


def _plot_sweep(param_values, results, param_label, target_region, metrics,
                fname, title, invert_x=False):
    metric_labels = {
        "abs_entropy":  "Entropy of |attribution|",
        "pos_fraction": "Positive fraction",
        "mean_abs":     "Mean |attribution|",
    }
    region_colors = {"noisy": "#e07b54", "sparse": "#5b8db8", "clean": "#6aab6a"}

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    fig.suptitle(title, fontsize=12)

    for ax, metric in zip(axes[0], metrics):
        for region in ("noisy", "sparse", "clean"):
            vals = [results[p][region][metric] for p in param_values]
            lw   = 2.5 if region == target_region else 1.0
            ls   = "-" if region == target_region else "--"
            ax.plot(param_values, vals, marker="o", linewidth=lw, linestyle=ls,
                    color=region_colors[region], label=region)
        ax.set_xlabel(param_label)
        ax.set_ylabel(metric_labels[metric])
        ax.legend()
        ax.grid(alpha=0.3)
        if invert_x:
            ax.invert_xaxis()

    plt.tight_layout()
    out = os.path.join(ABLATION_DIR, fname)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out}")


if __name__ == "__main__":
    os.makedirs(ABLATION_DIR, exist_ok=True)
    sweep_noise()
    sweep_sparse()
    print("\nAblation complete.")
