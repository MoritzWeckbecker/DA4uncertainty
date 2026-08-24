"""
Compute attribution-based uncertainty scores over the Two Moons grid.

For each grid point we compute GradDot, Influence, and DualXDA attributions
over all training points, then derive the uncertainty signals:
  - abs_entropy  → aleatoric proxy
  - mean_abs     → 1/epistemic proxy (high = not epistemic)

Results are saved as numpy arrays matching the grid shape.

Usage:
    uv run python experiments/exp0_two_moons/run_attribution.py [--method graddot|influence|dualxda|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    HIDDEN_DIMS, NUM_CLASSES, DROPOUT, GRID_SIZE, CKPT_DIR, RESULTS_DIR, CACHE_DIR, SEED,
)
from dataset import make_dataset, TwoMoonsDataset, make_grid
from src.models import MLP
from src.metrics import compute_all

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRID_BATCH = 50   # number of grid points to attribute at once


def load_model(idx: int = 0) -> MLP:
    m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"model_{idx}.pt"), map_location=DEVICE))
    m.eval()
    return m


# ── GradDot ───────────────────────────────────────────────────────────────────

def _make_grad_flat(model, params, crit, normalize: bool = False, eps: float = 1e-10):
    """Return a grad_flat closure for the given model/params/criterion."""
    def grad_flat(x, y):
        model.zero_grad()
        crit(model(x.unsqueeze(0).to(DEVICE)), y.unsqueeze(0).to(DEVICE)).backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        return g / (g.norm() + eps) if normalize else g
    return grad_flat


def _attribution_grid(model, train_ds, normalize: bool, label: str):
    params = [p for p in model.parameters() if p.requires_grad]
    crit   = nn.CrossEntropyLoss()
    grad_flat = _make_grad_flat(model, params, crit, normalize=normalize)

    train_grads = []
    for x_b, y_b in DataLoader(train_ds, batch_size=64, shuffle=False):
        for i in range(len(x_b)):
            train_grads.append(grad_flat(x_b[i], y_b[i]))
    train_grads = torch.stack(train_grads)   # (N_train, D)

    grid, xx, yy = make_grid(GRID_SIZE)
    X_grid = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        y_grid = model(X_grid.to(DEVICE)).argmax(1)

    entropy_map  = np.zeros(len(grid))
    mean_abs_map = np.zeros(len(grid))

    for start in range(0, len(grid), GRID_BATCH):
        end  = min(start + GRID_BATCH, len(grid))
        x_b  = X_grid[start:end]
        y_b  = y_grid[start:end]
        test_grads = torch.stack([grad_flat(x_b[i], y_b[i]) for i in range(len(x_b))])
        scores = (test_grads @ train_grads.T).cpu()  # (B, N_train)
        for i in range(len(x_b)):
            m = compute_all(scores[i])
            entropy_map[start + i]  = m["abs_entropy"]
            mean_abs_map[start + i] = m["mean_abs"]
        if start % 500 == 0:
            print(f"  {label}: {start}/{len(grid)}", flush=True)

    return entropy_map, mean_abs_map, xx, yy


def graddot_grid(model, train_ds):
    return _attribution_grid(model, train_ds, normalize=False, label="GradDot")


def gradcos_grid(model, train_ds):
    return _attribution_grid(model, train_ds, normalize=True, label="GradCos")


# ── Influence Functions ───────────────────────────────────────────────────────

def influence_grid(model, train_ds):
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments, ScoreArguments
    from kronfluence.task import Task
    from torch.utils.data import TensorDataset

    crit = nn.CrossEntropyLoss()

    class MoonsTask(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch
            return crit(model(x), y)
        def compute_measurement(self, batch, model):
            x, y = batch
            return crit(model(x), y)

    task     = MoonsTask()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(
        analysis_name="exp0_two_moons",
        model=prepared, task=task, output_dir=CACHE_DIR,
    )
    analyzer.fit_all_factors(
        factors_name="ekfac", dataset=train_ds,
        per_device_batch_size=64,
        factor_args=FactorArguments(strategy="ekfac"),
        overwrite_output_dir=False,
    )

    grid, xx, yy = make_grid(GRID_SIZE)
    X_grid = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        y_grid = model(X_grid.to(DEVICE)).argmax(1).cpu()

    entropy_map  = np.zeros(len(grid))
    mean_abs_map = np.zeros(len(grid))

    for start in range(0, len(grid), GRID_BATCH):
        end   = min(start + GRID_BATCH, len(grid))
        x_b   = X_grid[start:end]
        y_b   = y_grid[start:end]
        q_ds  = TensorDataset(x_b, y_b)
        analyzer.compute_pairwise_scores(
            scores_name=f"grid_{start}",
            factors_name="ekfac",
            query_dataset=q_ds,
            train_dataset=train_ds,
            per_device_query_batch_size=len(x_b),
            score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
            overwrite_output_dir=True,
        )
        scores = analyzer.load_pairwise_scores(f"grid_{start}")["all_modules"].cpu()
        for i in range(len(x_b)):
            m = compute_all(scores[i])
            entropy_map[start + i]  = m["abs_entropy"]
            mean_abs_map[start + i] = m["mean_abs"]
        if start % 500 == 0:
            print(f"  Influence: {start}/{len(grid)}", flush=True)

    return entropy_map, mean_abs_map, xx, yy


# ── DualXDA ───────────────────────────────────────────────────────────────────

def dualxda_grid(model, train_ds):
    from dualxda import DualDA

    os.makedirs(CACHE_DIR, exist_ok=True)
    explainer = DualDA(
        model=model, dataset=train_ds,
        classifier_layer="classifier",
        device=str(DEVICE), cache_dir=CACHE_DIR,
    )

    grid, xx, yy = make_grid(GRID_SIZE)
    X_grid = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        y_grid = model(X_grid.to(DEVICE)).argmax(1)

    entropy_map  = np.zeros(len(grid))
    mean_abs_map = np.zeros(len(grid))

    for start in range(0, len(grid), GRID_BATCH):
        end    = min(start + GRID_BATCH, len(grid))
        scores = explainer.attribute(
            X_grid[start:end].to(DEVICE),
            xpl_targets=y_grid[start:end],
        ).cpu()
        for i in range(end - start):
            m = compute_all(scores[i])
            entropy_map[start + i]  = m["abs_entropy"]
            mean_abs_map[start + i] = m["mean_abs"]
        if start % 500 == 0:
            print(f"  DualXDA: {start}/{len(grid)}", flush=True)

    return entropy_map, mean_abs_map, xx, yy


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_maps(method, entropy_map, mean_abs_map, X_train, y_train, xx, yy, nn_dist=None):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from config import SPARSE_PATCH, OOD_MIN_DIST

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Two Moons attribution uncertainty — {method}", fontsize=13)
    for ax, vals, title in zip(
        axes,
        [entropy_map, mean_abs_map],
        ["Attribution entropy (aleatoric proxy)", "Mean |attribution| (epistemic proxy)"],
    ):
        im = ax.contourf(xx, yy, vals.reshape(xx.shape), levels=50, cmap="hot_r", alpha=0.85)
        plt.colorbar(im, ax=ax)
        ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1], c="steelblue", s=5, alpha=0.4)
        ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1], c="tomato",    s=5, alpha=0.4)
        # Sparse patch boundary (sparse support zone)
        rect = patches.Rectangle(
            (SPARSE_PATCH["x_min"], SPARSE_PATCH["y_min"]),
            SPARSE_PATCH["x_max"] - SPARSE_PATCH["x_min"],
            SPARSE_PATCH["y_max"] - SPARSE_PATCH["y_min"],
            linewidth=1.5, edgecolor="#e07b54", facecolor="none", linestyle="--",
        )
        ax.add_patch(rect)
        # OOD zone boundary
        if nn_dist is not None:
            ax.contour(xx, yy, (nn_dist > OOD_MIN_DIST).reshape(xx.shape).astype(float),
                       levels=[0.5], colors=["#7bc47b"], linewidths=1.5, linestyles=":")
        ax.set_title(title)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, f"attribution_maps_{method}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {path}")


def replot_all():
    """Regenerate all attribution maps from saved .npy files (no recomputation)."""
    from sklearn.neighbors import NearestNeighbors
    X_train, y_train, _, _, _ = make_dataset()
    grid, xx, yy = make_grid(GRID_SIZE)
    nn = NearestNeighbors(n_neighbors=1).fit(X_train)
    nn_dist = nn.kneighbors(grid)[0][:, 0]

    for method in ["graddot", "gradcos", "influence", "dualxda"]:
        ent_path  = os.path.join(RESULTS_DIR, f"entropy_{method}.npy")
        mabs_path = os.path.join(RESULTS_DIR, f"mean_abs_{method}.npy")
        if not os.path.exists(ent_path):
            print(f"  [skip] {method} — no saved data")
            continue
        ent  = np.load(ent_path)
        mabs = np.load(mabs_path)
        plot_maps(method, ent, mabs, X_train, y_train, xx, yy, nn_dist=nn_dist)
        print(f"  Replotted {method}")


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(method: str):
    from sklearn.neighbors import NearestNeighbors
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X_train, y_train, _, _, _ = make_dataset()
    train_ds = TwoMoonsDataset(X_train, y_train)
    model    = load_model(0)
    _, xx, yy = make_grid(GRID_SIZE)

    if method == "graddot":
        ent, mabs, xx, yy = graddot_grid(model, train_ds)
    elif method == "gradcos":
        ent, mabs, xx, yy = gradcos_grid(model, train_ds)
    elif method == "influence":
        ent, mabs, xx, yy = influence_grid(model, train_ds)
    elif method == "dualxda":
        ent, mabs, xx, yy = dualxda_grid(model, train_ds)
    else:
        raise ValueError(method)

    np.save(os.path.join(RESULTS_DIR, f"entropy_{method}.npy"),  ent)
    np.save(os.path.join(RESULTS_DIR, f"mean_abs_{method}.npy"), mabs)

    grid, _, _ = make_grid(GRID_SIZE)
    nn_dist = NearestNeighbors(n_neighbors=1).fit(X_train).kneighbors(grid)[0][:, 0]
    plot_maps(method, ent, mabs, X_train, y_train, xx, yy, nn_dist=nn_dist)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="all",
                        choices=["graddot", "gradcos", "influence", "dualxda", "all"])
    args    = parser.parse_args()
    methods = ["graddot", "gradcos", "influence", "dualxda"] if args.method == "all" else [args.method]
    for m in methods:
        print(f"\n{'='*50}\nRunning: {m}\n{'='*50}")
        run(m)
