"""
Clean-patch Two Moons: baseline uncertainty decomposition + attribution
metrics (GradDot, GradCos, DualXDA, Influence), sampled per zone (not a
dense grid, for speed), mirroring the FMNIST region-based evaluation.

Zones:
  in_dist  -- has nearby training data, not near_boundary, not the patch
  patch    -- the relocated pure-class-0, far-from-boundary sparse patch
  boundary -- the original near-x=0 crossover band (aleatoric ground truth)
  ood      -- grid points far (> OOD_MIN_DIST) from any training point

By construction, patch and boundary are now geometrically disjoint and pull
on different axes: patch has zero label noise (pure class), boundary has the
genuine class overlap. A working two-signal decomposition should show:
  - abs_entropy / GradCos-pos_fraction-imbalance HIGH on boundary, LOW on patch
  - participation_ratio / top-k concentration LOW (concentrated) on patch,
    HIGH (diffuse) on boundary
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from scipy.stats import spearmanr

from config import (
    HIDDEN_DIMS, NUM_CLASSES, DROPOUT, GRID_SIZE, CKPT_DIR, RESULTS_DIR, CACHE_DIR,
    SEED, N_ENSEMBLE, MC_T, OOD_MIN_DIST, SPARSE_PATCH, N_TEST_PER_ZONE,
)
from dataset import make_dataset, make_grid, TwoMoonsDataset, BOUNDARY_WIDTH
from src.models import MLP
from src.metrics import compute_all

DEVICE = torch.device("cpu")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Zones ─────────────────────────────────────────────────────────────────────

def make_zones(X_train, grid):
    nn1 = NearestNeighbors(n_neighbors=1).fit(X_train)
    nn_dist, _ = nn1.kneighbors(grid)
    nn_dist = nn_dist[:, 0]
    x, y = grid[:, 0], grid[:, 1]
    patch = ((x >= SPARSE_PATCH["x_min"]) & (x <= SPARSE_PATCH["x_max"]) &
             (y >= SPARSE_PATCH["y_min"]) & (y <= SPARSE_PATCH["y_max"]))
    boundary = (np.abs(x) < BOUNDARY_WIDTH) & ~patch
    ood = (nn_dist > OOD_MIN_DIST) & ~patch & ~boundary
    in_dist = ~patch & ~boundary & ~ood
    return {"in_dist": in_dist, "patch": patch, "boundary": boundary, "ood": ood}, nn_dist


# ── Baseline ensemble / MC dropout ────────────────────────────────────────────

def load_ensemble():
    models = []
    for i in range(N_ENSEMBLE):
        m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
        m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"model_{i}.pt"), map_location=DEVICE))
        m.eval()
        models.append(m)
    return models


def _entropy(probs):
    return -(probs * (probs + 1e-10).log()).sum(-1)


def ensemble_uncertainty(models, X):
    member_probs = []
    with torch.no_grad():
        for m in models:
            member_probs.append(F.softmax(m(X), dim=-1))
    stacked = torch.stack(member_probs, dim=0)
    mean_prob = stacked.mean(0)
    total = _entropy(mean_prob)
    ale = _entropy(stacked).mean(0)
    epi = (total - ale).clamp(min=0)
    return ale.numpy(), epi.numpy()


# ── Attribution (sampled per zone) ────────────────────────────────────────────

def load_model(idx=0):
    m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, f"model_{idx}.pt"), map_location=DEVICE))
    m.eval()
    return m


def grad_scores(model, train_ds, x_q, y_q, normalize, eps=1e-10):
    crit = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]

    def grad_flat(x, y):
        model.zero_grad()
        crit(model(x.unsqueeze(0)), y.unsqueeze(0)).backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        return g / (g.norm() + eps) if normalize else g

    tg = torch.stack([grad_flat(x_q[i], y_q[i]) for i in range(len(x_q))])
    train_grads = []
    for i in range(len(train_ds)):
        x, y = train_ds[i]
        train_grads.append(grad_flat(x, y))
    train_grads = torch.stack(train_grads)
    return (tg @ train_grads.T)   # (Nq, N_train)


def dualxda_scores(model, train_ds, x_q, y_q):
    from dualxda import DualDA
    os.makedirs(CACHE_DIR, exist_ok=True)
    explainer = DualDA(model=model, dataset=train_ds, classifier_layer="classifier",
                        device=str(DEVICE), cache_dir=CACHE_DIR)
    return explainer.attribute(x_q, xpl_targets=y_q)


def build_influence_analyzer(model, train_ds):
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments
    from kronfluence.task import Task

    crit = nn.CrossEntropyLoss()

    class MoonsTask(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch
            return crit(model(x), y)
        def compute_measurement(self, batch, model):
            x, y = batch
            return crit(model(x), y)

    task = MoonsTask()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(analysis_name="exp0_two_moons_clean", model=prepared, task=task, output_dir=CACHE_DIR)
    analyzer.fit_all_factors(factors_name="ekfac", dataset=train_ds, per_device_batch_size=64,
                              factor_args=FactorArguments(strategy="ekfac"), overwrite_output_dir=False)
    return analyzer


def influence_scores(analyzer, train_ds, x_q, y_q, scores_name):
    from kronfluence.arguments import ScoreArguments
    from torch.utils.data import TensorDataset

    q_ds = TensorDataset(x_q, y_q)
    analyzer.compute_pairwise_scores(
        scores_name=scores_name, factors_name="ekfac", query_dataset=q_ds, train_dataset=train_ds,
        per_device_query_batch_size=len(x_q), score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
        overwrite_output_dir=True,
    )
    return analyzer.load_pairwise_scores(scores_name)["all_modules"]


# ── Orchestration ──────────────────────────────────────────────────────────────

def run():
    rng = np.random.default_rng(SEED)
    X_train, y_train, _, _ = make_dataset()
    train_ds = TwoMoonsDataset(X_train, y_train)
    grid, xx, yy = make_grid(GRID_SIZE)
    zones, nn_dist = make_zones(X_train, grid)

    print("Zone sizes:", {k: int(v.sum()) for k, v in zones.items()})

    # ── Baseline decorrelation check (full grid, cheap: forward passes only) ──
    models = load_ensemble()
    X_grid = torch.tensor(grid, dtype=torch.float32)
    ale_ens, epi_ens = ensemble_uncertainty(models, X_grid)

    print(f"\n{'Zone':<10} {'ensemble_aleatoric':>20} {'ensemble_epistemic':>20}")
    zone_base = {}
    for name, mask in zones.items():
        a, e = float(ale_ens[mask].mean()), float(epi_ens[mask].mean())
        zone_base[name] = {"aleatoric": a, "epistemic": e}
        print(f"{name:<10} {a:>20.4f} {e:>20.4f}")

    r_ale_epi, _ = spearmanr(ale_ens, epi_ens)
    print(f"\nSpearman rho(ensemble_aleatoric, ensemble_epistemic) over full grid = {r_ale_epi:.3f}  "
          f"(closer to 0 = better decorrelated by construction)")

    # ── Sample query points per zone for attribution (mirrors FMNIST setup) ──
    model = load_model(0)
    with torch.no_grad():
        y_pred_grid = model(X_grid).argmax(1)

    zone_names = ["in_dist", "patch", "boundary", "ood"]
    zone_samples = {}
    for name in zone_names:
        idx_pool = np.where(zones[name])[0]
        idx = rng.choice(idx_pool, size=min(N_TEST_PER_ZONE, len(idx_pool)), replace=False)
        zone_samples[name] = (X_grid[idx], y_pred_grid[idx])

    methods_results = {}

    print("\nComputing GradDot / GradCos...")
    gd_res, gc_res = {}, {}
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        gd_res[name] = grad_scores(model, train_ds, x_q, y_q, normalize=False)
        gc_res[name] = grad_scores(model, train_ds, x_q, y_q, normalize=True)
    methods_results["graddot"] = gd_res
    methods_results["gradcos"] = gc_res

    print("Computing DualXDA...")
    dx_res = {}
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        dx_res[name] = dualxda_scores(model, train_ds, x_q, y_q)
    methods_results["dualxda"] = dx_res

    print("Computing Influence (EK-FAC)...")
    analyzer = build_influence_analyzer(model, train_ds)
    inf_res = {}
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        inf_res[name] = influence_scores(analyzer, train_ds, x_q, y_q, scores_name=f"pairwise_{name}")
    methods_results["influence"] = inf_res

    # ── Metrics table ────────────────────────────────────────────────────────
    print(f"\n{'='*100}")
    all_metrics = {}
    for method, res in methods_results.items():
        print(f"\n── {method.upper()} ──")
        header = (f"{'Zone':<10} {'entropy':>9} {'pos_frac':>9} {'mean_abs':>10} "
                  f"{'mean_abs_n':>11} {'PR/N':>7} {'top10':>7} {'top100':>7}")
        print(header)
        print("-" * len(header))
        method_metrics = {}
        for name in zone_names:
            scores = res[name]   # (Nq, N_train)
            n_train = scores.shape[1]
            rows = [compute_all(scores[i]) for i in range(scores.shape[0])]
            agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            method_metrics[name] = agg
            print(f"{name:<10} {agg['abs_entropy']:>9.3f} {agg['pos_fraction']:>9.3f} "
                  f"{agg['mean_abs']:>10.4f} {agg['mean_abs_normalized']:>11.5f} "
                  f"{agg['participation_ratio']/n_train:>7.3f} {agg['top10_concentration']:>7.3f} "
                  f"{agg['top100_concentration']:>7.3f}")
        all_metrics[method] = method_metrics

    torch.save({
        "zone_baseline": zone_base, "rho_ale_epi_grid": float(r_ale_epi),
        "attribution_metrics": all_metrics, "zone_sizes": {k: int(v.sum()) for k, v in zones.items()},
    }, os.path.join(RESULTS_DIR, "clean_patch_results.pt"))
    print(f"\nSaved -> {RESULTS_DIR}/clean_patch_results.pt")


if __name__ == "__main__":
    run()
