"""
Cycle 15 -- cross-seed stability test. Reuses model_1.pt (a different
independently-trained ensemble member, same data, same architecture) to
recompute zone-level attribution metrics with a FRESH DualXDA SVM fit and a
FRESH EK-FAC factor fit (both keyed by model identity elsewhere, so must not
share a cache directory with the model_0 run) and compares against the
model_0 numbers already saved in clean_patch_results.pt.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch

from config import HIDDEN_DIMS, NUM_CLASSES, DROPOUT, GRID_SIZE, RESULTS_DIR, CKPT_DIR, SEED, N_TEST_PER_ZONE
from dataset import make_dataset, make_grid, TwoMoonsDataset
from src.models import MLP
from src.metrics import compute_all
from evaluate import make_zones, grad_scores, build_influence_analyzer, influence_scores

DEVICE = torch.device("cpu")
CACHE_DIR_SEED1 = os.path.join(RESULTS_DIR, "cache_seed1")
os.makedirs(CACHE_DIR_SEED1, exist_ok=True)


def load_model_seed1():
    m = MLP(2, HIDDEN_DIMS, NUM_CLASSES, dropout=DROPOUT).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(CKPT_DIR, "model_1.pt"), map_location=DEVICE))
    m.eval()
    return m


def dualxda_scores_seed1(model, train_ds, x_q, y_q):
    from dualxda import DualDA
    explainer = DualDA(model=model, dataset=train_ds, classifier_layer="classifier",
                        device=str(DEVICE), cache_dir=CACHE_DIR_SEED1)
    return explainer.attribute(x_q, xpl_targets=y_q)


def run():
    rng = np.random.default_rng(SEED)
    X_train, y_train, _, _ = make_dataset()
    train_ds = TwoMoonsDataset(X_train, y_train)
    grid, xx, yy = make_grid(GRID_SIZE)
    zones, nn_dist = make_zones(X_train, grid)

    model = load_model_seed1()
    X_grid = torch.tensor(grid, dtype=torch.float32)
    with torch.no_grad():
        y_pred_grid = model(X_grid).argmax(1)

    zone_names = ["in_dist", "patch", "boundary", "ood"]
    zone_samples = {}
    for name in zone_names:
        idx_pool = np.where(zones[name])[0]
        idx = rng.choice(idx_pool, size=min(N_TEST_PER_ZONE, len(idx_pool)), replace=False)
        zone_samples[name] = (X_grid[idx], y_pred_grid[idx])

    print("Computing GradDot/GradCos/DualXDA (model_1, fresh SVM fit)...")
    methods_results = {"graddot": {}, "gradcos": {}, "dualxda": {}, "influence": {}}
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        methods_results["graddot"][name] = grad_scores(model, train_ds, x_q, y_q, normalize=False)
        methods_results["gradcos"][name] = grad_scores(model, train_ds, x_q, y_q, normalize=True)
        methods_results["dualxda"][name] = dualxda_scores_seed1(model, train_ds, x_q, y_q)

    print("Computing Influence (model_1, fresh EK-FAC fit)...")
    import kronfluence
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments
    from kronfluence.task import Task
    import torch.nn as nn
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
    analyzer = Analyzer(analysis_name="exp0_two_moons_clean_seed1", model=prepared, task=task, output_dir=CACHE_DIR_SEED1)
    analyzer.fit_all_factors(factors_name="ekfac", dataset=train_ds, per_device_batch_size=64,
                              factor_args=FactorArguments(strategy="ekfac"), overwrite_output_dir=False)
    for name in zone_names:
        x_q, y_q = zone_samples[name]
        methods_results["influence"][name] = influence_scores(analyzer, train_ds, x_q, y_q, scores_name=f"pairwise_seed1_{name}")

    print(f"\n{'Method':<10} {'Zone':<10} {'entropy':>9} {'pos_frac':>9} {'mean_abs':>10}")
    all_metrics = {}
    for method, res in methods_results.items():
        method_metrics = {}
        for name in zone_names:
            scores = res[name]
            rows = [compute_all(scores[i]) for i in range(scores.shape[0])]
            agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            method_metrics[name] = agg
            print(f"{method:<10} {name:<10} {agg['abs_entropy']:>9.3f} {agg['pos_fraction']:>9.3f} {agg['mean_abs']:>10.4f}")
        all_metrics[method] = method_metrics

    torch.save({"attribution_metrics": all_metrics}, os.path.join(RESULTS_DIR, "clean_patch_results_seed1.pt"))
    print(f"\nSaved -> {RESULTS_DIR}/clean_patch_results_seed1.pt")


if __name__ == "__main__":
    run()
