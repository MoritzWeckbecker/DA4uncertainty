"""
Clean deJong sweep experiments on FMNIST — no region structure.

Experiment 1 (dataset size):
    Train on DATASET_FRACTIONS of the full 60 k training set.
    Proxy for U_e: test accuracy (higher → lower EU).

Experiment 2 (label noise):
    Train with NOISE_RATES fraction of labels randomly shuffled.
    Proxy for U_a: noise rate (higher → higher AU).

For each level: train a fresh MLP, evaluate accuracy, compute attribution
scores on a FIXED set of N_TEST test samples (same across all levels),
aggregate metrics to a single mean value per (metric, level).

Results saved to results/clean_dejong/exp{1,2}_{method}.pt:
    {
      "fraction" | "noise_rate": list[float],
      "accuracies": list[float],
      "metrics": { metric_name: list[float] }   # one mean per level
    }

Usage:
    uv run python experiments/clean_dejong/sweep.py --experiment 1 [--method graddot|gradcos|influence|dualxda|all]
    uv run python experiments/clean_dejong/sweep.py --experiment 2 [--method graddot|gradcos|influence|dualxda|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    HIDDEN_DIMS, NUM_CLASSES, NUM_EPOCHS, BATCH_SIZE, LR, WEIGHT_DECAY, SEED,
    DATASET_FRACTIONS, NOISE_RATES, N_TEST, METHODS, METRIC_NAMES, RESULTS_DIR,
)
from dataset import FMNISTFractionDataset, FMNISTGlobalNoiseDataset, get_test_dataset
from src.models import MLP
from src.metrics import compute_all

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(train_ds) -> tuple[MLP, float]:
    test_ds     = get_test_dataset()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False,
                               num_workers=4, pin_memory=True)

    model     = MLP(in_features=28*28, hidden_dims=HIDDEN_DIMS, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_state = 0.0, None
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            criterion(model(x), y).backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                correct += (model(x).argmax(1) == y).sum().item()
                total   += len(y)
        acc = correct / total
        if acc > best_acc:
            best_acc   = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"    epoch {epoch:3d}/{NUM_EPOCHS}  test_acc={acc:.3f}"
              f"{' *' if acc == best_acc else ''}")

    model.load_state_dict(best_state)
    model.eval()
    return model, best_acc


# ── Attribution ───────────────────────────────────────────────────────────────

def _grad_scores(model, train_ds, test_x, test_y, normalize=False, eps=1e-10):
    criterion = nn.CrossEntropyLoss()
    params    = [p for p in model.parameters() if p.requires_grad]

    def grad_flat(x, y):
        model.zero_grad()
        criterion(model(x.unsqueeze(0).to(DEVICE)), y.unsqueeze(0).to(DEVICE)).backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        return g / (g.norm() + eps) if normalize else g

    test_grads = torch.stack([grad_flat(test_x[i], test_y[i]) for i in range(len(test_x))])
    scores = []
    for xb, yb in DataLoader(train_ds, batch_size=128, shuffle=False):
        bg = torch.stack([grad_flat(xb[i], yb[i]) for i in range(len(xb))])
        scores.append(test_grads @ bg.T)
    return torch.cat(scores, dim=1).cpu()


def compute_scores(method, model, train_ds, test_x, test_y, cache_dir):
    if method == "graddot":
        return _grad_scores(model, train_ds, test_x, test_y, normalize=False)
    elif method == "gradcos":
        return _grad_scores(model, train_ds, test_x, test_y, normalize=True)
    elif method == "influence":
        from kronfluence.analyzer import Analyzer, prepare_model
        from kronfluence.arguments import FactorArguments, ScoreArguments
        from kronfluence.task import Task
        from torch.utils.data import TensorDataset

        criterion = nn.CrossEntropyLoss()

        class FMNISTTask(Task):
            def compute_train_loss(self, batch, model, sample=False):
                x, y = batch; return criterion(model(x), y)
            def compute_measurement(self, batch, model):
                x, y = batch; return criterion(model(x), y)

        task     = FMNISTTask()
        prepared = prepare_model(model, task)
        analyzer = Analyzer(
            analysis_name="clean_dejong", model=prepared, task=task, output_dir=cache_dir,
        )
        analyzer.fit_all_factors(
            factors_name="ekfac", dataset=train_ds, per_device_batch_size=256,
            factor_args=FactorArguments(strategy="ekfac"), overwrite_output_dir=True,
        )
        analyzer.compute_pairwise_scores(
            scores_name="pairwise", factors_name="ekfac",
            query_dataset=TensorDataset(test_x, test_y),
            train_dataset=train_ds,
            per_device_query_batch_size=len(test_x),
            score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
            overwrite_output_dir=True,
        )
        return analyzer.load_pairwise_scores("pairwise")["all_modules"].cpu()
    elif method == "dualxda":
        from dualxda import DualDA
        explainer = DualDA(
            model=model, dataset=train_ds, classifier_layer="classifier",
            device=str(DEVICE), cache_dir=cache_dir,
        )
        with torch.no_grad():
            pred_y = model(test_x.to(DEVICE)).argmax(1)
        return explainer.attribute(test_x.to(DEVICE), xpl_targets=pred_y).cpu()
    else:
        raise ValueError(method)


# ── Fixed test samples (same across all levels) ───────────────────────────────

def get_fixed_test_samples() -> tuple[torch.Tensor, torch.Tensor]:
    rng     = np.random.default_rng(SEED)
    test_ds = get_test_dataset()
    idx     = rng.choice(len(test_ds), size=N_TEST, replace=False)
    x = torch.stack([test_ds[i][0] for i in idx])
    y = torch.tensor([test_ds[i][1] for i in idx])
    return x, y


# ── Main sweep ────────────────────────────────────────────────────────────────

def run_sweep(experiment: int, method: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_dir = os.path.join(RESULTS_DIR, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    levels    = DATASET_FRACTIONS if experiment == 1 else NOISE_RATES
    level_key = "fraction"        if experiment == 1 else "noise_rate"
    out_path  = os.path.join(RESULTS_DIR, f"exp{experiment}_{method}.pt")

    # ── Resume support ────────────────────────────────────────────────────────
    if os.path.exists(out_path):
        results = torch.load(out_path, map_location="cpu", weights_only=False)
        n_done  = len(results["accuracies"])
        if n_done >= len(levels):
            print(f"[SKIP] All {n_done} levels done → {out_path}")
            return
        print(f"Resuming from level {n_done}/{len(levels)}")
        levels_todo = levels[n_done:]
    else:
        results     = {level_key: levels, "accuracies": [],
                       "metrics": {k: [] for k in METRIC_NAMES}}
        levels_todo = levels

    test_x, test_y = get_fixed_test_samples()

    for level in levels_todo:
        abs_idx    = len(results["accuracies"])
        level_cache = os.path.join(cache_dir, f"exp{experiment}_level{abs_idx:02d}")
        os.makedirs(level_cache, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Exp{experiment}  {level_key}={level}  method={method}")
        print(f"{'='*60}")

        train_ds = (FMNISTFractionDataset(fraction=level) if experiment == 1
                    else FMNISTGlobalNoiseDataset(noise_rate=level))
        print(f"  Training set size: {len(train_ds)}")

        model, acc = train_model(train_ds)
        results["accuracies"].append(acc)
        print(f"  Best test acc: {acc:.4f}")

        print(f"\n  Computing {method} scores ({len(test_x)} test samples)…")
        scores = compute_scores(method, model, train_ds, test_x, test_y, level_cache)

        # One mean per metric across all test samples
        per_sample = [compute_all(scores[i]) for i in range(scores.shape[0])]
        for metric in METRIC_NAMES:
            mean_val = float(np.mean([m[metric] for m in per_sample]))
            results["metrics"][metric].append(mean_val)
            print(f"    {metric}: {mean_val:.4f}")

        torch.save(results, out_path)
        print(f"\n  → Saved to {out_path}")

    print(f"\nFinished exp{experiment} / {method}  →  {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, required=True, choices=[1, 2])
    parser.add_argument("--method", default="graddot",
                        choices=["graddot", "gradcos", "influence", "dualxda", "all"])
    args    = parser.parse_args()
    methods = METHODS if args.method == "all" else [args.method]
    for m in methods:
        print(f"\n{'#'*60}\nMethod: {m}\n{'#'*60}")
        run_sweep(args.experiment, m)
