"""
Run deJong-style sweep experiments on Fashion-MNIST.

Experiment 1 — Dataset size sweep (epistemic):
    Train on DATASET_FRACTIONS of the training set.
    Accuracy proxy for true U_e: higher acc → lower EU.

Experiment 2 — Label noise sweep (aleatoric):
    Train with NOISE_RATES of global label shuffling.
    Noise rate is the proxy for true U_a: higher noise → higher AU.

For each (experiment, level, method) combination the script:
  1. Builds the appropriate training dataset for that level.
  2. Trains a fresh MLP (same architecture as exp1_fmnist).
  3. Evaluates test accuracy on the in-distribution test set.
  4. Computes attribution scores for a FIXED set of test samples
     (sampled once at script start, identical across all levels).
  5. Aggregates attribution metrics (mean per region) and saves results.

Results are saved to:
    results/exp_dejong/exp{1,2}_{method}.pt

Structure of each .pt file:
    {
      "fraction"   | "noise_rate": list[float],   # manipulation levels
      "accuracies": list[float],                   # test acc per level
      "metrics": {
          region: {
              metric_name: list[float],            # mean across test samples, one per level
          }
      }
    }

Incremental saving: after each level the file is updated, so interrupted
runs can be resumed automatically.

Usage:
    uv run python experiments/exp_dejong/sweep.py --experiment 1 [--method graddot|gradcos|influence|dualxda|all]
    uv run python experiments/exp_dejong/sweep.py --experiment 2 [--method graddot|gradcos|influence|dualxda|all]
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
    NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES,
    DATASET_FRACTIONS, NOISE_RATES, N_TEST_PER_REGION,
    METHODS, REGIONS, METRIC_NAMES, DATA_DIR, RESULTS_DIR,
)
from dataset import FMNISTFractionDataset, FMNISTGlobalNoiseDataset, get_test_dataset
from src.models import MLP
from src.metrics import compute_all

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Training ──────────────────────────────────────────────────────────────────

def train_model(train_ds) -> tuple[MLP, float]:
    """Train a fresh MLP on train_ds; return (model at best val acc, best acc)."""
    test_ds = get_test_dataset()
    trained_classes = set(range(NUM_CLASSES)) - set(OOD_CLASSES)
    test_indices    = [i for i, (_, y) in enumerate(test_ds) if int(y) in trained_classes]
    test_ds_eval    = torch.utils.data.Subset(test_ds, test_indices)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds_eval, batch_size=512, shuffle=False,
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
        print(f"    epoch {epoch:3d}/{NUM_EPOCHS}  test_acc={acc:.3f}{' *' if acc == best_acc else ''}")

    model.load_state_dict(best_state)
    model.eval()
    return model, best_acc


# ── Attribution helpers ───────────────────────────────────────────────────────

def _grad_scores(model, train_ds, test_x, test_y, normalize=False, eps=1e-10):
    """GradDot (normalize=False) or GradCos (normalize=True). Returns (N_test, N_train)."""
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


def _influence_scores(model, train_ds, test_x, test_y, cache_dir):
    """K-FAC influence functions via kronfluence. Returns (N_test, N_train)."""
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
        analysis_name="dejong_sweep", model=prepared, task=task, output_dir=cache_dir,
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


def compute_scores(method, model, train_ds, test_x, test_y, cache_dir):
    """Dispatch to the correct attribution method. Returns (N_test, N_train)."""
    if method == "graddot":
        return _grad_scores(model, train_ds, test_x, test_y, normalize=False)
    elif method == "gradcos":
        return _grad_scores(model, train_ds, test_x, test_y, normalize=True)
    elif method == "influence":
        return _influence_scores(model, train_ds, test_x, test_y, cache_dir)
    elif method == "dualxda":
        from dualxda import DualDA
        explainer = DualDA(
            model=model, dataset=train_ds, classifier_layer="classifier",
            device=str(DEVICE), cache_dir=cache_dir,
        )
        # Use model predictions as targets: DualXDA explains the model's
        # decision, and OOD test labels (e.g. class 8/9) are unknown to the
        # SVM trained only on in-distribution classes.
        with torch.no_grad():
            pred_y = model(test_x.to(DEVICE)).argmax(1)
        return explainer.attribute(test_x.to(DEVICE), xpl_targets=pred_y).cpu()
    else:
        raise ValueError(method)


# ── Fixed test samples ────────────────────────────────────────────────────────

def get_fixed_test_samples() -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """
    Sample N_TEST_PER_REGION test images per region once (fixed seed).
    Returned as {region: (x_tensor, y_tensor)}.
    These are identical across all sweep levels.
    """
    rng      = np.random.default_rng(SEED)
    test_ds  = get_test_dataset()
    region_map = {
        "noisy":  NOISY_CLASSES,
        "sparse": SPARSE_CLASSES,
        "clean":  CLEAN_CLASSES,
        "ood":    OOD_CLASSES,
    }
    samples = {}
    for region, classes in region_map.items():
        candidates = [i for i, (_, y) in enumerate(test_ds) if int(y) in set(classes)]
        chosen     = rng.choice(candidates, size=min(N_TEST_PER_REGION, len(candidates)), replace=False)
        samples[region] = (
            torch.stack([test_ds[i][0] for i in chosen]),
            torch.tensor([test_ds[i][1] for i in chosen]),
        )
    return samples


# ── Main sweep ────────────────────────────────────────────────────────────────

def run_sweep(experiment: int, method: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cache_dir = os.path.join(RESULTS_DIR, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    levels    = DATASET_FRACTIONS if experiment == 1 else NOISE_RATES
    level_key = "fraction"        if experiment == 1 else "noise_rate"
    out_path  = os.path.join(RESULTS_DIR, f"exp{experiment}_{method}.pt")

    # ── Resume support ────────────────────────────────────────────────────────
    empty_metrics = {r: {k: [] for k in METRIC_NAMES} for r in REGIONS}
    if os.path.exists(out_path):
        results   = torch.load(out_path, map_location="cpu", weights_only=False)
        n_done    = len(results["accuracies"])
        if n_done >= len(levels):
            print(f"[SKIP] All {n_done} levels already done → {out_path}")
            return
        print(f"Resuming from level {n_done}/{len(levels)}")
        levels_todo = levels[n_done:]
    else:
        results     = {level_key: levels, "accuracies": [], "metrics": empty_metrics}
        levels_todo = levels

    test_samples = get_fixed_test_samples()

    for level_idx, level in enumerate(levels_todo):
        # Absolute level index (accounts for resumed runs)
        abs_level_idx = len(results["accuracies"])

        print(f"\n{'='*60}")
        print(f"Exp{experiment}  {level_key}={level}  method={method}")
        print(f"{'='*60}")

        if experiment == 1:
            train_ds = FMNISTFractionDataset(fraction=level)
        else:
            train_ds = FMNISTGlobalNoiseDataset(noise_rate=level)
        print(f"  Training set size: {len(train_ds)}")

        model, acc = train_model(train_ds)
        results["accuracies"].append(acc)
        print(f"  Best test acc: {acc:.4f}")

        # Per-level cache dir prevents DualXDA from loading a stale SVM
        # trained on a different-sized dataset.
        level_cache = os.path.join(cache_dir, f"exp{experiment}_level{abs_level_idx:02d}")
        os.makedirs(level_cache, exist_ok=True)

        for region in REGIONS:
            test_x, test_y = test_samples[region]
            print(f"\n  [{region.upper()}] Computing {method} scores ({len(test_x)} test samples)…")
            scores = compute_scores(method, model, train_ds, test_x, test_y, level_cache)
            # Aggregate: one mean value per metric, per region, per level
            per_sample = [compute_all(scores[i]) for i in range(scores.shape[0])]
            for metric in METRIC_NAMES:
                mean_val = float(np.mean([m[metric] for m in per_sample]))
                results["metrics"][region][metric].append(mean_val)
            print(f"    abs_entropy={results['metrics'][region]['abs_entropy'][-1]:.4f}  "
                  f"mean_abs={results['metrics'][region]['mean_abs'][-1]:.4f}")

        torch.save(results, out_path)
        print(f"\n  → Saved incremental results to {out_path}")

    print(f"\nFinished exp{experiment} / {method}  →  {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, required=True, choices=[1, 2],
                        help="1=dataset size sweep, 2=label noise sweep")
    parser.add_argument("--method", default="graddot",
                        choices=["graddot", "gradcos", "influence", "dualxda", "all"],
                        help="Attribution method (default: graddot; 'all' runs all four)")
    args    = parser.parse_args()
    methods = METHODS if args.method == "all" else [args.method]
    for m in methods:
        print(f"\n{'#'*60}\nMethod: {m}\n{'#'*60}")
        run_sweep(args.experiment, m)
