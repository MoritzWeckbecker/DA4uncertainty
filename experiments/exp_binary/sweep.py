"""
Binary sub-class sweep experiment.

Two ablation sweeps per dataset (FMNIST, CIFAR):

  noise_sweep  : y=100%, x ∈ {0%, 10%, 20%, 30%, 40%, 50%}
                 Ablates label noise on sub-classes B and E.

  subset_sweep : x=0%, y ∈ {10%, 20%, …, 100%}
                 Ablates sub-class D size (F compensates to keep balance).

For each sweep level:
  1. Build BinarySubclassDataset (train split) for that level.
  2. Train binary classifier (MLP for FMNIST, ResNet-18 for CIFAR).
  3. Evaluate on a FIXED test set (sampled once, consistent across all levels).
  4. For each method in {graddot, gradcos, influence, dualxda}:
     a. Compute attribution matrix  (N_test, N_train=3000)
     b. Compute self-attribution    (N_test,)  [all methods except dualxda]
  5. Save tensors to results/exp_binary/{dataset}/{sweep}/level_{value}/:
       logits.pt               (N_test, 2)
       attr_{method}.pt        (N_test, N_train)
       self_attr_{method}.pt   (N_test,)

Fixed per-dataset metadata (written once):
  results/exp_binary/{dataset}/test_subclasses.pt   (N_test,) int 0-5

Usage:
    uv run python experiments/exp_binary/sweep.py --dataset fmnist --sweep noise
    uv run python experiments/exp_binary/sweep.py --dataset fmnist --sweep subset
    uv run python experiments/exp_binary/sweep.py --dataset cifar  --sweep noise
    uv run python experiments/exp_binary/sweep.py --dataset cifar  --sweep subset

Incremental saving: each level is saved immediately; interrupted runs can be
resumed by re-running the same command (existing level directories are skipped).
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

from config import (
    N, N_TEST_PER_SUBCLASS, NUM_BINARY_CLASSES, SEED,
    NOISE_RATES, SUBSET_FRACS, METHODS,
    FMNIST_HIDDEN_DIMS, FMNIST_NUM_EPOCHS, FMNIST_BATCH_SIZE,
    FMNIST_LR, FMNIST_WEIGHT_DECAY, FMNIST_CLASSIFIER_LAYER,
    CIFAR_NUM_EPOCHS, CIFAR_BATCH_SIZE, CIFAR_LR,
    CIFAR_MOMENTUM, CIFAR_WEIGHT_DECAY, CIFAR_CLASSIFIER_LAYER,
    RESULTS_DIR,
    CLASS1_SUBCLASSES, CLASS2_SUBCLASSES,
)
from dataset import BinarySubclassDataset
from src.models import MLP

torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Model construction
# ─────────────────────────────────────────────────────────────────────────────

def build_model(dataset_name: str):
    if dataset_name == "fmnist":
        return MLP(in_features=28 * 28,
                   hidden_dims=FMNIST_HIDDEN_DIMS,
                   num_classes=NUM_BINARY_CLASSES).to(DEVICE)
    else:
        model = resnet18(num_classes=NUM_BINARY_CLASSES)
        model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model.to(DEVICE)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train_model(dataset_name: str, train_ds) -> tuple:
    """Train a fresh binary classifier; return (model_at_best_acc, best_acc)."""

    # Build a deterministic (no-augment) eval dataset from the same raw source
    if dataset_name == "fmnist":
        test_ds = BinarySubclassDataset("fmnist", train=False)
    else:
        test_ds = BinarySubclassDataset("cifar", train=False)

    train_loader = DataLoader(train_ds,  batch_size=_batch_size(dataset_name),
                              shuffle=True,  num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,   batch_size=512,
                              shuffle=False, num_workers=4, pin_memory=True)

    model     = build_model(dataset_name)
    criterion = nn.CrossEntropyLoss()

    if dataset_name == "fmnist":
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=FMNIST_LR, weight_decay=FMNIST_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=FMNIST_NUM_EPOCHS)
        num_epochs = FMNIST_NUM_EPOCHS
    else:
        optimizer = torch.optim.SGD(model.parameters(),
                                    lr=CIFAR_LR, momentum=CIFAR_MOMENTUM,
                                    weight_decay=CIFAR_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[25, 40], gamma=0.1)
        num_epochs = CIFAR_NUM_EPOCHS

    best_acc, best_state = 0.0, None
    for epoch in range(1, num_epochs + 1):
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
        print(f"    epoch {epoch:3d}/{num_epochs}  acc={acc:.3f}{' *' if acc == best_acc else ''}")

    model.load_state_dict(best_state)
    model.eval()
    return model, best_acc


def _batch_size(dataset_name: str) -> int:
    return FMNIST_BATCH_SIZE if dataset_name == "fmnist" else CIFAR_BATCH_SIZE


# ─────────────────────────────────────────────────────────────────────────────
# Fixed test samples
# ─────────────────────────────────────────────────────────────────────────────

def get_fixed_test_samples(dataset_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample N_TEST_PER_SUBCLASS test images per sub-class (A-F), fixed seed.
    Returns:
      test_x          : (N_test, C, H, W)
      test_y_binary   : (N_test,)  binary labels 0/1
      test_subclasses : (N_test,)  int 0-5
    Cached to disk so the same samples are used across all sweep levels.
    """
    cache_dir  = os.path.join(RESULTS_DIR, dataset_name)
    cache_path = os.path.join(cache_dir, f"fixed_test_samples_seed{SEED}.pt")
    if os.path.exists(cache_path):
        d = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"  Loaded fixed test samples from cache ({len(d['test_y_binary'])} total).")
        return d["test_x"], d["test_y_binary"], d["test_subclasses"]

    os.makedirs(cache_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    test_ds_full = BinarySubclassDataset(dataset_name, train=False)

    xs, ys, scs = [], [], []
    all_subclasses = CLASS1_SUBCLASSES + CLASS2_SUBCLASSES  # [0,1,2,3,4,5]
    for sc in all_subclasses:
        sc_idx = (test_ds_full.subclass_labels == sc).nonzero(as_tuple=True)[0].numpy()
        chosen = rng.choice(sc_idx, size=min(N_TEST_PER_SUBCLASS, len(sc_idx)), replace=False)
        for i in chosen:
            x, y = test_ds_full[int(i)]
            xs.append(x)
            ys.append(int(y))
            scs.append(sc)

    test_x  = torch.stack(xs)
    test_y  = torch.tensor(ys,  dtype=torch.long)
    test_sc = torch.tensor(scs, dtype=torch.long)

    torch.save({"test_x": test_x, "test_y_binary": test_y, "test_subclasses": test_sc},
               cache_path)
    torch.save(test_sc, os.path.join(cache_dir, "test_subclasses.pt"))
    print(f"  Saved fixed test samples → {cache_path}  ({len(test_y)} total)")
    return test_x, test_y, test_sc


# ─────────────────────────────────────────────────────────────────────────────
# Attribution helpers
# ─────────────────────────────────────────────────────────────────────────────

def _last_layer(model, dataset_name: str):
    return model.classifier if dataset_name == "fmnist" else model.fc


def _grad_flat(model, x, y, params, criterion, normalize, eps=1e-10):
    model.zero_grad()
    criterion(model(x.unsqueeze(0).to(DEVICE)), y.unsqueeze(0).to(DEVICE)).backward()
    g = torch.cat([p.grad.detach().flatten() for p in params])
    return g / (g.norm() + eps) if normalize else g


def compute_grad_attribution(
    model, train_ds_noaug, test_x, test_y,
    normalize: bool, dataset_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      scores      : (N_test, N_train)  GradDot or GradCos
      self_scores : (N_test,)          ||g_test||^2  or  1.0
    """
    criterion = nn.CrossEntropyLoss()
    # FMNIST: all-layer gradients; CIFAR: last-layer only (efficiency)
    if dataset_name == "fmnist":
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = list(_last_layer(model, dataset_name).parameters())

    # Test gradients
    test_grads = torch.stack([
        _grad_flat(model, test_x[i], test_y[i], params, criterion, normalize)
        for i in range(len(test_x))
    ])   # (N_test, D)

    # Self-attribution: ||g||^2 (graddot) or 1.0 (gradcos)
    if normalize:
        self_scores = torch.ones(len(test_x))
    else:
        self_scores = (test_grads * test_grads).sum(dim=1).cpu()

    # Pairwise attribution vs training set
    scores = []
    for xb, yb in DataLoader(train_ds_noaug, batch_size=256 if dataset_name == "cifar" else 128,
                              shuffle=False):
        bg = torch.stack([
            _grad_flat(model, xb[i], yb[i], params, criterion, normalize)
            for i in range(len(xb))
        ])
        scores.append(test_grads @ bg.T)
    return torch.cat(scores, dim=1).cpu(), self_scores


def compute_influence_attribution(
    model, train_ds_noaug, test_x, test_y,
    cache_dir: str, dataset_name: str,
    pairwise_name: str = "pairwise",
    self_name: str = "self_test",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      scores      : (N_test, N_train)
      self_scores : (N_test,)
    Uses kronfluence ekfac.
    """
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments, ScoreArguments
    from kronfluence.task import Task

    criterion = nn.CrossEntropyLoss()

    class BinaryTask(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch; return criterion(model(x), y)
        def compute_measurement(self, batch, model):
            x, y = batch; return criterion(model(x), y)

    task     = BinaryTask()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(
        analysis_name=f"exp_binary",
        model=prepared,
        task=task,
        output_dir=cache_dir,
    )
    bs = 256 if dataset_name == "fmnist" else 128
    analyzer.fit_all_factors(
        factors_name="ekfac",
        dataset=train_ds_noaug,
        per_device_batch_size=bs,
        factor_args=FactorArguments(strategy="ekfac"),
        overwrite_output_dir=True,
    )

    # Pairwise scores: (N_test, N_train)
    analyzer.compute_pairwise_scores(
        scores_name=pairwise_name,
        factors_name="ekfac",
        query_dataset=TensorDataset(test_x, test_y),
        train_dataset=train_ds_noaug,
        per_device_query_batch_size=len(test_x),
        score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
        overwrite_output_dir=True,
    )
    scores = analyzer.load_pairwise_scores(pairwise_name)["all_modules"].cpu()

    # Self-scores for test samples: g_q^T H^{-1} g_q
    analyzer.compute_self_scores(
        scores_name=self_name,
        factors_name="ekfac",
        train_dataset=TensorDataset(test_x, test_y),
        per_device_train_batch_size=min(64, len(test_x)),
        score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
        overwrite_output_dir=True,
    )
    self_scores = analyzer.load_self_scores(self_name)["all_modules"].cpu().squeeze()

    return scores, self_scores


def compute_dualxda_attribution(
    model, train_ds_noaug, test_x, test_y,
    cache_dir: str, dataset_name: str,
) -> torch.Tensor:
    """
    Returns:
      scores : (N_test, N_train)  (no self-attribution for DualXDA)
    """
    from dualxda import DualDA
    classifier_layer = FMNIST_CLASSIFIER_LAYER if dataset_name == "fmnist" else CIFAR_CLASSIFIER_LAYER
    explainer = DualDA(
        model=model,
        dataset=train_ds_noaug,
        classifier_layer=classifier_layer,
        device=str(DEVICE),
        cache_dir=cache_dir,
    )
    return explainer.attribute(test_x.to(DEVICE), xpl_targets=test_y.to(DEVICE)).cpu()


def compute_logits(model, test_x: torch.Tensor) -> torch.Tensor:
    """Returns (N_test, 2) raw logits."""
    model.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(test_x), 256):
            chunks.append(model(test_x[i:i+256].to(DEVICE)).cpu())
    return torch.cat(chunks, dim=0)


# ─────────────────────────────────────────────────────────────────────────────
# No-augment dataset for attribution (CIFAR needs augment=False)
# ─────────────────────────────────────────────────────────────────────────────

def build_train_ds_noaug(dataset_name: str, noise_rate: float, subset_frac: float) -> BinarySubclassDataset:
    """Build training dataset without augmentation (for attribution)."""
    return BinarySubclassDataset(
        dataset_name, n=N, noise_rate=noise_rate,
        subset_frac=subset_frac, train=True, seed=SEED,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_sweep(dataset_name: str, sweep_type: str):
    assert dataset_name in ("fmnist", "cifar")
    assert sweep_type in ("noise", "subset")

    out_base  = os.path.join(RESULTS_DIR, dataset_name, f"{sweep_type}_sweep", str(SEED))
    os.makedirs(out_base, exist_ok=True)

    # Fixed test samples (identical across all levels)
    print(f"\n{'='*60}")
    print(f"Getting fixed test samples for {dataset_name}…")
    test_x, test_y, test_sc = get_fixed_test_samples(dataset_name)
    print(f"  Test set: {test_x.shape}  binary labels: {test_y.unique().tolist()}")

    # Sweep configuration
    if sweep_type == "noise":
        levels      = NOISE_RATES
        fixed_frac  = 1.0
        level_key   = "noise_rate"
    else:
        levels      = SUBSET_FRACS
        fixed_noise = 0.0
        level_key   = "subset_frac"

    for level in levels:
        noise_rate  = level if sweep_type == "noise" else 0.0
        subset_frac = 1.0  if sweep_type == "noise" else level

        level_str = f"{level:.2f}"
        level_dir = os.path.join(out_base, f"level_{level_str}")

        # Skip if all outputs already exist
        expected = ["logits.pt"] + [f"attr_{m}.pt" for m in METHODS]
        if all(os.path.exists(os.path.join(level_dir, f)) for f in expected):
            print(f"\n[SKIP] {sweep_type} level={level_str} already complete.")
            continue

        os.makedirs(level_dir, exist_ok=True)
        cache_dir = os.path.join(level_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"Dataset={dataset_name}  sweep={sweep_type}  {level_key}={level_str}")
        print(f"{'='*60}")

        # ── 1. Build training datasets ────────────────────────────────────────
        train_ds_aug    = BinarySubclassDataset(
            dataset_name, n=N, noise_rate=noise_rate,
            subset_frac=subset_frac, train=True, seed=SEED,
        )
        train_ds_noaug  = build_train_ds_noaug(dataset_name, noise_rate, subset_frac)
        train_ds_aug.summary()

        # ── 2. Train model ────────────────────────────────────────────────────
        print(f"\nTraining {dataset_name} model…")
        model, test_acc = train_model(dataset_name, train_ds_aug)
        print(f"  Best test acc: {test_acc:.4f}")

        # ── 3. Logits ─────────────────────────────────────────────────────────
        logits = compute_logits(model, test_x)
        torch.save(logits, os.path.join(level_dir, "logits.pt"))
        print(f"  logits saved  shape={logits.shape}")

        # ── 4. Attributions ───────────────────────────────────────────────────
        for method in METHODS:
            attr_path      = os.path.join(level_dir, f"attr_{method}.pt")
            self_attr_path = os.path.join(level_dir, f"self_attr_{method}.pt")

            if os.path.exists(attr_path) and (method == "dualxda" or os.path.exists(self_attr_path)):
                print(f"  [SKIP] {method} already done.")
                continue

            print(f"\n  [{method.upper()}] N_train={len(train_ds_noaug)}  N_test={len(test_x)}")

            if method in ("graddot", "gradcos"):
                normalize = (method == "gradcos")
                scores, self_sc = compute_grad_attribution(
                    model, train_ds_noaug, test_x, test_y, normalize, dataset_name)
                torch.save(scores,  attr_path)
                torch.save(self_sc, self_attr_path)
                print(f"    scores {scores.shape}  self_scores {self_sc.shape}")

            elif method == "influence":
                scores, self_sc = compute_influence_attribution(
                    model, train_ds_noaug, test_x, test_y,
                    cache_dir, dataset_name,
                    pairwise_name=f"pairwise_{dataset_name}_{sweep_type}_{level_str}",
                    self_name=f"self_{dataset_name}_{sweep_type}_{level_str}",
                )
                torch.save(scores,  attr_path)
                torch.save(self_sc, self_attr_path)
                print(f"    scores {scores.shape}  self_scores {self_sc.shape}")

            elif method == "dualxda":
                scores = compute_dualxda_attribution(
                    model, train_ds_noaug, test_x, test_y,
                    cache_dir, dataset_name,
                )
                torch.save(scores, attr_path)
                print(f"    scores {scores.shape}  (no self-attr for dualxda)")

        print(f"\n  → Level complete: {level_dir}")

    print(f"\nFinished {dataset_name} {sweep_type} sweep  →  {out_base}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["fmnist", "cifar"],
                        help="Dataset to use")
    parser.add_argument("--sweep", required=True, choices=["noise", "subset"],
                        help="noise = ablate label noise (y=100% fixed); "
                             "subset = ablate D-subclass size (x=0% fixed)")
    parser.add_argument("--method", default="all",
                        choices=["graddot", "gradcos", "influence", "dualxda", "all"],
                        help="Run only a specific method (default: all)")
    args = parser.parse_args()

    import argparse
    if args.method != "all":
        # Temporarily override METHODS for a single-method run
        import config as _cfg
        _cfg.METHODS = [args.method]
        from config import METHODS

    run_sweep(args.dataset, args.sweep)
