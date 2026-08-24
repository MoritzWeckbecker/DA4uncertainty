"""
Compute attribution scores for CIFAR-10 test samples using four methods:
  1. GradDot  (last-layer only — full-network is too slow for ResNet-18 + 50k train)
  2. GradCos  (last-layer cosine similarity — GradDot with L2-normalised gradients)
  3. Influence Functions via kronfluence
  4. DualXDA

Results saved to RESULTS_DIR/attributions_{method}.pt

Usage:
    uv run python experiments/exp1_cifar10/run_attribution.py [--method graddot|gradcos|influence|dualxda|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from config import (
    NUM_CLASSES, CKPT_PATH, RESULTS_DIR, CACHE_DIR, SEED, CLASSIFIER_LAYER,
    NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES,
)
from dataset import CIFAR10Regions, get_test_dataset

torch.manual_seed(SEED)
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TEST_PER_REGION = 50


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model():
    model         = resnet18(num_classes=NUM_CLASSES)
    model.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    ckpt          = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(DEVICE)
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']} (test acc {ckpt['test_acc']:.3f})")
    return model


def sample_test_indices(test_ds, region: str, n: int, rng) -> list[int]:
    region_map = {
        "noisy":  NOISY_CLASSES,
        "sparse": SPARSE_CLASSES,
        "clean":  CLEAN_CLASSES,
        "ood":    OOD_CLASSES,
    }
    classes    = set(region_map[region])
    candidates = [i for i, (_, y) in enumerate(test_ds) if int(y) in classes]
    chosen     = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return chosen.tolist()


# ── GradDot / GradCos (last-layer only) ──────────────────────────────────────

def _grad_attribution_scores(
    model,
    train_ds: CIFAR10Regions,
    test_inputs: torch.Tensor,
    test_labels: torch.Tensor,
    normalize: bool = False,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Last-layer gradient attribution.
    normalize=False → GradDot (inner product)
    normalize=True  → GradCos (cosine similarity ∈ [-1, 1])
    Full-network gradients are ~11M-dim for ResNet-18 and prohibitively slow;
    last-layer gradients are 512×10+10 = 5130-dim and a standard approximation.
    Returns (N_test, N_train).
    """
    criterion  = nn.CrossEntropyLoss()
    last_layer = model.fc
    params     = list(last_layer.parameters())

    def grad_flat(x, y):
        model.zero_grad()
        loss = criterion(model(x.unsqueeze(0).to(DEVICE)), y.unsqueeze(0).to(DEVICE))
        loss.backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        return g / (g.norm() + eps) if normalize else g

    test_grads = torch.stack([grad_flat(test_inputs[i], test_labels[i])
                               for i in range(len(test_inputs))])  # (N_test, D)

    scores = []
    loader = DataLoader(train_ds, batch_size=256, shuffle=False)
    for x_batch, y_batch in loader:
        batch_grads = torch.stack([grad_flat(x_batch[i], y_batch[i])
                                   for i in range(len(x_batch))])
        scores.append(test_grads @ batch_grads.T)
    return torch.cat(scores, dim=1).cpu()


def graddot_scores(model, train_ds, test_inputs, test_labels):
    return _grad_attribution_scores(model, train_ds, test_inputs, test_labels, normalize=False)


def gradcos_scores(model, train_ds, test_inputs, test_labels):
    return _grad_attribution_scores(model, train_ds, test_inputs, test_labels, normalize=True)


# ── Influence Functions ───────────────────────────────────────────────────────

def build_influence_analyzer(model, train_ds: CIFAR10Regions):
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments
    from kronfluence.task import Task

    criterion = nn.CrossEntropyLoss()

    class CIFAR10Task(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch
            return criterion(model(x), y)

        def compute_measurement(self, batch, model):
            x, y = batch
            return criterion(model(x), y)

    task     = CIFAR10Task()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(
        analysis_name="exp1_cifar10",
        model=prepared,
        task=task,
        output_dir=CACHE_DIR,
    )
    analyzer.fit_all_factors(
        factors_name="ekfac",
        dataset=train_ds,
        per_device_batch_size=128,
        factor_args=FactorArguments(strategy="ekfac"),
        overwrite_output_dir=False,
    )
    return analyzer


def influence_scores(analyzer, train_ds, test_inputs, test_labels, scores_name="pairwise"):
    from kronfluence.arguments import ScoreArguments
    from torch.utils.data import TensorDataset

    analyzer.compute_pairwise_scores(
        scores_name=scores_name,
        factors_name="ekfac",
        query_dataset=TensorDataset(test_inputs, test_labels),
        train_dataset=train_ds,
        per_device_query_batch_size=len(test_inputs),
        score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
        overwrite_output_dir=True,
    )
    return analyzer.load_pairwise_scores(scores_name)["all_modules"].cpu()


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(method: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng      = __import__("numpy").random.default_rng(SEED)
    model    = load_model()
    # Attribution always uses deterministic (no-augment) version of dataset
    train_ds = CIFAR10Regions(train=True, augment=False)
    test_ds  = get_test_dataset()

    results  = {"train_regions": train_ds.regions}

    analyzer  = None
    explainer = None
    if method == "influence":
        print("Fitting K-FAC factors (once)…")
        analyzer = build_influence_analyzer(model, train_ds)
    elif method == "dualxda":
        from dualxda import DualDA
        os.makedirs(CACHE_DIR, exist_ok=True)
        print("Training DualXDA SVM (once)…")
        explainer = DualDA(
            model=model, dataset=train_ds,
            classifier_layer=CLASSIFIER_LAYER,
            device=str(DEVICE), cache_dir=CACHE_DIR,
        )

    for region in ("noisy", "sparse", "clean", "ood"):
        idx = sample_test_indices(test_ds, region, N_TEST_PER_REGION, rng)
        x   = torch.stack([test_ds[i][0] for i in idx])
        y   = torch.tensor([test_ds[i][1] for i in idx])
        print(f"\n── {region.upper()} ({len(idx)} test samples) ──")

        if method == "graddot":
            s = graddot_scores(model, train_ds, x, y)
        elif method == "gradcos":
            s = gradcos_scores(model, train_ds, x, y)
        elif method == "influence":
            s = influence_scores(analyzer, train_ds, x, y, scores_name=f"pairwise_{region}")
        elif method == "dualxda":
            s = explainer.attribute(x.to(DEVICE), xpl_targets=y.to(DEVICE)).cpu()
        else:
            raise ValueError(method)

        results[region] = s
        print(f"Scores shape: {s.shape}  mean_abs={s.abs().mean():.4f}")

    out_path = os.path.join(RESULTS_DIR, f"attributions_{method}.pt")
    torch.save(results, out_path)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="all",
                        choices=["graddot", "gradcos", "influence", "dualxda", "all"])
    args    = parser.parse_args()
    methods = ["graddot", "gradcos", "influence", "dualxda"] if args.method == "all" else [args.method]
    for m in methods:
        print(f"\n{'='*60}\nRunning: {m}\n{'='*60}")
        run(m)
