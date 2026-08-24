"""
Compute attribution scores for Fashion-MNIST test samples using three methods:
  1. GradDot          — inner product of per-sample gradients
  2. Influence Funcs  — via kronfluence (K-FAC approximation)
  3. DualXDA          — dual SVM on penultimate features

For each method, for each region (noisy / sparse / clean), we sample
N_TEST_SAMPLES test samples and compute the full attribution vector over the
training set.  Results are saved to RESULTS_DIR/attributions_{method}.pt as:

  {
    "noisy":  Tensor (N_TEST, N_TRAIN),
    "sparse": Tensor (N_TEST, N_TRAIN),
    "clean":  Tensor (N_TEST, N_TRAIN),
    "train_regions": list[str],         # region label of each training sample
  }

Usage:
    uv run python experiments/exp1_fmnist/run_attribution.py [--method graddot|influence|dualxda|all]
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from config import (
    HIDDEN_DIMS, NUM_CLASSES, CKPT_PATH, RESULTS_DIR, CACHE_DIR, SEED,
    FMNIST_CLASS_NAMES, OOD_CLASSES,
)
from dataset import FMNISTRegions, get_test_dataset
from src.models import MLP

torch.manual_seed(SEED)
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TEST_PER_REGION = 50   # test samples per region to attribute


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model() -> MLP:
    model = MLP(in_features=28*28, hidden_dims=HIDDEN_DIMS, num_classes=NUM_CLASSES).to(DEVICE)
    ckpt  = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded model from epoch {ckpt['epoch']} (test acc {ckpt['test_acc']:.3f})")
    return model


def sample_test_indices(test_ds, region: str, n: int, rng) -> list[int]:
    """
    Sample n indices from the *clean* test set whose original class falls in the
    given region.  The test set is unmodified, so we use original labels.
    """
    from config import NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES
    region_map = {"noisy": NOISY_CLASSES, "sparse": SPARSE_CLASSES, "clean": CLEAN_CLASSES, "ood": OOD_CLASSES}
    classes = set(region_map[region])
    candidates = [i for i, (_, y) in enumerate(test_ds) if int(y) in classes]
    chosen = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return chosen.tolist()


# ── GradDot / GradCos ─────────────────────────────────────────────────────────

def _grad_attribution_scores(
    model: MLP,
    train_ds: FMNISTRegions,
    test_inputs: torch.Tensor,
    test_labels: torch.Tensor,
    normalize: bool = False,
    eps: float = 1e-10,
) -> torch.Tensor:
    """
    Compute per-sample gradient dot products (normalize=False) or cosine
    similarities (normalize=True) between each test sample and every training
    sample.  Returns (N_test, N_train).
    """
    criterion = nn.CrossEntropyLoss()
    params    = [p for p in model.parameters() if p.requires_grad]

    def grad_flat(x, y):
        model.zero_grad()
        loss = criterion(model(x.unsqueeze(0).to(DEVICE)), y.unsqueeze(0).to(DEVICE))
        loss.backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        return g / (g.norm() + eps) if normalize else g

    test_grads = torch.stack([grad_flat(test_inputs[i], test_labels[i])
                               for i in range(len(test_inputs))])   # (N_test, D)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=False)
    scores = []
    for x_batch, y_batch in train_loader:
        batch_grads = torch.stack([grad_flat(x_batch[i], y_batch[i])
                                   for i in range(len(x_batch))])   # (B, D)
        scores.append(test_grads @ batch_grads.T)                   # (N_test, B)
    return torch.cat(scores, dim=1).cpu()                           # (N_test, N_train)


def graddot_scores(model, train_ds, test_inputs, test_labels):
    """Gradient dot product attribution. Returns (N_test, N_train)."""
    return _grad_attribution_scores(model, train_ds, test_inputs, test_labels, normalize=False)


def gradcos_scores(model, train_ds, test_inputs, test_labels):
    """Gradient cosine similarity attribution ∈ [-1,1]. Returns (N_test, N_train)."""
    return _grad_attribution_scores(model, train_ds, test_inputs, test_labels, normalize=True)


# ── Influence Functions (kronfluence) ─────────────────────────────────────────

def build_influence_analyzer(model: MLP, train_ds: FMNISTRegions):
    """
    Prepare the kronfluence Analyzer and fit K-FAC factors once over the
    training set.  Returns the analyzer ready for pairwise score queries.
    """
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import FactorArguments
    from kronfluence.task import Task

    criterion = nn.CrossEntropyLoss()

    class FMNISTTask(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch
            return criterion(model(x), y)

        def compute_measurement(self, batch, model):
            x, y = batch
            return criterion(model(x), y)

    task     = FMNISTTask()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(
        analysis_name="exp1_fmnist",
        model=prepared,
        task=task,
        output_dir=CACHE_DIR,
    )

    analyzer.fit_all_factors(
        factors_name="ekfac",
        dataset=train_ds,
        per_device_batch_size=256,
        factor_args=FactorArguments(strategy="ekfac"),
        overwrite_output_dir=False,
    )
    return analyzer


def influence_scores(
    analyzer,
    train_ds: FMNISTRegions,
    test_inputs: torch.Tensor,
    test_labels: torch.Tensor,
    scores_name: str = "pairwise",
) -> torch.Tensor:
    """
    Compute pairwise influence scores for a batch of test samples.
    Returns (N_test, N_train).
    """
    from kronfluence.arguments import ScoreArguments
    from torch.utils.data import TensorDataset

    test_ds_tmp = TensorDataset(test_inputs, test_labels)
    analyzer.compute_pairwise_scores(
        scores_name=scores_name,
        factors_name="ekfac",
        query_dataset=test_ds_tmp,
        train_dataset=train_ds,
        per_device_query_batch_size=len(test_inputs),
        score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32),
        overwrite_output_dir=True,
    )
    scores = analyzer.load_pairwise_scores(scores_name)
    return scores["all_modules"].cpu()   # (N_test, N_train)


# ── DualXDA ───────────────────────────────────────────────────────────────────

def dualxda_scores(
    model: MLP,
    train_ds: FMNISTRegions,
    test_inputs: torch.Tensor,
    test_labels: torch.Tensor,
) -> torch.Tensor:
    """
    Compute attribution scores using DualXDA.
    Returns (N_test, N_train).
    """
    from dualxda import DualDA

    os.makedirs(CACHE_DIR, exist_ok=True)
    explainer = DualDA(
        model=model,
        dataset=train_ds,
        classifier_layer="classifier",
        device=str(DEVICE),
        cache_dir=CACHE_DIR,
    )

    scores = explainer.attribute(
        test_inputs.to(DEVICE),
        xpl_targets=test_labels.to(DEVICE),
    )
    return scores.cpu()   # (N_test, N_train)


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(method: str):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rng      = __import__("numpy").random.default_rng(SEED)
    model    = load_model()
    train_ds = FMNISTRegions(train=True)
    test_ds  = get_test_dataset()

    results  = {"train_regions": train_ds.regions}

    # Build expensive state once (outside the region loop)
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
            classifier_layer="classifier",
            device=str(DEVICE), cache_dir=CACHE_DIR,
        )

    for region in ("noisy", "sparse", "clean", "ood"):
        idx   = sample_test_indices(test_ds, region, N_TEST_PER_REGION, rng)
        x     = torch.stack([test_ds[i][0] for i in idx])
        y     = torch.tensor([test_ds[i][1] for i in idx])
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
    args = parser.parse_args()

    methods = ["graddot", "gradcos", "influence", "dualxda"] if args.method == "all" else [args.method]
    for m in methods:
        print(f"\n{'='*60}\nRunning: {m}\n{'='*60}")
        run(m)
