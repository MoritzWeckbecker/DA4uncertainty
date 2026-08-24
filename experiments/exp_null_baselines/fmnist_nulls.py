"""
Experiment B — Fashion-MNIST null baselines (no training-data attribution).

Uses the exact same seeded test-sample selection as exp1_fmnist/run_attribution.py
(same RNG, same N_TEST_PER_REGION=50) so results are directly comparable to the
GradDot/GradCos/Influence/DualXDA mean_abs tables in results.md.

Computes per test sample, per region (noisy/sparse/clean/ood):
  1. grad_norm    : ||grad_x L(f(x), y)||             (test-side only)
  2. knn1_feat     : distance to nearest train point in penultimate-feature space
  3. knn5_feat     : mean distance to 5 nearest train points, feature space
  4. mahalanobis   : Mahalanobis distance to nearest class-conditional train Gaussian
  5. max_softmax   : 1 - max softmax probability        (standard OOD baseline)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp1_fmnist"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.neighbors import NearestNeighbors

from config import HIDDEN_DIMS, NUM_CLASSES, CKPT_PATH, SEED
from dataset import FMNISTRegions, get_test_dataset
from src.models import MLP

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TEST_PER_REGION = 50
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "fmnist")
os.makedirs(OUT_DIR, exist_ok=True)
REGIONS = ["noisy", "sparse", "clean", "ood"]


def load_model():
    model = MLP(in_features=28*28, hidden_dims=HIDDEN_DIMS, num_classes=NUM_CLASSES).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def sample_test_indices(test_ds, region, n, rng):
    from config import NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES
    region_map = {"noisy": NOISY_CLASSES, "sparse": SPARSE_CLASSES, "clean": CLEAN_CLASSES, "ood": OOD_CLASSES}
    classes = set(region_map[region])
    candidates = [i for i, (_, y) in enumerate(test_ds) if int(y) in classes]
    chosen = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return chosen.tolist()


def grad_norm_batch(model, x, y):
    crit = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    norms = torch.zeros(len(x))
    for i in range(len(x)):
        model.zero_grad()
        loss = crit(model(x[i:i+1].to(DEVICE)), y[i:i+1].to(DEVICE))
        loss.backward()
        g = torch.cat([p.grad.detach().flatten() for p in params])
        norms[i] = g.norm().item()
    return norms.numpy()


def run():
    rng = np.random.default_rng(SEED)
    model = load_model()
    train_ds = FMNISTRegions(train=True)
    test_ds = get_test_dataset()

    # Training features + labels for kNN / Mahalanobis
    print("Extracting training-set penultimate features...")
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=512, shuffle=False)
    train_feats, train_labels = [], []
    with torch.no_grad():
        for xb, yb in train_loader:
            train_feats.append(model.features(xb.to(DEVICE)).cpu())
            train_labels.append(yb)
    train_feats = torch.cat(train_feats).numpy()
    train_labels = torch.cat(train_labels).numpy()

    classes = np.unique(train_labels)
    means = {c: train_feats[train_labels == c].mean(axis=0) for c in classes}
    centered = np.concatenate([train_feats[train_labels == c] - means[c] for c in classes], axis=0)
    cov = np.cov(centered, rowvar=False)
    cov_inv = np.linalg.pinv(cov + 1e-4 * np.eye(cov.shape[0]))

    nn1 = NearestNeighbors(n_neighbors=1).fit(train_feats)
    nn5 = NearestNeighbors(n_neighbors=5).fit(train_feats)

    results = {r: {} for r in REGIONS}
    print(f"\n{'Region':<8} {'grad_norm':>12} {'knn1_feat':>12} {'knn5_feat':>12} {'mahalanobis':>14} {'max_softmax':>12}")
    print("-" * 75)

    for region in REGIONS:
        idx = sample_test_indices(test_ds, region, N_TEST_PER_REGION, rng)
        x = torch.stack([test_ds[i][0] for i in idx])
        y = torch.tensor([test_ds[i][1] for i in idx])

        gnorm = grad_norm_batch(model, x, y)

        with torch.no_grad():
            feats = model.features(x.to(DEVICE)).cpu().numpy()
            logits = model(x.to(DEVICE))
            probs = F.softmax(logits, dim=-1).cpu().numpy()

        d1, _ = nn1.kneighbors(feats)
        knn1 = d1[:, 0]
        d5, _ = nn5.kneighbors(feats)
        knn5 = d5.mean(axis=1)

        maha = np.full(len(feats), np.inf)
        for c in classes:
            diff = feats - means[c]
            d = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
            maha = np.minimum(maha, d)
        maha = np.sqrt(np.maximum(maha, 0))

        max_sm = 1.0 - probs.max(axis=1)

        results[region] = {
            "grad_norm": gnorm, "knn1_feat": knn1, "knn5_feat": knn5,
            "mahalanobis": maha, "max_softmax": max_sm,
        }
        print(f"{region:<8} {gnorm.mean():>12.4f} {knn1.mean():>12.4f} {knn5.mean():>12.4f} "
              f"{maha.mean():>14.4f} {max_sm.mean():>12.4f}")

    torch.save(results, os.path.join(OUT_DIR, "region_nulls.pt"))
    print(f"\nSaved -> {OUT_DIR}/region_nulls.pt")

    print("\nReference mean_abs orderings (from results.md):")
    print("  GradDot    : OOD(7.16) > noisy(5.64) > sparse(3.82) > clean(3.29)  [OOD highest, wrong per hypothesis]")
    print("  GradCos    : noisy(0.114) ~ clean(0.118) > sparse(0.081) > OOD(0.052)  [OOD lowest, correct]")
    print("  Influence  : OOD(682) > noisy(534) > sparse(437) > clean(296)  [OOD highest, wrong per hypothesis]")
    print("  DualXDA    : noisy(9.82) > clean(6.48) > sparse(3.77) > OOD(2.19)  [OOD lowest, correct]")


if __name__ == "__main__":
    run()
