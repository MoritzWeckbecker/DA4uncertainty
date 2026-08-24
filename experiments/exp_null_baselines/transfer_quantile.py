"""
Cycle 5 -- Critique: Cycle 4's transfer failure (FMNIST->TwoMoons accuracy
0.062, below chance) used StandardScaler (matches mean/std per feature only).
If the per-feature marginal distributions have very different shapes across
domains (skew, heavy tails, different supports) even after mean/std
matching, a linear classifier fit on one domain's z-scores could map to
nonsensical regions of the other's -- a representation-mismatch problem, not
necessarily evidence the underlying relationship is domain-specific. This
cycle tests whether a within-domain RANK-based (quantile) transform, which
matches full marginal distributions rather than just the first two moments,
recovers any of the lost transfer accuracy. If it does, Cycle 4's "revise
Cycle 3, transfer doesn't generalize" conclusion needs softening. If it
doesn't, that's independent confirmation the failure is deeper than a scale
mismatch.

CPU only, no GPU, reuses already-extracted feature matrices.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from multiway_classifier import build_features, REGIONS

FMNIST_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
CIFAR_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")
TM_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp0_two_moons_clean", "transfer_features.pt")


def transfer(train_name, X_train, y_train, test_name, X_test, y_test, transform: str):
    if transform == "standard":
        s_train, s_test = StandardScaler(), StandardScaler()
    elif transform == "quantile_uniform":
        s_train = QuantileTransformer(output_distribution="uniform", n_quantiles=min(100, len(X_train)))
        s_test = QuantileTransformer(output_distribution="uniform", n_quantiles=min(100, len(X_test)))
    elif transform == "quantile_normal":
        s_train = QuantileTransformer(output_distribution="normal", n_quantiles=min(100, len(X_train)))
        s_test = QuantileTransformer(output_distribution="normal", n_quantiles=min(100, len(X_test)))
    else:
        raise ValueError(transform)

    Xtr = s_train.fit_transform(X_train)
    Xte = s_test.fit_transform(X_test)   # each domain transformed on its own distribution, same protocol as Cycle 4
    clf = LogisticRegression(max_iter=2000).fit(Xtr, y_train)
    pred = clf.predict(Xte)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    return acc, f1


def run():
    X_f, y_f, _ = build_features(FMNIST_DIR)
    X_c, y_c, _ = build_features(CIFAR_DIR)
    tm = torch.load(TM_PATH, map_location="cpu", weights_only=False)
    X_tm, y_tm = tm["X"], tm["y_idx"]

    pairs = [
        ("Fashion-MNIST", X_f, y_f, "Two Moons", X_tm, y_tm),
        ("CIFAR-10", X_c, y_c, "Two Moons", X_tm, y_tm),
        ("Fashion-MNIST", X_f, y_f, "CIFAR-10", X_c, y_c),
        ("CIFAR-10", X_c, y_c, "Fashion-MNIST", X_f, y_f),
    ]

    print(f"{'Train':<15} {'Test':<15} {'standard':>10} {'quantile-U':>12} {'quantile-N':>12}")
    print("-" * 70)
    results = {}
    for train_name, X_tr, y_tr, test_name, X_te, y_te in pairs:
        row = {}
        for transform in ["standard", "quantile_uniform", "quantile_normal"]:
            acc, f1 = transfer(train_name, X_tr, y_tr, test_name, X_te, y_te, transform)
            row[transform] = (acc, f1)
        results[(train_name, test_name)] = row
        print(f"{train_name:<15} {test_name:<15} "
              f"{row['standard'][0]:>10.3f} {row['quantile_uniform'][0]:>12.3f} {row['quantile_normal'][0]:>12.3f}")

    print(f"\n(chance level = 0.25 for all pairs; Cycle 4 reference: FMNIST->TwoMoons=0.062, CIFAR->TwoMoons=0.175,")
    print(f" Cycle 3 reference: FMNIST->CIFAR=0.805, CIFAR->FMNIST=0.715, all via 'standard')")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save(results, os.path.join(out_dir, "transfer_quantile.pt"))
    print(f"\nSaved -> {out_dir}/transfer_quantile.pt")


if __name__ == "__main__":
    run()
