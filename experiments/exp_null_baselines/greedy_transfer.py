"""
Cycle 9 -- Critique: Cycle 7 found a 3-feature CIFAR-10 classifier
(gradcos/pos_fraction, dualxda/mean_abs, gradcos/top10_concentration) that
beats the original 5-feature hand-picked set (0.995 vs 0.985 accuracy) with
fewer features. Cycles 3-5 established that the *hand-picked* 5-feature
classifier transfers moderately between FMNIST and CIFAR-10 (71.5-80.5%) but
catastrophically fails on Two Moons. Does the smaller, better greedy-selected
CIFAR recipe transfer any differently -- better (less overfit, more
essential features) or the same?

Experiment: build the CIFAR-10 greedy 3-feature vector on FMNIST too (same
three method/metric pairs), fit on CIFAR-10, evaluate frozen on FMNIST (and
vice versa with the FMNIST greedy 8-feature set, for comparison). CPU only.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score

from src.metrics import compute_all

REGIONS = ["noisy", "sparse", "clean", "ood"]


def load(results_dir, method):
    return torch.load(os.path.join(results_dir, f"attributions_{method}.pt"), map_location="cpu")


def build_named_features(results_dir, feature_specs):
    """feature_specs: list of 'method/metric' strings."""
    cache = {}
    X = None
    y = []
    for ri, region in enumerate(REGIONS):
        pass
    cols = []
    for spec in feature_specs:
        method, metric = spec.split("/")
        if method not in cache:
            cache[method] = load(results_dir, method)
        data = cache[method]
        col = []
        for region in REGIONS:
            mat = data[region]
            col.extend([compute_all(mat[i])[metric] for i in range(mat.shape[0])])
        cols.append(col)
    X = np.array(cols).T
    y = np.concatenate([[ri] * load(results_dir, feature_specs[0].split("/")[0])[region].shape[0]
                         for ri, region in enumerate(REGIONS)])
    return X, y


def transfer(train_name, X_tr, y_tr, test_name, X_te, y_te):
    s_tr, s_te = StandardScaler(), StandardScaler()
    clf = LogisticRegression(max_iter=2000).fit(s_tr.fit_transform(X_tr), y_tr)
    pred = clf.predict(s_te.fit_transform(X_te))
    acc = accuracy_score(y_te, pred)
    f1 = f1_score(y_te, pred, average="macro")
    print(f"  {train_name} -> {test_name}: accuracy={acc:.3f}  macro-F1={f1:.3f}")
    return acc, f1


def run():
    fmnist_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
    cifar_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")

    cifar_greedy = ["gradcos/pos_fraction", "dualxda/mean_abs", "gradcos/top10_concentration"]
    fmnist_greedy = ["dualxda/mean_abs", "graddot/pos_fraction", "gradcos/participation_ratio",
                      "graddot/abs_entropy", "gradcos/mean_abs", "dualxda/participation_ratio",
                      "graddot/participation_ratio", "gradcos/var_attribution"]

    print("=" * 90)
    print("Transfer test: CIFAR-10's greedy 3-feature recipe")
    print("=" * 90)
    X_c3, y_c = build_named_features(cifar_dir, cifar_greedy)
    X_f3, y_f = build_named_features(fmnist_dir, cifar_greedy)
    transfer("CIFAR-10 (native)", X_c3, y_c, "CIFAR-10", X_c3, y_c)
    transfer("CIFAR-10", X_c3, y_c, "Fashion-MNIST", X_f3, y_f)
    transfer("Fashion-MNIST", X_f3, y_f, "CIFAR-10", X_c3, y_c)

    print("\n" + "=" * 90)
    print("Transfer test: Fashion-MNIST's greedy 8-feature recipe")
    print("=" * 90)
    X_f8, y_f8 = build_named_features(fmnist_dir, fmnist_greedy)
    X_c8, y_c8 = build_named_features(cifar_dir, fmnist_greedy)
    transfer("Fashion-MNIST", X_f8, y_f8, "CIFAR-10", X_c8, y_c8)
    transfer("CIFAR-10", X_c8, y_c8, "Fashion-MNIST", X_f8, y_f8)

    print(f"\nReference (Cycle 3, hand-picked 5-feature set): FMNIST->CIFAR=0.805, CIFAR->FMNIST=0.715")


if __name__ == "__main__":
    run()
