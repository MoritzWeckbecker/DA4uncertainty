"""
Cycle 3 -- Critique: Cycle 2's 90.5%/98.5% combined-classifier result raises
two questions it didn't answer. (a) Is the 5-feature combination genuinely
using all 5 features, or is performance carried by 1-2 dominant ones with the
rest along for the ride? (b) Does the *fitted classifier* (not just the
recipe of which raw metrics to compute) transfer across datasets, or does
each dataset need its own refit -- i.e. is this a real cross-architecture
uncertainty signature or a per-dataset curve fit?

Experiment 1 (ablation): leave-one-feature-out, refit + 5-fold CV, for both
datasets -- how much does accuracy drop when each feature is removed?

Experiment 2 (transfer): fit the classifier's weights on Fashion-MNIST
(features standardized using FMNIST's own mean/std), then evaluate frozen on
CIFAR-10 features (standardized using CIFAR's own mean/std, since the raw
attribution scales are architecture-specific and not directly comparable --
this tests whether the *relative* feature relationships the classifier
learned generalize, which is the fairest transfer test available without
finding a shared feature scale). And the reverse direction (CIFAR -> FMNIST).

CPU only, no GPU needed -- reuses cached tensors and Cycle 2's feature
extraction code.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from multiway_classifier import build_features, REGIONS

FMNIST_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
CIFAR_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")


def ablation(name, X, y, feature_names):
    print(f"\n--- Leave-one-feature-out ablation: {name} ---")
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000)

    full_pred = cross_val_predict(clf, Xs, y, cv=cv)
    full_acc = accuracy_score(y, full_pred)
    print(f"  Full 5-feature accuracy: {full_acc:.3f}")

    drops = {}
    for j, fname in enumerate(feature_names):
        keep = [k for k in range(len(feature_names)) if k != j]
        Xj = Xs[:, keep]
        pred = cross_val_predict(clf, Xj, y, cv=cv)
        acc = accuracy_score(y, pred)
        drop = full_acc - acc
        drops[fname] = (acc, drop)
        marker = " <-- load-bearing" if drop > 0.03 else ""
        print(f"  drop {fname:<22} -> acc={acc:.3f}  (Δ={drop:+.3f}){marker}")
    return full_acc, drops


def transfer_test(train_name, X_train, y_train, test_name, X_test, y_test):
    print(f"\n--- Transfer: fit on {train_name}, evaluate frozen on {test_name} ---")
    scaler_train = StandardScaler().fit(X_train)
    scaler_test = StandardScaler().fit(X_test)   # each dataset standardized on its own stats
    Xtr = scaler_train.transform(X_train)
    Xte = scaler_test.transform(X_test)

    clf = LogisticRegression(max_iter=2000).fit(Xtr, y_train)
    pred = clf.predict(Xte)
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    print(f"  {train_name} -> {test_name}: accuracy={acc:.3f}  macro-F1={f1:.3f}")
    return acc, f1


def run():
    X_f, y_f, names_f = build_features(FMNIST_DIR)
    X_c, y_c, names_c = build_features(CIFAR_DIR)
    assert names_f == names_c

    print("=" * 90)
    print("EXPERIMENT 1: Leave-one-feature-out ablation")
    print("=" * 90)
    fmnist_ablation = ablation("Fashion-MNIST", X_f, y_f, names_f)
    cifar_ablation = ablation("CIFAR-10", X_c, y_c, names_c)

    print("\n" + "=" * 90)
    print("EXPERIMENT 2: Cross-dataset transfer (fit weights on one dataset, freeze, test on the other)")
    print("=" * 90)
    fc_acc, fc_f1 = transfer_test("Fashion-MNIST", X_f, y_f, "CIFAR-10", X_c, y_c)
    cf_acc, cf_f1 = transfer_test("CIFAR-10", X_c, y_c, "Fashion-MNIST", X_f, y_f)

    print(f"\nReference: within-dataset 5-fold CV accuracy was 0.905 (FMNIST), 0.985 (CIFAR-10) [Cycle 2]")
    print(f"Cross-dataset transfer:  FMNIST->CIFAR10 = {fc_acc:.3f}   CIFAR10->FMNIST = {cf_acc:.3f}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save({
        "fmnist_ablation": fmnist_ablation, "cifar_ablation": cifar_ablation,
        "transfer_fmnist_to_cifar": (fc_acc, fc_f1), "transfer_cifar_to_fmnist": (cf_acc, cf_f1),
    }, os.path.join(out_dir, "multiway_ablation_transfer.pt"))
    print(f"\nSaved -> {out_dir}/multiway_ablation_transfer.pt")


if __name__ == "__main__":
    run()
