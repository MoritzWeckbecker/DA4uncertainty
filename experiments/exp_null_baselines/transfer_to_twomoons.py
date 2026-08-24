"""
Cycle 4 -- apply the FMNIST-fitted and CIFAR-10-fitted 5-feature classifiers
(from Cycle 3) to the Two Moons clean-patch features extracted by
experiments/exp0_two_moons_clean/extract_features_transfer.py, plus fit a
Two-Moons-native classifier for reference. CPU only.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp_null_baselines"))
from multiway_classifier import build_features, REGIONS

FMNIST_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
CIFAR_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")
TM_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp0_two_moons_clean", "transfer_features.pt")


def fit_frozen(X_train, y_train):
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000).fit(scaler.transform(X_train), y_train)
    return scaler, clf


def run():
    X_f, y_f, names = build_features(FMNIST_DIR)
    X_c, y_c, _ = build_features(CIFAR_DIR)

    tm = torch.load(TM_PATH, map_location="cpu", weights_only=False)
    X_tm, y_tm = tm["X"], tm["y_idx"]
    print(f"Two Moons feature matrix: {X_tm.shape}, region order {tm['region_order']}")
    print(f"Zone->region mapping used: {tm['zone_to_region']}")

    scaler_tm = StandardScaler().fit(X_tm)
    X_tm_s = scaler_tm.transform(X_tm)

    print(f"\n{'='*90}\nTransfer: classifiers fit on FMNIST / CIFAR-10, frozen, evaluated on Two Moons\n{'='*90}")

    for train_name, X_train, y_train in [("Fashion-MNIST", X_f, y_f), ("CIFAR-10", X_c, y_c)]:
        scaler, clf = fit_frozen(X_train, y_train)
        pred = clf.predict(scaler_tm.transform(X_tm))   # note: use TM's own scaler for TM features... see below
        # Fairer: evaluate using the SAME transfer protocol as Cycle 3 -- each
        # dataset standardized on its own stats, frozen classifier applied to
        # the other's standardized features.
        pred = clf.predict(X_tm_s)
        acc = accuracy_score(y_tm, pred)
        f1 = f1_score(y_tm, pred, average="macro")
        cm = confusion_matrix(y_tm, pred, labels=list(range(len(REGIONS))))
        print(f"\n{train_name} -> Two Moons: accuracy={acc:.3f}  macro-F1={f1:.3f}")
        print(f"  Confusion matrix (rows=true zone-mapped-region, cols=pred) {REGIONS}:")
        for i, row in enumerate(cm):
            print(f"    {REGIONS[i]:<8} {row.tolist()}")

    print(f"\n{'='*90}\nReference: Two-Moons-native 5-fold CV (fit AND evaluated on Two Moons only)\n{'='*90}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000)
    pred = cross_val_predict(clf, X_tm_s, y_tm, cv=cv)
    acc = accuracy_score(y_tm, pred)
    f1 = f1_score(y_tm, pred, average="macro")
    cm = confusion_matrix(y_tm, pred, labels=list(range(len(REGIONS))))
    print(f"Two-Moons-native accuracy={acc:.3f}  macro-F1={f1:.3f}")
    for i, row in enumerate(cm):
        print(f"    {REGIONS[i]:<8} {row.tolist()}")

    print(f"\nReference (Cycle 2/3): FMNIST native CV=0.905, CIFAR-10 native CV=0.985, "
          f"FMNIST->CIFAR transfer=0.805, CIFAR->FMNIST transfer=0.715")


if __name__ == "__main__":
    run()
