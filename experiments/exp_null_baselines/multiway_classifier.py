"""
Cycle 2 -- Critique: every AUC number so far (this cycle and the prior
spot-check) is a binary one-vs-rest test. The project's actual research
question is a 4-way discrimination (noisy/sparse/clean/ood) or a 3-way
uncertainty-type discrimination (aleatoric/epistemic-sparse/epistemic-ood).
Binary AUCs don't tell us whether combining the best per-type detectors from
Cycle 1 -- DualXDA abs_entropy (aleatoric), GradDot pos_fraction or Influence
participation_ratio (sparse), DualXDA mean_abs or GradCos pos_fraction (ood)
-- actually solves the full multi-class problem, or whether they step on each
other once combined into one feature vector.

Experiment: build a small feature vector per test query from the Cycle-1
winners, train a multinomial classifier with 5-fold stratified CV (N=50/
region is small, so we report cross-validated macro-F1 and a confusion
matrix rather than a single train/test split), for both Fashion-MNIST and
CIFAR-10 independently. Also compares against each single best feature alone,
to see how much the combination actually buys over the single strongest
per-cycle-1 signal.

CPU only, no retraining -- reuses cached attribution tensors.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

from src.metrics import abs_entropy, pos_fraction, mean_abs, participation_ratio

REGIONS = ["noisy", "sparse", "clean", "ood"]


def load(results_dir, method):
    return torch.load(os.path.join(results_dir, f"attributions_{method}.pt"), map_location="cpu")


def per_sample(data, metric_fn):
    return {r: np.array([metric_fn(data[r][i]) for i in range(data[r].shape[0])]) for r in REGIONS}


def build_features(results_dir):
    dx = load(results_dir, "dualxda")
    gd = load(results_dir, "graddot")
    gc = load(results_dir, "gradcos")
    inf = load(results_dir, "influence")

    feats = {
        "dualxda_entropy": per_sample(dx, abs_entropy),
        "graddot_posfrac": per_sample(gd, pos_fraction),
        "dualxda_meanabs": per_sample(dx, mean_abs),
        "gradcos_posfrac": per_sample(gc, pos_fraction),
        "influence_pr": per_sample(inf, participation_ratio),
    }

    X, y = [], []
    for ri, region in enumerate(REGIONS):
        n = len(feats["dualxda_entropy"][region])
        for i in range(n):
            row = [feats[name][region][i] for name in feats]
            X.append(row)
            y.append(ri)
    return np.array(X), np.array(y), list(feats.keys())


def evaluate(name, X, y, feature_names):
    print(f"\n{'='*90}\n{name}\n{'='*90}")
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    # Full combined feature vector
    clf = LogisticRegression(max_iter=2000)
    y_pred = cross_val_predict(clf, Xs, y, cv=cv)
    acc = accuracy_score(y, y_pred)
    f1 = f1_score(y, y_pred, average="macro")
    cm = confusion_matrix(y, y_pred)
    print(f"Combined feature vector ({', '.join(feature_names)}):")
    print(f"  5-fold CV accuracy = {acc:.3f}   macro-F1 = {f1:.3f}")
    print(f"  Confusion matrix (rows=true, cols=pred) {REGIONS}:")
    for i, row in enumerate(cm):
        print(f"    {REGIONS[i]:<8} {row.tolist()}")

    # Each single feature alone, for comparison
    print(f"\nSingle-feature baselines (same CV protocol):")
    single_results = {}
    for j, fname in enumerate(feature_names):
        Xj = Xs[:, [j]]
        y_pred_j = cross_val_predict(clf, Xj, y, cv=cv)
        acc_j = accuracy_score(y, y_pred_j)
        f1_j = f1_score(y, y_pred_j, average="macro")
        single_results[fname] = (acc_j, f1_j)
        print(f"  {fname:<20} accuracy={acc_j:.3f}  macro-F1={f1_j:.3f}")

    return {"acc": acc, "f1": f1, "cm": cm.tolist(), "singles": single_results}


def run():
    fmnist_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
    cifar_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")

    results = {}
    for name, d in [("FASHION-MNIST", fmnist_dir), ("CIFAR-10", cifar_dir)]:
        X, y, feature_names = build_features(d)
        results[name] = evaluate(name, X, y, feature_names)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save(results, os.path.join(out_dir, "multiway_classifier.pt"))
    print(f"\nSaved -> {out_dir}/multiway_classifier.pt")
    print(f"\n(Chance-level baseline for 4-way balanced classification: accuracy=0.25, macro-F1=0.25)")


if __name__ == "__main__":
    run()
