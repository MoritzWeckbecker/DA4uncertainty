"""
Cycle 6 -- Critique: clean/noisy is the recurring confusion in every
confusion matrix so far (FMNIST-native: 8/50 clean misread as noisy;
Two-Moons-native: only 40/100 clean correct, mostly confused with noisy).
The 5-feature set from Cycle 2 was chosen by one-vs-rest AUC against "rest",
which is dominated by the two epistemic regions (sparse, ood) since they're
easier to separate -- none of the 5 features were chosen for clean-vs-noisy
discrimination specifically. Is there a 6th feature, from the full
compute_all() metric set across all 4 methods, that separates clean from
noisy well and would plug this specific gap?

Experiment: compute per-sample AUC for clean-vs-noisy ONLY (not vs-rest) for
every (method, metric) combination in compute_all(), rank them, then test
whether adding the best candidate to the existing 5-feature vector improves
FMNIST 4-way CV accuracy and specifically reduces clean/noisy confusion.

CPU only, reuses cached FMNIST tensors.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from src.metrics import compute_all
from multiway_classifier import build_features, REGIONS

FMNIST_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
METHODS = ["graddot", "gradcos", "influence", "dualxda"]


def load(method):
    return torch.load(os.path.join(FMNIST_DIR, f"attributions_{method}.pt"), map_location="cpu")


def run():
    print("=" * 90)
    print("Scanning all (method, metric) combinations for clean-vs-noisy AUC")
    print("=" * 90)

    candidates = []
    for method in METHODS:
        data = load(method)
        clean_mat, noisy_mat = data["clean"], data["noisy"]
        n_clean, n_noisy = clean_mat.shape[0], noisy_mat.shape[0]
        clean_metrics = [compute_all(clean_mat[i]) for i in range(n_clean)]
        noisy_metrics = [compute_all(noisy_mat[i]) for i in range(n_noisy)]
        metric_names = list(clean_metrics[0].keys())

        for m in metric_names:
            clean_vals = np.array([d[m] for d in clean_metrics])
            noisy_vals = np.array([d[m] for d in noisy_metrics])
            y = np.concatenate([np.ones(n_clean), np.zeros(n_noisy)])
            scores = np.concatenate([clean_vals, noisy_vals])
            auc = roc_auc_score(y, scores)
            auc_best_dir = max(auc, 1 - auc)   # direction-agnostic
            candidates.append((auc_best_dir, method, m, auc))

    candidates.sort(reverse=True)
    print(f"\nTop 10 (method, metric) by clean-vs-noisy AUC (direction-agnostic):")
    print(f"{'Method':<10} {'Metric':<22} {'AUC (best dir)':>15} {'raw AUC (clean=1)':>18}")
    for auc_bd, method, metric, auc_raw in candidates[:10]:
        print(f"{method:<10} {metric:<22} {auc_bd:>15.3f} {auc_raw:>18.3f}")

    best_auc_bd, best_method, best_metric, best_auc_raw = candidates[0]
    print(f"\nBest candidate: {best_method}/{best_metric}  AUC={best_auc_bd:.3f}")

    # Existing 5-feature baseline
    X5, y5, names5 = build_features(FMNIST_DIR)

    # Build the 6th feature across all 4 regions (not just clean/noisy) to append
    data_best = load(best_method)
    metric_fn_name = best_metric
    best_feature_per_region = {}
    for region in REGIONS:
        mat = data_best[region]
        vals = np.array([compute_all(mat[i])[metric_fn_name] for i in range(mat.shape[0])])
        best_feature_per_region[region] = vals

    X6_col = np.concatenate([best_feature_per_region[r] for r in REGIONS])
    X6 = np.concatenate([X5, X6_col[:, None]], axis=1)

    print(f"\n{'='*90}\nDoes adding {best_method}/{best_metric} to the 5-feature set help the 4-way task?\n{'='*90}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000)

    for label, X in [("5-feature (Cycle 2)", X5), (f"6-feature (+ {best_method}/{best_metric})", X6)]:
        Xs = StandardScaler().fit_transform(X)
        pred = cross_val_predict(clf, Xs, y5, cv=cv)
        acc = accuracy_score(y5, pred)
        f1 = f1_score(y5, pred, average="macro")
        cm = confusion_matrix(y5, pred, labels=list(range(len(REGIONS))))
        noisy_idx, clean_idx = REGIONS.index("noisy"), REGIONS.index("clean")
        clean_as_noisy = cm[clean_idx, noisy_idx]
        noisy_as_clean = cm[noisy_idx, clean_idx]
        print(f"\n{label}: accuracy={acc:.3f}  macro-F1={f1:.3f}  "
              f"clean->noisy errors={clean_as_noisy}  noisy->clean errors={noisy_as_clean}")
        for i, row in enumerate(cm):
            print(f"    {REGIONS[i]:<8} {row.tolist()}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save({"candidates": candidates[:20], "best": (best_method, best_metric, best_auc_bd)},
               os.path.join(out_dir, "clean_noisy_confusion.pt"))
    print(f"\nSaved -> {out_dir}/clean_noisy_confusion.pt")


if __name__ == "__main__":
    run()
