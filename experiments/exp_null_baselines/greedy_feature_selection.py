"""
Cycle 7 -- Critique: the 5-feature set (Cycle 2) was hand-picked from Cycle 1's
one-vs-rest AUC winners, not selected to jointly maximize 4-way accuracy.
Cycle 3's ablation showed one of the 5 (influence_pr) contributes nothing,
and Cycle 6 showed the best *standalone* feature for a specific confusion
isn't necessarily the best *additional* feature. This suggests the 5-feature
set is neither obviously minimal nor obviously optimal. What does a greedy
forward search over the FULL candidate pool (4 methods x up to 8 metrics
each = ~28 features) actually pick, and how small can the feature set get
before accuracy drops materially?

Experiment: greedy forward selection (add the feature that most improves
5-fold CV accuracy, repeat) over all (method, metric) combinations, for both
Fashion-MNIST and CIFAR-10 independently. CPU only, no GPU.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

from src.metrics import compute_all

REGIONS = ["noisy", "sparse", "clean", "ood"]
METHODS = ["graddot", "gradcos", "influence", "dualxda"]


def load(results_dir, method):
    return torch.load(os.path.join(results_dir, f"attributions_{method}.pt"), map_location="cpu")


def build_all_candidate_features(results_dir):
    """Returns X (N, n_candidates), y (N,), names (list[str])."""
    per_method_metrics = {}
    for method in METHODS:
        data = load(results_dir, method)
        rows_by_region = {}
        for region in REGIONS:
            mat = data[region]
            rows_by_region[region] = [compute_all(mat[i]) for i in range(mat.shape[0])]
        per_method_metrics[method] = rows_by_region

    metric_names = list(per_method_metrics[METHODS[0]]["noisy"][0].keys())
    candidate_names = [f"{m}/{met}" for m in METHODS for met in metric_names]

    X, y = [], []
    for ri, region in enumerate(REGIONS):
        n = len(per_method_metrics[METHODS[0]][region])
        for i in range(n):
            row = []
            for m in METHODS:
                for met in metric_names:
                    row.append(per_method_metrics[m][region][i][met])
            X.append(row)
            y.append(ri)
    return np.array(X), np.array(y), candidate_names


def greedy_forward_selection(X, y, names, max_features=8):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    clf = LogisticRegression(max_iter=2000)
    Xs_full = StandardScaler().fit_transform(X)

    selected = []
    remaining = list(range(X.shape[1]))
    history = []
    best_acc = 0.0

    for step in range(max_features):
        best_j, best_step_acc = None, best_acc
        for j in remaining:
            cols = selected + [j]
            pred = cross_val_predict(clf, Xs_full[:, cols], y, cv=cv)
            acc = accuracy_score(y, pred)
            if acc > best_step_acc:
                best_step_acc, best_j = acc, j
        if best_j is None:
            print(f"  step {step+1}: no feature improves accuracy beyond {best_acc:.3f} -- stopping")
            break
        selected.append(best_j)
        remaining.remove(best_j)
        best_acc = best_step_acc
        history.append((names[best_j], best_acc))
        print(f"  step {step+1}: + {names[best_j]:<28} -> cumulative acc = {best_acc:.3f}")

    return selected, history


def run():
    fmnist_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
    cifar_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")

    results = {}
    for name, d in [("FASHION-MNIST", fmnist_dir), ("CIFAR-10", cifar_dir)]:
        print(f"\n{'='*90}\n{name} -- greedy forward feature selection (pool size shown below)\n{'='*90}")
        X, y, names = build_all_candidate_features(d)
        print(f"Candidate pool: {len(names)} features")
        selected, history = greedy_forward_selection(X, y, names, max_features=8)
        results[name] = {"selected_names": [names[j] for j in selected], "history": history}

    print(f"\n{'='*90}\nCOMPARISON: greedy-selected vs. Cycle 2's hand-picked 5-feature set\n{'='*90}")
    print("Cycle 2 hand-picked: dualxda/abs_entropy, graddot/pos_fraction, dualxda/mean_abs, "
          "gradcos/pos_fraction, influence/participation_ratio -> FMNIST acc=0.905, CIFAR acc=0.985")
    for name in results:
        best_hist = results[name]["history"]
        if best_hist:
            print(f"{name}: greedy best acc = {best_hist[-1][1]:.3f} using {len(best_hist)} features: "
                  f"{results[name]['selected_names']}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save(results, os.path.join(out_dir, "greedy_feature_selection.pt"))
    print(f"\nSaved -> {out_dir}/greedy_feature_selection.pt")


if __name__ == "__main__":
    run()
