"""
Cycle 1 -- Critique: the AUC spot-checks so far (entropy_graddot=0.761 vs
entropy_dualxda=0.957; PR(Influence) sparse-vs-rest=0.689 vs sparse-vs-noisy
=0.998) were single examples. Two open questions:
  (a) Does the DualXDA-entropy > GradDot-entropy AUC gap generalize to a
      second dataset (CIFAR-10), or is it a Fashion-MNIST/MLP artifact?
  (b) How does discrimination look across ALL methods x ALL metrics x ALL
      pairwise region contrasts, not just the handful spot-checked?

Builds a full AUC matrix (method x metric x region-vs-rest) for both
Fashion-MNIST and CIFAR-10 from the already-cached attribution tensors.
CPU only, no retraining.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from src.metrics import abs_entropy, pos_fraction, mean_abs, participation_ratio, topk_concentration

METHODS = ["graddot", "gradcos", "influence", "dualxda"]
REGIONS = ["noisy", "sparse", "clean", "ood"]
METRICS = {
    "abs_entropy": abs_entropy,
    "pos_fraction": pos_fraction,
    "mean_abs": mean_abs,
    "participation_ratio": participation_ratio,
    "top100_concentration": lambda s: topk_concentration(s, 100),
}
# Hypothesis direction: does the metric's *hypothesized* signal region show
# HIGH or LOW values relative to the rest? (drives AUC sign convention)
HYPOTHESIS_DIRECTION = {
    ("abs_entropy", "noisy"): "high",
    ("mean_abs", "sparse"): "low",       # per Round 1/2: epistemic-sparse -> low scale
    ("mean_abs", "ood"): "low",          # epistemic-OOD -> lowest scale
    ("participation_ratio", "sparse"): "low",
    ("participation_ratio", "ood"): "low",
    ("top100_concentration", "sparse"): "high",
    ("top100_concentration", "ood"): "high",
    ("pos_fraction", "sparse"): "low",
    ("pos_fraction", "ood"): "low",
}


def load(results_dir, method):
    path = os.path.join(results_dir, f"attributions_{method}.pt")
    return torch.load(path, map_location="cpu")


def per_sample(data, metric_fn):
    return {r: np.array([metric_fn(data[r][i]) for i in range(data[r].shape[0])]) for r in REGIONS}


def auc_vs_rest(values_by_region, region, higher_is_positive):
    pos = values_by_region[region]
    neg = np.concatenate([values_by_region[r] for r in REGIONS if r != region])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = np.concatenate([pos, neg])
    if not higher_is_positive:
        scores = -scores
    return roc_auc_score(y, scores)


def run_dataset(name, results_dir):
    print(f"\n{'='*100}\n{name}\n{'='*100}")
    header = f"{'Method':<10} {'Metric':<22} {'Region':<8} {'direction':<10} {'AUC':>6}"
    print(header)
    print("-" * len(header))

    table = {}
    for method in METHODS:
        data = load(results_dir, method)
        for metric_name, metric_fn in METRICS.items():
            values = per_sample(data, metric_fn)
            for region in REGIONS:
                key = (metric_name, region)
                if key not in HYPOTHESIS_DIRECTION:
                    continue
                direction = HYPOTHESIS_DIRECTION[key]
                higher_is_positive = (direction == "high")
                auc = auc_vs_rest(values, region, higher_is_positive)
                table[(method, metric_name, region)] = auc
                flag = "  <-- weak" if auc < 0.65 else ("  <-- strong" if auc > 0.9 else "")
                print(f"{method:<10} {metric_name:<22} {region:<8} {direction:<10} {auc:>6.3f}{flag}")

    return table


def run():
    fmnist_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
    cifar_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_cifar10")

    fmnist_table = run_dataset("FASHION-MNIST", fmnist_dir)
    cifar_table = run_dataset("CIFAR-10", cifar_dir)

    print(f"\n{'='*100}\nCROSS-DATASET COMPARISON (AUC on FMNIST vs CIFAR-10, same method/metric/region)\n{'='*100}")
    header = f"{'Method':<10} {'Metric':<22} {'Region':<8} {'FMNIST':>8} {'CIFAR10':>8} {'|delta|':>8}"
    print(header)
    print("-" * len(header))
    deltas = []
    for key in fmnist_table:
        if key in cifar_table:
            f_auc, c_auc = fmnist_table[key], cifar_table[key]
            delta = abs(f_auc - c_auc)
            deltas.append((delta, key, f_auc, c_auc))
    deltas.sort(reverse=True)
    for delta, (method, metric, region), f_auc, c_auc in deltas:
        print(f"{method:<10} {metric:<22} {region:<8} {f_auc:>8.3f} {c_auc:>8.3f} {delta:>8.3f}")

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save({"fmnist": fmnist_table, "cifar10": cifar_table}, os.path.join(out_dir, "auc_matrix.pt"))
    print(f"\nSaved -> {out_dir}/auc_matrix.pt")


if __name__ == "__main__":
    run()
