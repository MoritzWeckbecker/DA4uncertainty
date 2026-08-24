"""
Extension A — Top-k concentration / participation ratio, all 4 methods x 4 regions.

Scale-free tests of the original "sparse support" hypothesis (epistemic-sparse
queries lean on a handful of training points) that don't suffer from the
||g(x)||-driven mean_abs confound documented in additional-results.md, since
entropy over ~37k training points is dominated by the (large) tail and only
weakly sensitive to a moderate change in how many points matter.

Uses the already-cached (N_test, N_train) attribution tensors in
results/exp1_fmnist/attributions_{method}.pt -- no GPU, no retraining.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import torch
import numpy as np

from src.metrics import participation_ratio, topk_concentration, mean_abs_normalized, mean_abs

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "fmnist")
os.makedirs(OUT_DIR, exist_ok=True)

METHODS = ["graddot", "gradcos", "influence", "dualxda"]
REGIONS = ["noisy", "sparse", "clean", "ood"]
TOPK = [10, 100, 1000]


def load(method):
    return torch.load(os.path.join(RESULTS_DIR, f"attributions_{method}.pt"), map_location="cpu")


def run():
    all_results = {}
    for method in METHODS:
        data = load(method)
        n_train = data[REGIONS[0]].shape[1]
        print(f"\n{'='*90}\n{method.upper()}  (N_train={n_train})\n{'='*90}")
        header = f"{'Region':<8} {'PR':>10} {'PR/N':>8}"
        for k in TOPK:
            header += f"  top{k:<5}"
        header += f"  {'mean_abs':>10} {'mean_abs_norm':>14}"
        print(header)
        print("-" * len(header))

        method_results = {}
        for region in REGIONS:
            scores_matrix = data[region]   # (N_test, N_train)
            n_test = scores_matrix.shape[0]
            pr = np.array([participation_ratio(scores_matrix[i]) for i in range(n_test)])
            topk_vals = {k: np.array([topk_concentration(scores_matrix[i], k) for i in range(n_test)])
                         for k in TOPK}
            mabs = np.array([mean_abs(scores_matrix[i]) for i in range(n_test)])
            mabs_norm = np.array([mean_abs_normalized(scores_matrix[i]) for i in range(n_test)])

            method_results[region] = {
                "participation_ratio": pr, "topk": topk_vals,
                "mean_abs": mabs, "mean_abs_normalized": mabs_norm,
            }

            row = f"{region:<8} {pr.mean():>10.1f} {pr.mean()/n_train:>8.4f}"
            for k in TOPK:
                row += f"  {topk_vals[k].mean():>7.3f}"
            row += f"  {mabs.mean():>10.4f} {mabs_norm.mean():>14.6f}"
            print(row)

        all_results[method] = method_results

    torch.save(all_results, os.path.join(OUT_DIR, "concentration_fmnist.pt"))
    print(f"\nSaved -> {OUT_DIR}/concentration_fmnist.pt")


if __name__ == "__main__":
    run()
