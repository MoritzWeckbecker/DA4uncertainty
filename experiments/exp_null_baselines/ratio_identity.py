"""
Experiment A — Ratio-identity check.

A_i^GradDot = <g(x), g(x_i)> = ||g(x)|| * ||g(x_i)|| * cos_i
A_i^GradCos = cos_i

So GradDot_i / GradCos_i = ||g(x)|| * ||g(x_i)||  (not constant in i, since
||g(x_i)|| varies over training points too). But summed/averaged over i,
mean_abs_graddot / mean_abs_gradcos approx ||g(x)|| * mean_i ||g(x_i)|| --
i.e. should scale with the *test-side* gradient norm across regions, since
mean_i ||g(x_i)|| is a property of the (shared) training set, roughly
constant across which test region we condition on.

This script recomputes that ratio per test point directly from the saved
attribution tensors and checks whether it reproduces the test-side gradient
norm ordering reported in results.md (OOD >> noisy ~ sparse > clean).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp1_fmnist"))

import torch
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
REGIONS = ["noisy", "sparse", "clean", "ood"]


def load(method):
    return torch.load(os.path.join(RESULTS_DIR, f"attributions_{method}.pt"), map_location="cpu")


def run():
    graddot = load("graddot")
    gradcos = load("gradcos")

    print(f"{'Region':<8} {'mean|GradDot|':>14} {'mean|GradCos|':>14} {'ratio (mean_abs)':>18} "
          f"{'per-sample ratio mean':>24} {'per-sample ratio std':>22}")
    print("-" * 105)

    summary = {}
    for region in REGIONS:
        gd = graddot[region]   # (N_test, N_train)
        gc = gradcos[region]
        mabs_gd = gd.abs().mean().item()
        mabs_gc = gc.abs().mean().item()
        ratio_of_means = mabs_gd / mabs_gc

        # per test-sample ratio of ||g(x)||-proxy: mean_i |gd_i| / mean_i |gc_i|
        per_sample_ratio = (gd.abs().mean(dim=1) / gc.abs().mean(dim=1)).numpy()

        # per-(test,train) elementwise ratio where gc is non-trivial (sanity: should equal
        # ||g(x)|| * ||g(x_i)||, i.e. scale with both test- and train-side norms, not be constant)
        summary[region] = {
            "mabs_gd": mabs_gd, "mabs_gc": mabs_gc, "ratio_of_means": ratio_of_means,
            "per_sample_ratio_mean": per_sample_ratio.mean(),
            "per_sample_ratio_std": per_sample_ratio.std(),
        }
        print(f"{region:<8} {mabs_gd:>14.4f} {mabs_gc:>14.4f} {ratio_of_means:>18.2f} "
              f"{per_sample_ratio.mean():>24.2f} {per_sample_ratio.std():>22.2f}")

    # Does the ratio ordering track OOD >> noisy ~ sparse > clean, as predicted?
    order = sorted(summary, key=lambda r: -summary[r]["ratio_of_means"])
    print(f"\nRatio-of-means ordering (high -> low): {order}")
    print("Predicted (from review): OOD >> noisy ~ sparse > clean")

    out_path = os.path.join(RESULTS_DIR, "..", "exp_null_baselines", "ratio_identity_fmnist.pt")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(summary, out_path)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    run()
