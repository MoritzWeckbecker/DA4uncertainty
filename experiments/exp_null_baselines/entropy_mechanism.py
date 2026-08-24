"""
Extension I -- Does GradDot's abs_entropy inherit the gradient-norm confound?

abs_entropy normalizes p_i = |s_i| / Sum|s_i| before taking entropy, so the
query-side norm ||g(x)|| (constant across training points i, for a fixed
query) cancels exactly -- unlike mean_abs, abs_entropy is provably immune to
the *query*-side scale artifact documented in Round 1.

But GradDot_i = ||g(x)|| * ||g(x_i)|| * cos_i still carries a *training*-side
norm term ||g(x_i)|| that varies across i and is NOT removed by the query-side
cancellation. This script isolates that term directly from the cached
attribution tensors:

  ratio_i = |GradDot_i| / |GradCos_i| = ||g(x)|| * ||g(x_i)||

Since ||g(x)|| is constant for a fixed query, entropy(ratio) for that query
equals entropy of the ||g(x_i)|| profile alone -- i.e. what abs_entropy would
look like if attribution depended purely on training-point gradient
magnitude and ignored direction entirely.

No GPU, no retraining -- reuses results/exp1_fmnist/attributions_{graddot,gradcos}.pt.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch

from src.metrics import abs_entropy

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "fmnist")
os.makedirs(OUT_DIR, exist_ok=True)
REGIONS = ["noisy", "sparse", "clean", "ood"]


def run():
    gd = torch.load(os.path.join(RESULTS_DIR, "attributions_graddot.pt"), map_location="cpu")
    gc = torch.load(os.path.join(RESULTS_DIR, "attributions_gradcos.pt"), map_location="cpu")

    eps = 1e-10
    print(f"{'Region':<8} {'entropy(GradDot)':>18} {'entropy(GradCos)':>18} {'entropy(train-norm-only)':>26}")
    print("-" * 74)

    summary = {}
    for region in REGIONS:
        GD = gd[region]   # (N_test, N_train)
        GC = gc[region]

        ent_gd = np.array([abs_entropy(GD[i]) for i in range(GD.shape[0])])
        ent_gc = np.array([abs_entropy(GC[i]) for i in range(GC.shape[0])])

        # ratio_i = |GradDot_i| / |GradCos_i| = ||g(x)|| * ||g(x_i)||
        # entropy of this row is entropy of the pure ||g(x_i)|| profile
        # (the constant ||g(x)|| factor cancels in the normalization, same as
        # it does for GradDot itself)
        ratio = GD.abs() / (GC.abs() + eps)
        ent_ratio = np.array([abs_entropy(ratio[i]) for i in range(ratio.shape[0])])

        summary[region] = {
            "entropy_graddot": ent_gd, "entropy_gradcos": ent_gc, "entropy_trainnorm_only": ent_ratio,
        }
        print(f"{region:<8} {ent_gd.mean():>18.3f} {ent_gc.mean():>18.3f} {ent_ratio.mean():>26.3f}")

    gd_spread = max(summary[r]["entropy_graddot"].mean() for r in REGIONS) - \
                min(summary[r]["entropy_graddot"].mean() for r in REGIONS)
    gc_spread = max(summary[r]["entropy_gradcos"].mean() for r in REGIONS) - \
                min(summary[r]["entropy_gradcos"].mean() for r in REGIONS)
    tn_spread = max(summary[r]["entropy_trainnorm_only"].mean() for r in REGIONS) - \
                min(summary[r]["entropy_trainnorm_only"].mean() for r in REGIONS)

    print(f"\nRegion spread (max-min of region means):")
    print(f"  GradDot entropy         : {gd_spread:.4f}")
    print(f"  GradCos entropy         : {gc_spread:.4f}  ({gd_spread/max(gc_spread,eps):.1f}x smaller than GradDot)")
    print(f"  train-norm-only entropy : {tn_spread:.6f}  (should be ~0: ||g(x_i)|| is query-independent by construction)")

    torch.save(summary, os.path.join(OUT_DIR, "entropy_mechanism.pt"))
    print(f"\nSaved -> {OUT_DIR}/entropy_mechanism.pt")


if __name__ == "__main__":
    run()
