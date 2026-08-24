"""
Experiment C — DualXDA margin-based pos_fraction fix.

DualXDA.attribute(x, xpl_targets) gathers, for each training point j, the
coefficient at a single target class column (coefficients[j, target] *
crosscorr(x, x_j)). Since penultimate features are post-ReLU (>=0), crosscorr
>= 0 always, so the sign of the per-point attribution is entirely the sign of
coefficients[j, target]. Aggregated over many different (test point, target
class) pairs the review conjectures this averages to exactly 0.5 by
construction of the Crammer-Singer dual (each row of `coefficients` sums to
~0 across classes), independent of whether the query is aleatoric/epistemic.

Fix: decompose the top-2 margin instead of a single class score. For a test
point with predicted class c1 and runner-up class c2, the signed per-training
point margin contribution is
    m_j = coefficients[j, c1] * crosscorr(x, x_j) - coefficients[j, c2] * crosscorr(x, x_j)
        = (coefficients[j, c1] - coefficients[j, c2]) * crosscorr(x, x_j)
This is the decomposition of f_c1(x) - f_c2(x) (the actual decision margin)
into training-point contributions, and should have real sign structure: a
training point "pulls" the margin toward c1 (positive) or toward c2/away from
c1 (negative), rather than we-happened-to-look-at-only-one-column noise.

We reuse the cached SVM (results/exp1_fmnist/cache/DualDA_C=1.0) and the same
seeded test-sample selection as run_attribution.py, so this is a pure
re-analysis of an existing fit -- no retraining.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp1_fmnist"))

import torch
import numpy as np

from config import HIDDEN_DIMS, NUM_CLASSES, CKPT_PATH, RESULTS_DIR, CACHE_DIR, SEED
from dataset import FMNISTRegions, get_test_dataset
from src.models import MLP
from src.metrics import abs_entropy, pos_fraction, mean_abs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TEST_PER_REGION = 50
REGIONS = ["noisy", "sparse", "clean", "ood"]
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "fmnist")
os.makedirs(OUT_DIR, exist_ok=True)


def load_model():
    model = MLP(in_features=28*28, hidden_dims=HIDDEN_DIMS, num_classes=NUM_CLASSES).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def sample_test_indices(test_ds, region, n, rng):
    from config import NOISY_CLASSES, SPARSE_CLASSES, CLEAN_CLASSES, OOD_CLASSES
    region_map = {"noisy": NOISY_CLASSES, "sparse": SPARSE_CLASSES, "clean": CLEAN_CLASSES, "ood": OOD_CLASSES}
    classes = set(region_map[region])
    candidates = [i for i, (_, y) in enumerate(test_ds) if int(y) in classes]
    chosen = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return chosen.tolist()


def run():
    from dualxda import DualDA

    rng = np.random.default_rng(SEED)
    model = load_model()
    train_ds = FMNISTRegions(train=True)
    test_ds = get_test_dataset()

    explainer = DualDA(
        model=model, dataset=train_ds,
        classifier_layer="classifier",
        device=str(DEVICE), cache_dir=CACHE_DIR,
    )
    print(f"Loaded cached DualXDA SVM: {explainer.coefficients.shape[0]} active support vectors, "
          f"{explainer.coefficients.shape[1]} classes")

    results = {}
    print(f"\n{'Region':<8} {'pos_frac(target-only, orig)':>28} {'pos_frac(top2-margin, fixed)':>30}")
    print("-" * 70)

    for region in REGIONS:
        idx = sample_test_indices(test_ds, region, N_TEST_PER_REGION, rng)
        x = torch.stack([test_ds[i][0] for i in idx]).to(DEVICE)
        y = torch.tensor([test_ds[i][1] for i in idx]).to(DEVICE)

        with torch.no_grad():
            logits = model(x)
            top2 = logits.topk(2, dim=1).indices   # (N, 2): [c1, c2]
        c1 = top2[:, 0]
        c2 = top2[:, 1]

        # Original: target-class-only attribution (using predicted class c1)
        orig_xpl = explainer.attribute(x, xpl_targets=c1).cpu()   # (N, N_train)

        # Fixed: top-2 margin decomposition, computed directly from cached coefficients
        with torch.no_grad():
            _ = model(x)
            f = explainer.hook_out[explainer.classifier]              # (N, feat_dim)
            crosscorr = torch.matmul(f, explainer.samples.T)           # (N, N_active)
            coef_diff = explainer.coefficients[:, c1].T - explainer.coefficients[:, c2].T  # (N, N_active)
            margin_xpl_active = coef_diff * crosscorr                  # (N, N_active)
            margin_xpl = torch.zeros(x.shape[0], len(train_ds), device=DEVICE)
            margin_xpl[:, explainer._active_indices] = margin_xpl_active
            margin_xpl = margin_xpl.cpu()

        pf_orig = np.array([pos_fraction(orig_xpl[i]) for i in range(len(idx))])
        pf_fixed = np.array([pos_fraction(margin_xpl[i]) for i in range(len(idx))])
        ent_fixed = np.array([abs_entropy(margin_xpl[i]) for i in range(len(idx))])
        mabs_fixed = np.array([mean_abs(margin_xpl[i]) for i in range(len(idx))])

        results[region] = {
            "pos_frac_orig": pf_orig, "pos_frac_fixed": pf_fixed,
            "abs_entropy_fixed": ent_fixed, "mean_abs_fixed": mabs_fixed,
        }
        print(f"{region:<8} {pf_orig.mean():>28.4f} {pf_fixed.mean():>30.4f}")

    print(f"\n{'Region':<8} {'entropy(fixed)':>16} {'mean_abs(fixed)':>18}")
    for region in REGIONS:
        r = results[region]
        print(f"{region:<8} {r['abs_entropy_fixed'].mean():>16.4f} {r['mean_abs_fixed'].mean():>18.4f}")

    torch.save(results, os.path.join(OUT_DIR, "dualxda_margin.pt"))
    print(f"\nSaved -> {OUT_DIR}/dualxda_margin.pt")


if __name__ == "__main__":
    run()
