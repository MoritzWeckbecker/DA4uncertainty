"""
Extension J -- Per-sample discriminative power (ROC-AUC + box plots) of the
positive signals identified so far, rather than just comparing region means.

Uses the cached (N_test=50 per region, N_train) attribution tensors for
Fashion-MNIST -- no GPU, no retraining. For each candidate signal, computes
per-sample metric values and reports ROC-AUC for the binary discrimination
task the signal is supposed to solve:

  - abs_entropy(GradDot), abs_entropy(DualXDA)      : noisy vs. rest        (aleatoric)
  - participation_ratio(Influence)                   : sparse vs. rest       (epistemic-sparse)
  - top100_concentration(Influence)                   : sparse vs. rest       (epistemic-sparse)
  - pos_fraction(GradCos)                             : sparse vs. rest,
                                                         OOD vs. rest,
                                                         {sparse,ood} vs. {noisy,clean}
  - mean_abs(DualXDA)                                 : OOD vs. rest          (epistemic-OOD)

AUC=1.0 is perfect separation, AUC=0.5 is random guessing. Direction is
normalized so AUC > 0.5 always means "higher signal -> positive class" for
whichever direction the hypothesis predicts (we report |AUC-0.5|+0.5 style
by choosing the sign that makes the hypothesis-predicted direction the
"positive" one, and note the direction explicitly).
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from src.metrics import abs_entropy, pos_fraction, mean_abs, participation_ratio, topk_concentration

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "fmnist")
os.makedirs(OUT_DIR, exist_ok=True)
REGIONS = ["noisy", "sparse", "clean", "ood"]
REGION_COLORS = {"noisy": "#e07b54", "sparse": "#5b8db8", "clean": "#6aab6a", "ood": "#9b59b6"}


def load(method):
    return torch.load(os.path.join(RESULTS_DIR, f"attributions_{method}.pt"), map_location="cpu")


def per_sample_metric(data, metric_fn):
    """Returns {region: np.array of per-sample metric values}."""
    out = {}
    for region in REGIONS:
        mat = data[region]
        out[region] = np.array([metric_fn(mat[i]) for i in range(mat.shape[0])])
    return out


def auc_vs_rest(values_by_region, positive_region, higher_is_positive=True):
    """AUC for positive_region vs. all other regions pooled."""
    pos = values_by_region[positive_region]
    neg = np.concatenate([values_by_region[r] for r in REGIONS if r != positive_region])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = np.concatenate([pos, neg])
    if not higher_is_positive:
        scores = -scores
    return roc_auc_score(y, scores)


def auc_group_vs_group(values_by_region, pos_regions, neg_regions, higher_is_positive=True):
    pos = np.concatenate([values_by_region[r] for r in pos_regions])
    neg = np.concatenate([values_by_region[r] for r in neg_regions])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = np.concatenate([pos, neg])
    if not higher_is_positive:
        scores = -scores
    return roc_auc_score(y, scores)


def box_plot(values_by_region, title, ylabel, fname):
    fig, ax = plt.subplots(figsize=(5, 4))
    data = [values_by_region[r] for r in REGIONS]
    bp = ax.boxplot(data, labels=REGIONS, patch_artist=True, showmeans=True)
    for patch, region in zip(bp["boxes"], REGIONS):
        patch.set_facecolor(REGION_COLORS[region])
        patch.set_alpha(0.6)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def roc_plot(values_by_region, positive_region, higher_is_positive, title, fname):
    pos = values_by_region[positive_region]
    neg = np.concatenate([values_by_region[r] for r in REGIONS if r != positive_region])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = np.concatenate([pos, neg])
    if not higher_is_positive:
        scores = -scores
    fpr, tpr, _ = roc_curve(y, scores)
    auc = roc_auc_score(y, scores)

    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot(fpr, tpr, color="#2b6cb0", linewidth=2, label=f"AUC={auc:.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(OUT_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path, auc


def run():
    gd = load("graddot")
    gc = load("gradcos")
    inf = load("influence")
    dx = load("dualxda")

    results = {}

    print("=" * 90)
    print("Signal 1: abs_entropy(GradDot) -- noisy vs. rest (aleatoric)")
    ent_gd = per_sample_metric(gd, abs_entropy)
    auc = auc_vs_rest(ent_gd, "noisy", higher_is_positive=True)
    print(f"  AUC = {auc:.3f}")
    box_plot(ent_gd, "abs_entropy(GradDot) by region", "abs_entropy", "box_entropy_graddot.png")
    roc_plot(ent_gd, "noisy", True, f"GradDot entropy: noisy vs rest (AUC={auc:.3f})", "roc_entropy_graddot.png")
    results["entropy_graddot_noisy_vs_rest"] = auc

    print("\nSignal 2: abs_entropy(DualXDA) -- noisy vs. rest (aleatoric)")
    ent_dx = per_sample_metric(dx, abs_entropy)
    auc = auc_vs_rest(ent_dx, "noisy", higher_is_positive=True)
    print(f"  AUC = {auc:.3f}")
    box_plot(ent_dx, "abs_entropy(DualXDA) by region", "abs_entropy", "box_entropy_dualxda.png")
    roc_plot(ent_dx, "noisy", True, f"DualXDA entropy: noisy vs rest (AUC={auc:.3f})", "roc_entropy_dualxda.png")
    results["entropy_dualxda_noisy_vs_rest"] = auc

    print("\nSignal 3: participation_ratio(Influence) -- sparse vs. rest (epistemic-sparse; LOWER = sparse)")
    pr_inf = per_sample_metric(inf, participation_ratio)
    auc = auc_vs_rest(pr_inf, "sparse", higher_is_positive=False)
    print(f"  AUC = {auc:.3f}  (direction: lower PR -> sparse)")
    box_plot(pr_inf, "participation_ratio(Influence) by region", "participation_ratio", "box_pr_influence.png")
    roc_plot(pr_inf, "sparse", False, f"Influence PR: sparse vs rest (AUC={auc:.3f})", "roc_pr_influence.png")
    results["pr_influence_sparse_vs_rest"] = auc

    print("\nSignal 3b: participation_ratio(Influence) -- sparse vs. noisy ONLY (the cleanest pairwise contrast)")
    pos = pr_inf["sparse"]; neg = pr_inf["noisy"]
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    scores = -np.concatenate([pos, neg])
    auc = roc_auc_score(y, scores)
    print(f"  AUC = {auc:.3f}")
    results["pr_influence_sparse_vs_noisy"] = auc

    print("\nSignal 4: top100_concentration(Influence) -- sparse vs. rest (epistemic-sparse; HIGHER = sparse)")
    tk_inf = per_sample_metric(inf, lambda s: topk_concentration(s, 100))
    auc = auc_vs_rest(tk_inf, "sparse", higher_is_positive=True)
    print(f"  AUC = {auc:.3f}")
    box_plot(tk_inf, "top100_concentration(Influence) by region", "top100_concentration", "box_top100_influence.png")
    roc_plot(tk_inf, "sparse", True, f"Influence top100 conc.: sparse vs rest (AUC={auc:.3f})", "roc_top100_influence.png")
    results["top100_influence_sparse_vs_rest"] = auc

    print("\nSignal 5: pos_fraction(GradCos) -- sparse vs. rest (epistemic-sparse; LOWER = sparse)")
    pf_gc = per_sample_metric(gc, pos_fraction)
    auc = auc_vs_rest(pf_gc, "sparse", higher_is_positive=False)
    print(f"  AUC = {auc:.3f}")
    box_plot(pf_gc, "pos_fraction(GradCos) by region", "pos_fraction", "box_posfrac_gradcos.png")
    roc_plot(pf_gc, "sparse", False, f"GradCos pos_frac: sparse vs rest (AUC={auc:.3f})", "roc_posfrac_gradcos_sparse.png")
    results["posfrac_gradcos_sparse_vs_rest"] = auc

    print("\nSignal 5b: pos_fraction(GradCos) -- OOD vs. rest (epistemic-OOD; LOWER = OOD)")
    auc = auc_vs_rest(pf_gc, "ood", higher_is_positive=False)
    print(f"  AUC = {auc:.3f}")
    roc_plot(pf_gc, "ood", False, f"GradCos pos_frac: OOD vs rest (AUC={auc:.3f})", "roc_posfrac_gradcos_ood.png")
    results["posfrac_gradcos_ood_vs_rest"] = auc

    print("\nSignal 5c: pos_fraction(GradCos) -- {sparse,ood} vs. {noisy,clean} (epistemic vs. in-distribution)")
    auc = auc_group_vs_group(pf_gc, ["noisy", "clean"], ["sparse", "ood"], higher_is_positive=True)
    print(f"  AUC = {auc:.3f}  (higher pos_fraction -> in-distribution)")
    results["posfrac_gradcos_epistemic_vs_indist"] = auc

    print("\nSignal 6: mean_abs(DualXDA) -- OOD vs. rest (epistemic-OOD; LOWER = OOD)")
    mabs_dx = per_sample_metric(dx, mean_abs)
    auc = auc_vs_rest(mabs_dx, "ood", higher_is_positive=False)
    print(f"  AUC = {auc:.3f}")
    box_plot(mabs_dx, "mean_abs(DualXDA) by region", "mean_abs", "box_meanabs_dualxda.png")
    roc_plot(mabs_dx, "ood", False, f"DualXDA mean_abs: OOD vs rest (AUC={auc:.3f})", "roc_meanabs_dualxda.png")
    results["meanabs_dualxda_ood_vs_rest"] = auc

    print("\n" + "=" * 90)
    print("SUMMARY")
    for k, v in results.items():
        print(f"  {k:<45} AUC = {v:.3f}")

    torch.save(results, os.path.join(OUT_DIR, "roc_discrimination.pt"))
    print(f"\nSaved -> {OUT_DIR}/roc_discrimination.pt")


if __name__ == "__main__":
    run()
