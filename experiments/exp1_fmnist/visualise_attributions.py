"""
Visualise attribution vectors in 2D via UMAP (with and without PCA pre-reduction).

Each test point produces a high-dimensional attribution vector (one value per
training sample). We reduce these to 2D and colour by uncertainty region:
  noisy  → aleatoric
  sparse → epistemic (sparse support)
  clean  → reference
  ood    → epistemic (OOD)  [present only after OOD pipeline run]

Produces two figures:
  attribution_umap_raw.png   — raw vectors → UMAP directly
  attribution_umap_pca.png   — PCA (50d) → UMAP

One subplot per attribution method in each figure.

Usage:
    uv run python experiments/exp1_fmnist/visualise_attributions.py
    uv run python experiments/exp1_fmnist/visualise_attributions.py --methods graddot gradcos
"""

import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import RESULTS_DIR

ALL_METHODS = ["graddot", "gradcos", "influence", "dualxda"]

REGION_COLORS = {
    "noisy":  "#e07b54",   # orange  — aleatoric
    "sparse": "#5b8db8",   # blue    — epistemic sparse support
    "clean":  "#6aab6a",   # green   — reference
    "ood":    "#9b59b6",   # purple  — epistemic OOD
}
REGION_LABELS = {
    "noisy":  "Noisy (aleatoric)",
    "sparse": "Sparse (epistemic, sparse support)",
    "clean":  "Clean (reference)",
    "ood":    "OOD (epistemic, OOD)",
}
REGION_ORDER = ["clean", "noisy", "sparse", "ood"]


def load_attributions(method: str) -> dict | None:
    path = os.path.join(RESULTS_DIR, f"attributions_{method}.pt")
    if not os.path.exists(path):
        print(f"  [skip] {method} — file not found")
        return None
    return torch.load(path, map_location="cpu")


def stack_regions(data: dict) -> tuple[np.ndarray, list[str]]:
    """Stack all region tensors into (N_total, N_train) and return region labels."""
    vecs, labels = [], []
    for region in REGION_ORDER:
        if region not in data:
            continue
        t = data[region]
        vecs.append(t.numpy())
        labels.extend([region] * len(t))
    return np.vstack(vecs), labels


def reduce_to_2d(X: np.ndarray, use_pca: bool = True,
                  n_pca: int = 50, random_state: int = 42) -> np.ndarray:
    """UMAP, optionally preceded by PCA pre-reduction."""
    import umap

    if use_pca and X.shape[1] > n_pca:
        from sklearn.decomposition import PCA
        n_components = min(n_pca, X.shape[0] - 1)
        pca = PCA(n_components=n_components, random_state=random_state)
        X = pca.fit_transform(X)
        var = pca.explained_variance_ratio_.sum()
        print(f"    PCA → {X.shape[1]}d  (explained variance: {var:.1%})")
    else:
        print(f"    Skipping PCA  (input dim: {X.shape[1]})")

    reducer = umap.UMAP(n_components=2, random_state=random_state,
                        n_neighbors=15, min_dist=0.1, metric="euclidean")
    return reducer.fit_transform(X)


def plot_embedding(ax, embedding: np.ndarray, labels: list[str], title: str):
    present_regions = dict.fromkeys(labels)   # preserves insertion order, dedupes
    for region in present_regions:
        mask = np.array([l == region for l in labels])
        ax.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=REGION_COLORS[region],
            label=REGION_LABELS[region],
            s=28, alpha=0.75, linewidths=0.3, edgecolors="white",
        )
    ax.set_title(title, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel("UMAP 1", fontsize=8)
    ax.set_ylabel("UMAP 2", fontsize=8)


def _make_figure(available: list, use_pca: bool) -> str:
    ncols = len(available)
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 5))
    if ncols == 1:
        axes = [axes]

    pca_label = "PCA(50d) → UMAP" if use_pca else "UMAP (no PCA)"
    fig.suptitle(f"Attribution vectors — {pca_label} — coloured by uncertainty region", fontsize=12)

    all_labels = set()
    for ax, (method, data) in zip(axes, available):
        print(f"\n  [{pca_label}] {method}")
        X, labels = stack_regions(data)
        all_labels |= set(labels)
        print(f"    Matrix: {X.shape}  regions: { {r: labels.count(r) for r in set(labels)} }")
        emb = reduce_to_2d(X, use_pca=use_pca)
        plot_embedding(ax, emb, labels, method)

    handles = [
        mpatches.Patch(color=REGION_COLORS[r], label=REGION_LABELS[r])
        for r in REGION_ORDER if r in all_labels
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.04))

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    suffix = "pca" if use_pca else "raw"
    out = os.path.join(RESULTS_DIR, f"attribution_umap_{suffix}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Saved → {out}")
    return out


def run(methods: list[str]):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    available = []
    for m in methods:
        d = load_attributions(m)
        if d is not None:
            available.append((m, d))

    if not available:
        print("No attribution files found. Run run_attribution.py first.")
        return

    print("=== Without PCA ===")
    _make_figure(available, use_pca=False)

    print("\n=== With PCA (50d pre-reduction) ===")
    _make_figure(available, use_pca=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=ALL_METHODS,
                        choices=ALL_METHODS)
    args = parser.parse_args()
    run(args.methods)
