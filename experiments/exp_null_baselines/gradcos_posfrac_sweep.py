"""
Extension B — GradCos pos_fraction as a main epistemic result.

Reuses the noise-rate and sparse-fraction sweep JSON files already produced
by exp1_fmnist/ablation.py (which already computes GradCos alongside GradDot
for every sweep point) -- no retraining, no GPU. Only the analysis/plotting
is new: pull pos_fraction for the *sparse* region across both sweeps and
check monotonicity, the way abs_entropy(noisy) was checked for GradDot.
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib.pyplot as plt

ABLATION_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp1_fmnist", "ablation")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines", "fmnist")
os.makedirs(OUT_DIR, exist_ok=True)

REGION_COLORS = {"noisy": "#e07b54", "sparse": "#5b8db8", "clean": "#6aab6a"}


def load(fname):
    with open(os.path.join(ABLATION_DIR, fname)) as f:
        return json.load(f)


def run():
    noise = load("noise_sweep_gradcos.json")
    sparse = load("sparse_sweep_gradcos.json")

    noise_rates = sorted(float(k) for k in noise.keys())
    sparse_fracs = sorted(float(k) for k in sparse.keys())

    print("=== Noise-rate sweep: GradCos pos_fraction, all regions ===")
    print(f"{'noise_rate':<12}" + "".join(f"{r:>10}" for r in ("noisy", "sparse", "clean")))
    for nr in noise_rates:
        row = noise[str(nr)]
        print(f"{nr:<12.2f}" + "".join(f"{row[r]['pos_fraction']:>10.4f}" for r in ("noisy", "sparse", "clean")))

    print("\n=== Sparse-fraction sweep: GradCos pos_fraction, all regions ===")
    print(f"{'sparse_frac':<12}" + "".join(f"{r:>10}" for r in ("noisy", "sparse", "clean")))
    for sf in sparse_fracs:
        row = sparse[str(sf)]
        print(f"{sf:<12.2f}" + "".join(f"{row[r]['pos_fraction']:>10.4f}" for r in ("noisy", "sparse", "clean")))

    # Monotonicity check: sparse pos_fraction should rise toward ~0.5 as sparse_fraction -> 1.0
    sparse_pf = np.array([sparse[str(sf)]["sparse"]["pos_fraction"] for sf in sparse_fracs])
    diffs = np.diff(sparse_pf)
    n_increasing = (diffs > 0).sum()
    print(f"\nSparse-fraction sweep: pos_fraction(sparse) = {np.round(sparse_pf, 3).tolist()}")
    print(f"  {n_increasing}/{len(diffs)} consecutive steps increasing "
          f"(Spearman rho vs sparse_fraction = {np.corrcoef(sparse_fracs, sparse_pf)[0,1]:.3f} pearson-on-ranks proxy)")
    from scipy.stats import spearmanr
    rho, _ = spearmanr(sparse_fracs, sparse_pf)
    print(f"  Spearman rho(sparse_fraction, pos_fraction[sparse]) = {rho:.3f}")

    # Noise-rate sweep: sparse pos_fraction should stay low/flat regardless of noise_rate
    # (it's an epistemic-axis signal, shouldn't respond to the aleatoric knob)
    sparse_pf_noise_sweep = np.array([noise[str(nr)]["sparse"]["pos_fraction"] for nr in noise_rates])
    noisy_pf_noise_sweep = np.array([noise[str(nr)]["noisy"]["pos_fraction"] for nr in noise_rates])
    print(f"\nNoise-rate sweep: pos_fraction(sparse) = {np.round(sparse_pf_noise_sweep, 3).tolist()}  "
          f"(range {sparse_pf_noise_sweep.max()-sparse_pf_noise_sweep.min():.3f}, should stay low & roughly flat)")
    print(f"Noise-rate sweep: pos_fraction(noisy)  = {np.round(noisy_pf_noise_sweep, 3).tolist()}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("GradCos pos_fraction — epistemic-axis signal", fontsize=12)

    ax = axes[0]
    for region in ("noisy", "sparse", "clean"):
        vals = [noise[str(nr)][region]["pos_fraction"] for nr in noise_rates]
        lw = 2.5 if region == "sparse" else 1.2
        ax.plot(noise_rates, vals, marker="o", linewidth=lw, color=REGION_COLORS[region], label=region)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Noise rate (aleatoric axis)")
    ax.set_ylabel("pos_fraction (GradCos)")
    ax.set_title("Noise-rate sweep\n(sparse should stay low & flat)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    for region in ("noisy", "sparse", "clean"):
        vals = [sparse[str(sf)][region]["pos_fraction"] for sf in sparse_fracs]
        lw = 2.5 if region == "sparse" else 1.2
        ax.plot(sparse_fracs, vals, marker="o", linewidth=lw, color=REGION_COLORS[region], label=region)
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel("Sparse fraction (epistemic axis, 1.0 = full data)")
    ax.set_ylabel("pos_fraction (GradCos)")
    ax.set_title(f"Sparse-fraction sweep\n(sparse should rise monotonically, ρ={rho:.2f})")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "gradcos_posfrac_sweep.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot -> {out_path}")


if __name__ == "__main__":
    run()
