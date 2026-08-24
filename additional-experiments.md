# Additional Experiments — Gradient-Magnitude Confound Follow-Up

Motivated by external review of `results.md` (the GradDot/GradCos discrepancy,
the ratio identity `A_i = ‖g(x)‖·‖g(x_i)‖·cos_i`, and the concern that
`mean_abs_graddot`/`mean_abs_influence` might just be reporting a
gradient-norm / predictive-loss baseline rather than genuine attribution
structure). All experiments reuse existing checkpoints, cached factors, and
the exact seeded test-index sampling already used in `exp0_two_moons` and
`exp1_fmnist` — no retraining.

## A. Ratio-identity check (numpy only, no GPU)

Verify `A_i^GradDot = ‖g(x)‖ · A_i^GradCos` exactly (up to a per-test-point
constant `‖g(x)‖`, since GradCos already divides out `‖g(x_i)‖`... actually
GradCos divides out **both** norms, so the exact identity is
`GradDot_i / GradCos_i = ‖g(x)‖ · ‖g(x_i)‖`, not a constant in `i`. We check
the weaker, still-informative claim from the review: does
`mean_abs_graddot(region) / mean_abs_gradcos(region) ≈ mean_abs(‖g(x)‖) ·
const` track the test-side gradient norm ordering exactly (the "OOD ≫ noisy ≈
sparse > clean" pattern)? Uses the already-saved
`results/exp1_fmnist/attributions_{graddot,gradcos}.pt` tensors — five lines
of numpy, run locally.

## B. Null baselines: does attribution add anything over a training-data-free score?

For each of Two Moons (grid) and Fashion-MNIST (4-way region test set, same
sampled indices as `run_attribution.py`), compute three baselines that use
**no training-set attribution machinery**:

1. **Gradient norm** `‖g(x)‖` — the loss gradient norm at the test point,
   already latent in GradDot (this *is* the confound term).
2. **kNN distance** in penultimate-feature space (`model.features(x)`) to the
   nearest training point (k=1, and mean of k=5).
3. **Mahalanobis distance** in penultimate-feature space to the per-class
   (or global) training feature Gaussian.

Compare against:
- Two Moons: Spearman ρ vs. ensemble epistemic uncertainty over the grid, and
  patch/in-dist/OOD zone means (same zones as `evaluate.py`).
- Fashion-MNIST: region ordering (noisy/sparse/clean/OOD) for each null,
  compared against the `mean_abs` orderings already reported for
  GradDot/Influence/GradCos/DualXDA.

**This is the load-bearing test.** If a training-data-free null reproduces
the ρ ≈ 0.95 / OOD-lowest-or-highest orderings, GradDot's and EK-FAC
Influence's `mean_abs` are not doing attribution work beyond this baseline.

## C. DualXDA `pos_fraction` bug check

`pos_fraction` is exactly 0.500 in every region/dataset so far — the review
flags this as a likely aggregation artifact (target-class-only coefficient
sign structure averaging out) rather than a real property of the method.
Reuse the cached SVM (`results/exp1_fmnist/cache/DualDA_C=1.0`) to recompute
per-training-point coefficients for **both** the predicted class and the
runner-up class for the same cached test samples, and derive a margin-based
signed attribution (`xpl_target − xpl_runnerup`) per training point. Recompute
`pos_fraction` on this margin decomposition and compare across regions.

## D. Ridge-head (dense-coefficient) surrogate on Two Moons

Tests the "sparsity is a liability" hypothesis: DualXDA's SVM-based
attribution is *negatively* correlated with epistemic uncertainty in the
sparse patch (ρ = −0.62) because hinge-loss sparsity means non-support-vector
points get zero attribution and the patch happens to have few/no active
support vectors nearby. A closed-form binary kernel-ridge classifier on the
same penultimate features has **dense** dual coefficients
(`α = (K + λI)⁻¹ t`, every training point participates), giving an
attribution decomposition with the same interface as DualXDA but without the
sparsity. If ρ flips positive on Two Moons, that confirms the mechanism.
Implemented as a standalone ~40-line module (no dependency on modifying
`dualxda`'s LIBLINEAR internals).

## Extension round 2 — concentration metrics, GradCos as a main result, a decorrelated Two Moons patch

Follow-up to the null-baseline round above, per further review feedback:
abs_entropy for label noise is a strong, reproducible aleatoric result
(scale-invariant, immune to the ‖g(x)‖ confound); the epistemic side needs a
*fair* test with a scale-free statistic, since `mean_abs` — the only
epistemic candidate tried so far — is exactly the statistic shown to be
contaminated by query gradient norm.

### E. Top-k concentration / participation ratio (CPU only, no retraining)

Added `participation_ratio`, `topk_concentration(k)`, and
`mean_abs_normalized` to `src/metrics.py` — all scale-free (invariant to a
global rescaling of the attribution vector). Computed on the already-cached
`attributions_{graddot,gradcos,influence,dualxda}.pt` tensors, all 4 methods
× all 4 Fashion-MNIST regions (noisy/sparse/clean/OOD). Directly tests the
original "sparse support" hypothesis (a handful of training points dominate
epistemic-sparse queries) with a statistic that, unlike entropy over 37k
points, isn't dominated by the tail.

### F. GradCos `pos_fraction` sweeps (CPU only, reuses existing ablation JSON)

`exp1_fmnist/ablation.py` already computes GradCos alongside GradDot at every
sweep point and saves it to `noise_sweep_gradcos.json` /
`sparse_sweep_gradcos.json` — this was previously only used for the GradDot
entropy plots. Pulled `pos_fraction` for all regions from both sweeps and
checked monotonicity of `pos_fraction(sparse)` against `sparse_fraction`
(mirrors the GradDot noise-rate monotonicity check that turned `abs_entropy`
into a real result), plus checked that `pos_fraction(sparse)` stays flat
across the noise-rate sweep (confirming it's specifically an epistemic-axis
signal, not just responding to any knob).

### G. Two Moons — decorrelated patch placement

The original `SPARSE_PATCH` (`x∈[0.6,1.4], y∈[-0.6,0.2]`) sits close to
where the two moons interleave — confirmed by direct inspection of
`make_moons(seed=42, noise=0.15)` — so the patch's epistemic signal was
entangled with genuine aleatoric class overlap. New experiment
`experiments/exp0_two_moons_clean/` relocates the patch to `x∈[-1.0,-0.4],
y∈[0.6,1.1]`, verified 100% single-class and outside the `|x|<0.3`
near-boundary band — the tip of one moon's arm. Retrained the 10-member
ensemble + MC-dropout model from scratch (CPU; both GPUs were occupied by
other jobs throughout this session, and the model/dataset are tiny enough
that CPU training took 24s). Defined four zones (`in_dist`, `patch`,
`boundary` — the genuine `|x|<0.3` crossover band, now geometrically
disjoint from `patch` — and `ood`), and evaluated GradDot / GradCos /
DualXDA / Influence on 100 sampled query points per zone (mirroring the
FMNIST per-region protocol, cheaper than a dense grid), using the full
`compute_all` metric set including the new concentration metrics.

### H. `mean_abs` kept alongside its normalized version

`mean_abs_normalized` (§E) is reported in the same tables as raw `mean_abs`
throughout, rather than replacing it, so the write-up can show directly
whether normalizing away scale changes the region ordering (an honest check
of whether `mean_abs`'s apparent signal survives once its scale confound is
divided out).

## Deferred (out of scope for this pass)

- EK-FAC damping sweep (λ over 3–4 orders of magnitude) — moderate compute
  cost via repeated `kronfluence` factor fits; left as future work, noted in
  the writeup.
- Full fragility / top-ε removal, conformal wrapping, regression — untouched
  per the original review, not attempted here.
