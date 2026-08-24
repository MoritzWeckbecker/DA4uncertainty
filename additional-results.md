# Additional Results — Gradient-Magnitude Confound Follow-Up

Follow-up to `results.md`, testing the external review's central claim: that
`mean_abs_graddot` / `mean_abs_influence` may be reporting test-side
predictive loss (a gradient-norm baseline) rather than genuine training-data
attribution structure. All experiments reuse existing checkpoints and cached
factors/SVMs — no retraining — and ran on the free GPU (`cuda:1`; `cuda:0`
was occupied by another job and left untouched). Code: `experiments/exp_null_baselines/`.

---

## A. Ratio-identity check — confirmed exactly

`GradDot_i = ‖g(x)‖ · ‖g(x_i)‖ · cos_i` and `GradCos_i = cos_i`, so per test
point `mean_abs_graddot / mean_abs_gradcos ≈ ‖g(x)‖ · (mean training-side norm)`.
Recomputed directly from the saved `attributions_{graddot,gradcos}.pt`
tensors (`experiments/exp_null_baselines/ratio_identity.py`):

| Region | mean\|GradDot\| | mean\|GradCos\| | ratio (mean_abs) | per-sample ratio mean ± std |
|---|---|---|---|---|
| noisy | 5.637 | 0.1135 | 49.7 | 52.2 ± 31.3 |
| sparse | 3.823 | 0.0813 | 47.0 | 53.4 ± 77.0 |
| clean | 3.286 | 0.1176 | 27.9 | 35.4 ± 51.1 |
| OOD | 7.162 | 0.0516 | **138.7** | 144.9 ± 59.6 |

Ordering: **OOD ≫ noisy ≈ sparse > clean** — exactly the pattern predicted by
the review, and exactly the ordering later confirmed directly by the
test-side gradient norm null (§B). The GradDot/GradCos discrepancy in
`results.md` is fully explained by this factorization: GradCos divides out
the two norms and destroys the epistemic signal that was living entirely in
the `‖g(x)‖` term.

---

## B. Null baselines: does attribution add anything over training-data-free scores?

Four scores requiring **zero training-set attribution machinery** — gradient
norm, kNN distance in penultimate-feature space, Mahalanobis distance, and
(FMNIST only) max-softmax — computed on the identical seeded test samples /
grid used for GradDot etc.

### Two Moons (`experiments/exp_null_baselines/two_moons_nulls.py`)

| Null | in-dist | patch | OOD | ρ vs epistemic | ρ vs aleatoric |
|---|---|---|---|---|---|
| **grad_norm** | 0.509 | 2.095 | 1.027 | **0.964** | **0.992** |
| knn1 (feature space) | 0.516 | 0.584 | 1.972 | −0.016 | −0.106 |
| knn5 (feature space) | 0.710 | 0.697 | 2.213 | −0.051 | −0.145 |
| Mahalanobis | 19.26 | 15.84 | 72.59 | 0.106 | 0.003 |

Reference from `results.md`: GradDot `mean_abs` patch/outside ratio = 3.44×,
ρ vs epistemic = 0.955.

**A training-data-free gradient norm reproduces (and slightly exceeds) GradDot's
correlation with ensemble epistemic uncertainty — ρ = 0.964 vs. 0.955 — while
correlating even more strongly with the ensemble's *aleatoric* channel
(ρ = 0.992).** This confirms the review's central worry directly: on Two
Moons, `mean_abs_graddot`'s apparent epistemic signal is not distinguishable
from a bare loss-gradient-norm OOD score, and if anything it's mostly tracking
predictive loss (aleatoric), not epistemic uncertainty. GradDot/EK-FAC
contribute nothing beyond this free baseline here.

Interestingly, kNN and Mahalanobis distance in the model's own penultimate
feature space — the standard density-based OOD baselines — **fail** to
separate the sparse patch (ρ ≈ 0, patch/in-dist barely distinguishable): the
64-d MLP features collapse the patch into looking similar to nearby
in-distribution points. They do correctly flag the outer OOD ring (dist ≫
in-dist), just not the sparse patch. This shows the null result isn't just
"any baseline wins" — feature-space distance and gradient-norm behave very
differently, and it's specifically the gradient norm that mimics GradDot.

### Fashion-MNIST 4-way regions (`experiments/exp_null_baselines/fmnist_nulls.py`)

| Null | noisy | sparse | clean | OOD |
|---|---|---|---|---|
| grad_norm | 6.45 | 7.70 | 4.30 | **36.83** |
| knn1 (feature space) | 1.49 | 3.44 | 1.96 | **5.07** |
| knn5 (feature space) | 1.68 | 3.98 | 2.23 | **5.66** |
| Mahalanobis | 12.40 | 21.65 | 13.77 | **31.72** |
| max_softmax (1 − max prob) | 0.389 | 0.209 | 0.160 | 0.268 |

Reference orderings from `results.md`:
- GradDot mean_abs: OOD(7.16) > noisy(5.64) > sparse(3.82) > clean(3.29)
- Influence mean_abs: OOD(682) > noisy(534) > sparse(437) > clean(296)

**grad_norm reproduces the qualitative signature that broke GradDot and
EK-FAC Influence in the three-way OOD test**: OOD is by far the highest
(36.8, a 5–8× jump over the other regions), and clean is lowest — the same
"OOD-inflated, clean-lowest" pattern that the review flagged as GradDot's
failure mode. kNN and Mahalanobis in feature space *also* rank OOD highest,
but by construction that's the "correct" direction for a distance-based
detector (far = uncertain) — it just means multiple independent training-data-free
signals agree that FMNIST OOD examples are unusual, in whichever direction
their own scale points. The takeaway is the same as on Two Moons: nothing in
GradDot's or Influence's `mean_abs` ordering requires the attribution
machinery — a bare gradient norm gets there for free, and normalization
(GradCos, DualXDA) is what's actually doing the discriminating work.

---

## C. DualXDA `pos_fraction` — not the aggregation bug we hypothesized, but confirmed structurally degenerate

The review's hypothesis was that `pos_fraction = 0.500` exactly is an
artifact of aggregating the Crammer–Singer coefficient matrix over all
`(i, j)` pairs, and proposed fixing it by using a single predicted-class
column, or a top-2 margin decomposition. We reused the cached SVM fit
(20,322 active support vectors) and tested both
(`experiments/exp_null_baselines/dualxda_margin.py`):

| Region | pos_frac (target-class only) | pos_frac (top-2 margin, "fixed") |
|---|---|---|
| noisy | 0.5000 | 0.5000 |
| sparse | 0.5000 | 0.5000 |
| clean | 0.5000 | 0.5000 |
| OOD | 0.5000 | 0.5000 |

**The margin fix does not change anything — still exactly 0.500 to 4+
decimals, per individual sample (std ≈ 1e-6), not just in the region
average.** Direct inspection of the raw sums explains why: for a single test
point, `Σ|attribution_j| ≈ 1.5×10⁵ – 3.5×10⁵` while `Σ attribution_j`
(signed, = the actual decoded logit/margin value) is only **order 1–5**. The
per-training-point attributions are individually huge and nearly cancel in
aggregate — massive positive and negative contributions offset almost
exactly, leaving only a tiny net signal equal to the real (much smaller)
class score. `pos_fraction`, defined as `Σmax(s,0)/Σ|s|`, is therefore
mathematically pinned to ≈0.5 whenever `|Σs| ≪ Σ|s|`, independent of which
class(es) you gather, and independent of query region.

This is a real structural property of the linear-kernel SVM decomposition on
unnormalized penultimate features (large feature norms → large
per-point cross-correlations → large-magnitude, well-balanced dual
coefficients), not a bug in how the region-level statistics were aggregated.
**`pos_fraction` is not fixable for DualXDA by choosing a different target
class or margin — it is fundamentally uninformative for this method as
currently instrumented.** A fix would require normalizing attributions before
computing the ratio (e.g. per-query max-abs normalization) or redefining the
statistic entirely; out of scope here.

(As a side effect, the margin decomposition mildly improved `abs_entropy`
separation — noisy 9.08 vs. sparse/clean/OOD ≈ 8.34–8.37 — but did not change
the `pos_fraction` conclusion.)

---

## D. Ridge-head (dense-coefficient) surrogate on Two Moons — sparsity-liability hypothesis rejected

Implemented a standalone binary kernel-ridge classifier on the same frozen
penultimate features DualXDA uses (`α = (K + λI)⁻¹t`, `λ = 0.01`), giving
every one of the 1,716 training points a nonzero dual coefficient (dense, no
support-set on/off structure), with the same signed per-training-point
attribution interface as DualXDA
(`experiments/exp_null_baselines/ridge_surrogate_two_moons.py`):

| Zone | entropy | mean_abs |
|---|---|---|
| in-dist | 6.485 | 59.63 |
| patch (sparse) | 6.625 | **42.84** |
| OOD | 6.556 | 81.44 |

- mean_abs ratio patch/in-dist: **0.718×** (DualXDA: 0.73× — essentially identical)
- ρ(mean_abs, epistemic) = **−0.616** (DualXDA: −0.621 — essentially identical)
- ρ(mean_abs, aleatoric) = −0.690
- ρ(entropy, epistemic) = 0.814

**The dense ridge head reproduces DualXDA's failure almost exactly — the
sign and magnitude of the negative correlation are unchanged.** This
directly rejects the "SVM sparsity is the liability" hypothesis: making the
coefficients dense does not fix the sparse-patch anti-correlation. The
mechanism must lie elsewhere — most likely in the feature-space geometry
itself (2-d Two Moons → 64-d MLP features may place the sparse patch's
nearest-boundary training points at *larger* feature-space dot products than
"normal" in-distribution points, inflating `mean_abs` there regardless of
sparse vs. dense weighting), not in the hinge-loss/support-vector structure
DualXDA relies on. This converts an open hypothesis from `results.md` into a
tested, falsified one, per the review's own suggested falsification
criterion ("if ρ doesn't flip, something else is going on and you've
eliminated the obvious suspect").

---

## Summary

| Question | Finding |
|---|---|
| Is the GradDot/GradCos gap explained by `‖g(x)‖‖g(x_i)‖`? | **Yes, exactly** (§A) — ratio ordering OOD≫noisy≈sparse>clean matches prediction |
| Does a training-data-free gradient norm match GradDot's epistemic correlation? | **Yes, and exceeds it** (Two Moons ρ=0.964 vs. 0.955), while correlating even more strongly with the *aleatoric* channel (§B) |
| Does a training-data-free gradient norm reproduce GradDot/Influence's OOD-inflation failure on FMNIST? | **Yes** — OOD is 5–8× higher than other regions, same as GradDot/Influence mean_abs (§B) |
| Is DualXDA `pos_fraction` = 0.5 an aggregation bug fixable via margin decomposition? | **No** — it's a structural property (massive cancellation between huge per-point terms and a tiny net score), unaffected by target-class choice (§C) |
| Is DualXDA's Two Moons sign flip (ρ = −0.62) caused by SVM sparsity? | **No** — a dense ridge-head surrogate reproduces the same negative correlation almost exactly (§D) |

**Overall**: the review's core concern is substantiated. On both Two Moons
and Fashion-MNIST, GradDot's and EK-FAC Influence's `mean_abs` "epistemic"
signal is empirically indistinguishable from — and on Two Moons literally
outperformed by — a training-data-free gradient-norm baseline. This
reframes the project's likely central contribution as the review suggested:
**raw (unnormalized) data-attribution methods largely recover test-side
predictive loss, not genuine training-data structure, when used for
epistemic-uncertainty detection; normalization (GradCos) or a feature-space
surrogate (DualXDA) is necessary to see past that confound** — though
DualXDA has its own unresolved failure on low-dimensional Two Moons that is
now shown *not* to stem from its sparsity, and its `pos_fraction` statistic
is intrinsically uninformative given how it's currently computed.

### Suggested follow-ups (not attempted here)
- EK-FAC damping sweep (λ over 3–4 orders of magnitude) to test whether
  curvature regularization explains Influence's inverted entropy ordering.
- A properly *normalized* `pos_fraction`-style cancellation index for
  DualXDA (e.g. per-query min–max or max-abs normalized before ratio) as a
  genuine fix, since the margin-decomposition fix tested here did not work.
- Investigate why penultimate-feature kNN/Mahalanobis fail on the Two Moons
  sparse patch specifically (§B) — worth understanding before trusting
  feature-space distance as a ground-truth epistemic proxy elsewhere in the
  project.

---

# Extension Round 2 — Scale-Free Epistemic Statistics, GradCos as a Main Result, a Decorrelated Two Moons Patch

Follow-up to the follow-up. `abs_entropy` for label noise is a strong,
reproducible aleatoric result — stable across GradDot/DualXDA, across
Fashion-MNIST/CIFAR-10, monotone in the noise-rate sweep, and scale-invariant
(immune to the `‖g(x)‖` confound above). The epistemic side hadn't had a fair
test yet: `mean_abs` was the only epistemic candidate tried, and it's exactly
the statistic Round 1 showed is contaminated by query gradient norm. This
round adds scale-free epistemic candidates and a Two Moons setting where
epistemic and aleatoric are decorrelated by construction. Code:
`experiments/exp_null_baselines/concentration_fmnist.py`,
`gradcos_posfrac_sweep.py`, `experiments/exp0_two_moons_clean/`. Everything
ran on CPU (the GradCos-sweep and concentration analyses reuse cached
tensors and required no compute; both GPUs were fully occupied by other jobs
for the Two Moons retraining, which is small enough — 10 tiny MLPs, 2000
points, 100 epochs — that CPU training took 24 seconds total).

## E. Top-k concentration / participation ratio — all 4 methods × 4 regions (Fashion-MNIST)

`participation_ratio = (Σ|s_i|)² / Σs_i²` (effective number of contributors,
∈ [1, N]) and `topk_concentration(k)` (fraction of `|attribution|` mass in
the k largest contributors) are both scale-free — invariant to the
`‖g(x)‖‖g(x_i)‖` confound entirely, unlike `mean_abs`. Computed on the
cached `(N_test, N_train=37200)` tensors, no retraining:

| Method | Region | PR | PR/N | top10 | top100 | top1000 | mean_abs | mean_abs_norm |
|---|---|---|---|---|---|---|---|---|
| GradDot | noisy | 9026 | 0.243 | 0.004 | 0.029 | 0.204 | 5.637 | 0.00255 |
| GradDot | sparse | 3832 | 0.103 | 0.024 | 0.136 | 0.426 | 3.823 | 0.00157 |
| GradDot | clean | 4382 | 0.118 | 0.027 | 0.158 | 0.444 | 3.286 | 0.00160 |
| GradDot | OOD | 5226 | 0.140 | 0.019 | 0.109 | 0.377 | 7.162 | 0.00182 |
| GradCos | noisy | 9464 | 0.254 | 0.002 | 0.020 | 0.176 | 0.114 | 0.00261 |
| GradCos | sparse | 8653 | 0.233 | 0.003 | 0.027 | 0.202 | 0.081 | 0.00249 |
| GradCos | clean | 9328 | 0.251 | 0.002 | 0.020 | 0.170 | 0.118 | 0.00257 |
| GradCos | OOD | 10470 | 0.281 | 0.003 | 0.023 | 0.164 | 0.052 | 0.00272 |
| **Influence** | **noisy** | **4141** | **0.111** | **0.025** | **0.099** | **0.289** | 534.1 | 0.00173 |
| **Influence** | **sparse** | **1261** | **0.034** | **0.073** | **0.216** | **0.540** | 437.1 | 0.00086 |
| Influence | clean | 1802 | 0.048 | 0.083 | 0.244 | 0.547 | 296.1 | 0.00095 |
| Influence | OOD | 1849 | 0.050 | 0.067 | 0.200 | 0.485 | 681.6 | 0.00100 |
| DualXDA | noisy | 5691 | 0.153 | 0.003 | 0.027 | 0.229 | 9.822 | 0.00203 |
| DualXDA | sparse | 1335 | 0.036 | 0.033 | 0.195 | **0.689** | 3.767 | 0.00095 |
| DualXDA | clean | 3037 | 0.082 | 0.031 | 0.170 | 0.490 | 6.476 | 0.00133 |
| DualXDA | OOD | 1845 | 0.050 | 0.014 | 0.105 | 0.643 | 2.193 | 0.00115 |

**Headline finding: participation ratio rescues EK-FAC Influence as a
sparse-support detector, even though its `abs_entropy` was reported
*inverted* in `results.md` (clean highest, not noisy) and its `mean_abs` was
confounded (OOD highest, per Round 1).** By participation ratio, Influence
gives the cleanest separation of any method in the whole table: noisy has by
far the *most* effective contributors (PR/N = 0.111, diffuse — the aleatoric
signature) while sparse has by far the *fewest* (PR/N = 0.034, only ~3.4% of
training points carrying any real weight — exactly the "sparse support"
signature the project set out to find), with `top100_concentration` more
than doubling from noisy (0.099) to sparse (0.216). Entropy missed this
because it's dominated by the long flat tail over 37k points; a statistic
that looks at the *shape of the top* of the distribution recovers the signal
entropy couldn't see.

GradDot and DualXDA show the same qualitative direction (sparse more
concentrated than noisy) but less cleanly — DualXDA's `top1000_concentration`
best separates sparse (0.689) from noisy (0.229), consistent with its
`mean_abs` epistemic ordering from `results.md`. **GradCos is flat across all
four concentration metrics** (PR/N 0.23–0.28 throughout) — consistent with
the earlier finding that GradCos entropy is near-maximal everywhere
(concentration-of-measure in cosine similarity space): normalizing per
training point removes concentration structure just as it removes scale, so
GradCos's genuine epistemic signal (§F below) has to come from sign, not
magnitude.

`mean_abs_normalized` (mean_abs divided by the attribution vector's own L2
norm — see §H) reorders regions relative to raw `mean_abs` for both GradDot
and Influence: e.g. for Influence, raw `mean_abs` ranks OOD (682) > noisy
(534) > sparse (437) > clean (296), but `mean_abs_normalized` ranks noisy
(0.00173) > OOD (0.00100) ≈ clean (0.00095) > sparse (0.00086) — noisy
becomes highest, matching the aleatoric hypothesis, once the OOD-inflating
scale confound is divided out.

## F. GradCos `pos_fraction` — elevated to a main result, with sweep monotonicity

Reused the noise-rate and sparse-fraction sweep data `ablation.py` already
computes for GradCos (previously only used for entropy plots) and pulled
`pos_fraction` for all three regions:

**Sparse-fraction sweep** (`noise_rate` fixed at 0.30) — `pos_fraction(sparse)`:

| sparse_fraction | 0.02 | 0.05 | 0.10 | 0.20 | 0.50 | 1.00 |
|---|---|---|---|---|---|---|
| pos_fraction (sparse) | 0.336 | 0.339 | 0.377 | 0.436 | 0.534 | 0.603 |
| pos_fraction (noisy) | 0.682 | 0.689 | 0.658 | 0.675 | 0.633 | 0.657 |
| pos_fraction (clean) | 0.661 | 0.676 | 0.687 | 0.641 | 0.624 | 0.573 |

**`pos_fraction(sparse)` rises monotonically across every single step of the
sweep — 5/5 increasing, Spearman ρ = 1.000** — as the sparse classes go from
2% to 100% of their original data. This is the same kind of evidence that
turned GradDot's `abs_entropy` into a real result in `results.md` (monotone
in the noise-rate sweep), now for the epistemic axis: as data density
increases, opposition from training data ("the model is being pulled toward
a prediction most training data argues against") relaxes monotonically
toward the ~0.6 baseline that noisy/clean sit at throughout.

**Noise-rate sweep** (`sparse_fraction` fixed at 0.10) — `pos_fraction(sparse)`
stays low and roughly flat (0.336 → 0.406, range 0.065) while
`pos_fraction(noisy)` drops substantially (0.744 → 0.597) as label noise
rises:

| noise_rate | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| pos_fraction (sparse) | 0.357 | 0.348 | 0.341 | 0.387 | 0.380 | 0.406 |
| pos_fraction (noisy) | 0.744 | 0.780 | 0.708 | 0.675 | 0.598 | 0.597 |

This confirms `pos_fraction(sparse)` is specifically responding to the
*epistemic* knob (sparse_fraction) and not just any knob — it stays in its
own low band throughout the aleatoric sweep, while noisy's `pos_fraction`
(interestingly, itself falls with more label noise — proponents/opponents
become more balanced as expected, but never crosses into sparse's range).
Plot: `results/exp_null_baselines/fmnist/gradcos_posfrac_sweep.png`.

**Together with §E, this is a genuine two-statistic answer to the research
question that doesn't route through `mean_abs` at all: `abs_entropy` (or,
better per §E, participation ratio) for aleatoric, `GradCos pos_fraction`
for epistemic-sparse, both scale-free, both monotone in their respective
sweeps, no Bayesian model required.** See §G below for where this picture
gets more complicated.

## G. Two Moons — a decorrelated patch, and what it reveals

The original `SPARSE_PATCH` (`x∈[0.6,1.4], y∈[-0.6,0.2]`) sits close to
where the two moons interleave. Direct inspection of
`make_moons(seed=42, noise=0.15)` confirms this: it is not a region where
aleatoric and epistemic uncertainty are cleanly decorrelated by
construction. The relocated patch (`x∈[-1.0,-0.4], y∈[0.6,1.1]`, the tip of
one arm) is verified 100% single-class and lies entirely outside the
`|x|<0.3` near-boundary band, giving a genuine construction-level split: a
`patch` zone with zero label ambiguity and a separate `boundary` zone
(`|x|<0.3`, excluding `patch`) with the real class overlap.

### The ensemble ground truth still doesn't decorrelate

| Zone | n | ensemble aleatoric | ensemble epistemic |
|---|---|---|---|
| in_dist | 15837 | 0.0578 | 0.0092 |
| **patch** | **594** | **0.0001** | **0.0000** |
| boundary | 3450 | 0.0544 | 0.0010 |
| ood | 2619 | 0.0781 | 0.0416 |

Spearman ρ(ensemble aleatoric, ensemble epistemic) over the full grid =
**0.975** — essentially unchanged from the entangled original patch. The
reason is informative: **the relocated patch reads as almost zero epistemic
uncertainty to the ensemble** (0.0000, vs. 0.0092 for ordinary in-distribution
points), because the tip of a moon's arm is trivially easy to extrapolate —
all 10 ensemble members agree confidently on the obvious class there even
with zero training points nearby, since the local decision surface is
smooth and unambiguous. This is itself a real finding, not a null result:
**"far from the boundary" and "easy to extrapolate" are confounded in Two
Moons's geometry just as strongly as "far from the boundary" and "class
overlap" were in the original patch placement.** A genuinely hard
sparse-support test needs a data gap in a region the model *can't* trivially
interpolate/extrapolate across — which a smooth 2-D synthetic manifold may
not offer without deliberately breaking that smoothness (e.g., a gap
straddling a local curvature change, or a higher-dimensional embedding where
"far from data" doesn't imply "locally simple").

### The attribution methods, evaluated on patch vs. boundary anyway

Despite the ensemble ground truth being uninformative at the patch, the
attribution methods can still be checked against the *construction* itself
(patch = pure sparse/no-overlap by design, boundary = pure overlap by
design), 100 sampled query points per zone:

| Method | Zone | entropy | pos_frac | mean_abs | mean_abs_norm | PR/N | top10 | top100 |
|---|---|---|---|---|---|---|---|---|
| GradDot | in_dist | 3.918 | 0.473 | 0.0658 | 0.00265 | 0.332 | 0.472 | 0.887 |
| GradDot | **patch** | 3.946 | **0.617** | **0.0000** | 0.00272 | 0.645 | 0.555 | 0.952 |
| GradDot | **boundary** | **4.371** | 0.477 | 0.0517 | 0.00344 | 0.032 | 0.418 | 0.917 |
| GradDot | ood | 3.544 | 0.447 | 0.0418 | 0.00250 | 0.431 | 0.400 | 0.783 |
| GradCos | in_dist | 7.069 | 0.746 | 0.2754 | 0.01684 | 0.530 | 0.018 | 0.168 |
| GradCos | **patch** | **6.851** | **0.869** | 0.2194 | 0.01495 | 0.415 | 0.022 | 0.202 |
| GradCos | **boundary** | **7.140** | 0.782 | 0.3130 | 0.01753 | 0.572 | 0.017 | 0.154 |
| GradCos | ood | 7.050 | 0.717 | 0.1756 | 0.01651 | 0.572 | 0.020 | 0.181 |
| DualXDA | in_dist | 3.600 | 0.510 | 0.1019 | 0.00312 | 0.018 | 0.394 | 1.000 |
| DualXDA | **patch** | **3.448** | 0.521 | **0.0669** | 0.00280 | **0.015** | **0.505** | 1.000 |
| DualXDA | **boundary** | **3.627** | 0.508 | **0.1121** | 0.00322 | 0.019 | 0.355 | 1.000 |
| DualXDA | ood | 3.599 | 0.508 | 0.1516 | 0.00312 | 0.018 | 0.396 | 1.000 |
| Influence | in_dist | 4.883 | 0.609 | 0.0847 | 0.00391 | 0.351 | 0.324 | 0.704 |
| Influence | **patch** | 5.018 | 0.679 | **0.0000** | 0.00420 | 0.652 | 0.335 | 0.797 |
| Influence | **boundary** | **5.378** | **0.738** | 0.0315 | 0.00483 | 0.055 | 0.283 | 0.691 |
| Influence | ood | 4.035 | 0.494 | 0.1252 | 0.00274 | 0.419 | 0.351 | 0.670 |

**DualXDA is the one method that gives a fully hypothesis-consistent
picture on the decorrelated patch**: entropy is lowest at patch (3.448) and
highest at boundary (3.627); `mean_abs` is lowest at patch (0.0669) and
highest at boundary (0.1121); `top10_concentration` is highest at patch
(0.505, most concentrated) and lowest at boundary (0.355, most diffuse).
Every one of these orderings matches the sparse-support-vs-aleatoric
hypothesis, on a patch now verified decorrelated by construction — the
strongest single confirmation of the three-way taxonomy in either round of
experiments.

**GradCos `pos_fraction` inverts relative to the Fashion-MNIST result.** On
FMNIST, sparse/OOD had the *lowest* `pos_fraction` (0.22–0.41, "opposition")
against noisy/clean's 0.67–0.77. Here, **patch has the *highest*
`pos_fraction` of any zone (0.869)** — the opposite direction. This is
consistent with the ensemble finding above: the patch is not a region of
genuine ambiguity or class-confusion, it's an easy, unambiguous extrapolation,
so what few training points remain nearby all agree with the prediction
(strong "proponent" consensus, not opposition). This sharpens what the
GradCos `pos_fraction` signal in §F is actually detecting: **not data
sparsity per se, but *class-confusable* sparsity** — training-data opposition
requires the model to be genuinely torn between plausible classes near the
query, which happens in FMNIST's 10-class setting when a class is
underrepresented or unseen, but not in a smoothly-extrapolable binary gap.
The `abs_entropy`-for-aleatoric / `pos_fraction`-for-epistemic two-statistic
story from §F should be scoped accordingly: it's a strong result for
multi-class settings with genuinely confusable neighbors, not a universal
signature of "far from training data."

`mean_abs=0.0000` and near-zero for GradDot and Influence at the patch is a
separate artifact worth flagging rather than a clean epistemic signal: the
query itself sits in an extremely low-loss, high-confidence region (the
model is trivially certain), so `‖g(x)‖` collapses toward zero regardless of
training-data density — the same query-norm confound from Round 1, now
acting in the opposite direction (query too *easy*, not too *hard*, still
drives the same statistic to near-zero). The unusually high `PR/N` at patch
for GradDot (0.645) and Influence (0.652) — nominally "diffuse," which would
misread as aleatoric — is likely a numerical artifact of computing a ratio of
near-zero, noise-dominated quantities rather than a real concentration
signal; DualXDA and GradCos, whose patch-zone scores don't collapse to zero,
give the more trustworthy concentration readings here.

## H. `mean_abs`, kept alongside its normalized version

Per the request to keep `mean_abs` in the record rather than deleting it,
every table in this round reports `mean_abs` next to `mean_abs_normalized =
mean(|s_i|) / ‖s‖₂` (§E's Fashion-MNIST table, §G's Two Moons table). The
honest reading across both: **normalizing away scale sometimes restores a
hypothesis-consistent ordering (Influence on FMNIST: OOD stops being
highest, noisy becomes highest) and sometimes doesn't fully fix it (GradDot
on FMNIST: OOD remains among the higher values even normalized, since some
of what's driving OOD's raw `mean_abs` is genuine profile *shape*, not only
overall scale)**. `mean_abs` is not simply "broken" — it's a superposition
of a real (if weak) shape signal and a dominant, confounding scale term; the
normalized version and the concentration metrics in §E are better at
isolating the former.

## Extension Round 2 — Summary

| Question | Finding |
|---|---|
| Does a scale-free concentration statistic recover the "sparse support" signal entropy missed? | **Yes, strongly for Influence** (PR/N: noisy 0.111 vs sparse 0.034; top100: 0.099 vs 0.216) and directionally for GradDot/DualXDA; GradCos stays flat (§E) |
| Does GradCos `pos_fraction` hold up as a real epistemic result under a sweep? | **Yes on Fashion-MNIST** — monotone in sparse_fraction (ρ=1.000), flat under the noise-rate sweep, i.e. axis-specific (§F) |
| Can Two Moons be redesigned so epistemic and aleatoric are decorrelated by construction? | **Partially.** The *construction* (patch vs. boundary) is now clean, but the *ensemble ground truth* still isn't informative at the patch — "far from data" and "easy to extrapolate" are confounded in this geometry (§G) |
| Does the two-signal claim (entropy/aleatoric, pos_fraction/epistemic) survive the decorrelated patch? | **DualXDA's entropy + mean_abs + concentration triad does. GradCos `pos_fraction` inverts** — it looks like it tracks class-confusable sparsity specifically, not data-gap sparsity in general (§G) |
| Is `mean_abs` worth keeping in the record? | **Yes, alongside its normalized version** — it's a mix of real shape signal and scale confound, and the two normalized/raw readings together are more informative than either alone (§H) |

**Overall**: the aleatoric side of the project is on solid ground —
`abs_entropy` (GradDot/DualXDA) is reproducible and monotone, and DualXDA
additionally reproduces the full three-way ordering (entropy, mean_abs,
concentration) cleanly even on the newly-decorrelated Two Moons patch. The
epistemic side is now a *positive but scoped* result rather than the open
question Round 1 left it as: participation ratio / top-k concentration
rescues Influence as a genuine sparse-support detector, and GradCos
`pos_fraction` is a real, monotone, scale-free epistemic-sparse signal on
Fashion-MNIST — but the Two Moons patch experiment shows this signal is
likely detecting *class-confusable* sparsity (a multi-class phenomenon)
rather than data-gap sparsity as such, which is a genuine scope boundary to
carry into the write-up rather than a contradiction to explain away.

---

## I. Does GradDot's `abs_entropy` inherit the gradient-norm confound?

Round 1 showed `mean_abs_graddot` is contaminated by the query-side gradient
norm `‖g(x)‖`. Since `abs_entropy` was reported throughout as the clean,
scale-invariant counterpart, it's worth checking directly whether the same
gradient-magnitude issue reaches it too, rather than assuming immunity.
Code: `experiments/exp_null_baselines/entropy_mechanism.py` (CPU only,
reuses the cached `attributions_{graddot,gradcos}.pt` tensors).

### The query-side norm cancels exactly — this part is provably clean

`abs_entropy` is computed on `p_i = |s_i| / Σ|s_i|`. Since
`GradDot_i = ‖g(x)‖ · ‖g(x_i)‖ · cos_i` and `‖g(x)‖` is the same constant
for every training point `i` at a fixed query, it divides out of `p_i`
exactly. In the specific sense that broke `mean_abs`, `abs_entropy` is not
infected — this is an algebraic fact, not an empirical one.

### But the training-side norm is a different story

`GradDot_i` still carries `‖g(x_i)‖`, a per-training-point term that
`abs_entropy` does *not* cancel. Isolating it directly: `ratio_i =
|GradDot_i| / |GradCos_i| = ‖g(x)‖ · ‖g(x_i)‖`. Since `‖g(x)‖` is constant
per query, `entropy(ratio)` for a given query equals the entropy of the pure
`‖g(x_i)‖` training-norm profile — i.e., what `abs_entropy` would read if
attribution depended only on training-point gradient magnitude and ignored
direction entirely.

| Region | entropy(GradDot) | entropy(GradCos) | entropy(train-norm-only) |
|---|---|---|---|
| noisy | 9.410 | 9.462 | 10.162 |
| sparse | 8.857 | 9.368 | 10.162 |
| clean | 8.692 | 9.318 | 10.162 |
| OOD | 8.989 | 9.490 | 10.162 |

**Region spread (max − min of region means): GradDot 0.718, GradCos 0.172
(4.2× smaller), train-norm-only 0.000002 (exactly flat).**

Two findings, and they point in different directions:

1. **The training-norm-only column is exactly constant across all four
   regions.** `‖g(x_i)‖` is a fixed property of the training set,
   independent of which query is being attributed — so on its own it cannot
   discriminate regions at all. This rules out the naive story ("noisy
   training points have high gradient norm and dominate the noisy-region
   attributions") — that mechanism provably contributes zero entropy signal
   by itself.

2. **But GradCos — pure `cos_i`, with both norms stripped — is nearly
   degenerate: a 0.172 spread vs. GradDot's 0.718, a 4.2× difference.**
   Neither norm alone carries discriminative power (query norm cancels
   exactly; training norm is literally constant), so the extra 0.55 nats of
   spread in GradDot has to come from the **interaction** between the two:
   which training points get weighted heavily by `‖g(x_i)‖` correlates
   differently with which points are cosine-aligned (`cos_i`), depending on
   the query's region. Most of `abs_entropy`'s actual discriminative power
   is riding on that magnitude × direction interaction — the pure-direction
   signal that's supposed to be doing the "counting engaged training points"
   work (per the metric's own docstring) barely discriminates region on its
   own (0.172 nats, most of it likely concentration-of-measure noise per the
   GradCos findings elsewhere in this document).

### Verdict

`abs_entropy(GradDot)` is **not infected the same way `mean_abs` was** — no
pure scale artifact; the query norm cancellation is exact and provable, and
a pure training-norm-only mechanism is provably incapable of producing the
region ordering on its own. But it is also **not the clean directional/count
signal its own documentation describes**: strip out magnitude (GradCos) and
the aleatoric separation nearly disappears. The entropy result is real and
reproducible (per the monotone noise-rate sweep in `results.md`), but it
gets most of its discriminative power from a magnitude-by-direction
interaction rather than from direction alone — a more fragile mechanism than
"many training points are genuinely relevant" suggests, and one worth
keeping in mind before treating `abs_entropy` as fully scale-immune. DualXDA
remains the method where this concern doesn't apply in the same way, since
its entropy is computed on dual coefficients in a bounded feature space
rather than raw gradient dot products.

---

# Round 3 — Iterative Critique Cycles: Per-Sample Discrimination, Cross-Dataset Robustness

Starting here, each section is one cycle of: critique the current findings →
design an experiment that tests the critique → run it (CPU where possible;
GPU only when a device was actually free — checked with `nvidia-smi` before
each cycle) → write up what changed. Code:
`experiments/exp_null_baselines/roc_discrimination.py`,
`auc_matrix.py`, and further scripts referenced per cycle.

## Cycle 1 — Critique: mean-difference tables can both overstate and hide real signal

**Critique.** Every table so far (`results.md`, Rounds 1–2) reports region
*means*. Two failure modes this misses: (a) a metric whose means look
unremarkably close together can still separate individual queries almost
perfectly if within-region variance is low; (b) a metric that looks
promising on one dataset might reverse direction on another, which a
single-dataset mean table can't catch. The first ROC-AUC spot-check (previous
turn) already found one instance of (a): `mean_abs(DualXDA)` for OOD hit
AUC=0.978 despite modest-looking means. This cycle systematizes that check —
full AUC matrix (5 metrics × 4 methods × 2 candidate regions × 2 datasets)
— to find out how much of the existing narrative survives.

**Experiment.** `auc_matrix.py`: per-sample AUC for every
(method, metric, region-vs-rest) combination the project has treated as a
candidate signal, computed independently on Fashion-MNIST and CIFAR-10 from
already-cached tensors (both GPUs were occupied by another job at the time;
this used only CPU and cached data — no GPU needed).

### Finding 1 — GradDot `pos_fraction(sparse)` was wrongly written off

`results.md`'s original Fashion-MNIST table reported GradDot `pos_fraction`
as ≈0.47–0.52 across all regions and concluded it was uninformative. The
per-sample AUC tells a different story:

| Method | Metric | Region | FMNIST AUC | CIFAR-10 AUC |
|---|---|---|---|---|
| **GradDot** | **pos_fraction** | **sparse** | **0.940** | **0.910** |

Despite region *means* differing by only ~0.05, GradDot `pos_fraction` for
sparse queries has low enough within-region variance that it separates
sparse from everything else almost perfectly, and this holds up on a second
dataset (Δ=0.030). This is a genuinely new positive finding the mean tables
missed entirely — a reminder that a "the means all look the same" verdict on
a bounded [0,1] statistic doesn't rule out strong discrimination.

### Finding 2 — DualXDA `abs_entropy` is the best aleatoric detector, and gets better on CIFAR

| Method | Metric | Region | FMNIST AUC | CIFAR-10 AUC |
|---|---|---|---|---|
| **DualXDA** | **abs_entropy** | **noisy** | 0.957 | **1.000** |
| GradDot | abs_entropy | noisy | 0.761 | 0.755 |
| Influence | abs_entropy | noisy | 0.842 | 0.680 (↓) |
| GradCos | abs_entropy | noisy | 0.567 | 0.505 (chance) |

DualXDA's entropy is not just "also positive" alongside GradDot's, as the
earlier framing implied — it's a near-perfect single-query classifier on
both datasets (Δ=0.043, both ends already near ceiling). GradDot's version
of the same idea is real but visibly weaker (~0.76, stable across datasets —
consistent, but a quarter of samples would be misclassified at the optimal
threshold). Influence's entropy — already flagged as "inverted" on CIFAR in
`results.md` — degrades from decent (0.842) to close to a coin flip (0.680)
moving datasets, confirming that instability is a real generalization
failure, not a one-off. GradCos's entropy is at chance on CIFAR (0.505),
fully consistent with the concentration-of-measure diagnosis from Round 2.

### Finding 3 — DualXDA `mean_abs(OOD)` and GradCos OOD signals are near-perfect and robust

| Method | Metric | Region | FMNIST AUC | CIFAR-10 AUC |
|---|---|---|---|---|
| **DualXDA** | **mean_abs** | **OOD** | 0.978 | **1.000** |
| GradCos | pos_fraction | OOD | 0.729 | 0.941 (↑) |
| GradCos | mean_abs | OOD | 0.937 | 0.851 |

DualXDA's `mean_abs` for OOD detection is essentially perfect on both
datasets. GradCos's OOD signals (`pos_fraction`, `mean_abs`) are strong on
both and, in the case of `pos_fraction`, get considerably stronger on
CIFAR-10 — the opposite of degrading, which is the best-case outcome for a
cross-dataset check.

### Finding 4 — Influence's concentration-based sparse-support signal does NOT generalize to OOD, and partially reverses

Round 2 (§E) celebrated `participation_ratio`/`top100_concentration` on
Influence as the cleanest sparse-support signal found. The AUC matrix shows
this is true for **sparse** specifically and *improves* on CIFAR, but fails
— and partly inverts — for **OOD**:

| Method | Metric | Region | FMNIST AUC | CIFAR-10 AUC |
|---|---|---|---|---|
| Influence | participation_ratio | sparse | 0.689 | **0.833 (↑)** |
| Influence | top100_concentration | sparse | 0.689 | **0.824 (↑)** |
| Influence | participation_ratio | ood | 0.558 | **0.143 (inverted)** |
| Influence | top100_concentration | ood | 0.546 | **0.160 (inverted)** |

On CIFAR-10, OOD queries under Influence actually have *higher*
participation ratio / lower concentration than in-distribution queries — the
opposite of the "sparse support" hypothesis's prediction for epistemic
queries in general. This only shows up because the AUC matrix tested sparse
and OOD *separately* rather than pooling them as "epistemic" (the FMNIST-only
`sparse vs. rest` check from the previous turn, AUC=0.689, was already diluted
by OOD behaving differently — see Signal 3 vs 3b in the previous turn's
results — and this cycle shows the dilution isn't just a nuisance, it's
hiding a direction reversal on the second dataset).

### Cycle 1 takeaway

**Sparse and OOD need different detectors — conflating them as one
"epistemic" bucket, as most of the write-up has done so far, is not just
imprecise, it hides a real generalization failure.** The best-supported
recipe after this cycle:

| Uncertainty type | Best detector | AUC (FMNIST → CIFAR-10) |
|---|---|---|
| Aleatoric (noise) | DualXDA `abs_entropy` | 0.957 → 1.000 |
| Epistemic-sparse | GradDot `pos_fraction`, or Influence `participation_ratio`/`top100_concentration` | 0.940→0.910 (GradDot); 0.689→0.833 (Influence PR) |
| Epistemic-OOD | DualXDA `mean_abs`, or GradCos `pos_fraction`/`mean_abs` | 0.978→1.000 (DualXDA); 0.729→0.941 (GradCos pos_frac) |

Influence's concentration metrics should be scoped to sparse-support
detection only, not used as a general epistemic detector — a correction to
Round 2's framing.

## Cycle 2 — Critique: every AUC so far is binary one-vs-rest; does anything solve the actual 4-way problem?

**Critique.** The project's real research question is "can attribution
distinguish aleatoric / epistemic-sparse / epistemic-OOD (/clean)" — a 4-way
discrimination — but every result to date, including all of Cycle 1, is a
binary one-vs-rest AUC. No single metric has been checked against the full
task. It's also unclear whether the Cycle-1 winners are redundant (all
picking up the same underlying signal) or complementary.

**Experiment.** `multiway_classifier.py`: build a 5-dimensional feature
vector per test query from the Cycle-1 winners — `dualxda_entropy`,
`graddot_pos_fraction`, `dualxda_mean_abs`, `gradcos_pos_fraction`,
`influence_participation_ratio` — standardize, and fit a multinomial logistic
regression with 5-fold stratified cross-validation (out-of-sample
predictions only, via `cross_val_predict`) to classify noisy/sparse/clean/OOD.
Compared against each single feature alone under the identical protocol.
CPU only, no GPU needed (cached tensors only).

### Result: the combination solves the 4-way task; no single feature does

| Dataset | Combined 5-feature accuracy | Combined macro-F1 | Best single feature | Best single accuracy |
|---|---|---|---|---|
| Fashion-MNIST | **0.905** | 0.905 | `dualxda_mean_abs` | 0.685 |
| CIFAR-10 | **0.985** | 0.985 | `gradcos_pos_fraction` | 0.835 |

(Chance level for balanced 4-way classification: accuracy = 0.25.)

Every individual feature, including the AUC≥0.94 stars from Cycle 1, tops
out at 40–74% accuracy on the full 4-way task (`influence_pr` alone is
barely above chance at 40.5%/CIFAR 52.0%) — because a strong one-vs-rest AUC
only proves a feature separates *one* region from the pool, not that it
resolves the other three from each other. The 5-feature combination reaches
90.5% (FMNIST) and 98.5% (CIFAR-10), a large jump over any single feature.
**This is the strongest, most direct confirmation yet of the "no single
method separates all three, but the metrics are complementary" framing from
the original `results.md` summary table — now quantified rather than
asserted.**

FMNIST confusion matrix (rows=true, cols=predicted):

| | noisy | sparse | clean | ood |
|---|---|---|---|---|
| noisy | 47 | 0 | 3 | 0 |
| sparse | 0 | 44 | 0 | 6 |
| clean | 8 | 0 | 42 | 0 |
| ood | 0 | 2 | 0 | 48 |

The residual errors are exactly where the rest of this document predicts
they'd be: noisy↔clean confusion (8 clean queries misread as noisy — the
aleatoric/clean boundary is the fuzziest one) and sparse↔ood confusion (6
sparse + 2 ood cross-labeled — consistent with Cycle 1's finding that sparse
and OOD are the two hardest-to-separate epistemic subtypes). CIFAR-10's
confusion matrix is nearly clean (3 total errors out of 200), with the same
qualitative pattern (errors cluster at clean/ood and sparse/ood, not at
noisy).

### Cycle 2 takeaway

A simple 5-feature combination of already-known, already-cheap signals
(no new attribution machinery, all reused from Cycle 1) turns four mediocre
single-axis detectors into a genuinely strong 4-way classifier. This is a
positive result worth foregrounding: **the practical answer to "can
attribution distinguish uncertainty types without a Bayesian model" is yes,
provided you use a small combination of scale-free statistics across
methods, not any single metric from any single method.**

## Cycle 3 — Critique: is the combination genuinely an ensemble, and does it generalize, or is it a per-dataset curve fit?

**Critique.** Cycle 2's headline (5 features beat any single feature) could
still hide two problems: the 90–98% accuracy might be carried by one
dominant feature with the other four along for the ride (making "combine 5
signals" a misleading framing), and — since a fresh classifier was refit
per dataset — nothing yet shows this is a real cross-architecture
uncertainty signature rather than two independent per-dataset curve fits
that happen to both work.

**Experiment.** `multiway_ablation_transfer.py`, two parts, both CPU-only,
reusing Cycle 2's feature extraction: (1) leave-one-feature-out ablation —
refit without each feature in turn, same 5-fold CV protocol; (2) cross-dataset
transfer — fit the classifier's weights on one dataset's (standardized)
features, freeze them, and evaluate directly on the other dataset's (its own)
standardized features, in both directions.

### Result 1 — The "ensemble" story holds on FMNIST but not on CIFAR-10

| Dataset | Full acc. | Drop `dualxda_entropy` | Drop `graddot_posfrac` | Drop `dualxda_meanabs` | Drop `gradcos_posfrac` | Drop `influence_pr` |
|---|---|---|---|---|---|---|
| FMNIST | 0.905 | −0.030 | −0.045 | −0.050 | **−0.075** | **+0.015** |
| CIFAR-10 | 0.985 | −0.015 | −0.015 | −0.025 | **−0.125** | 0.000 |

On **Fashion-MNIST**, four of the five features are genuinely load-bearing
(removing any one costs 3–7.5 points) — Cycle 2's "complementary ensemble"
framing holds up here. On **CIFAR-10**, only `gradcos_pos_fraction` is
load-bearing (removing it costs 12.5 points, more than 5× any other
feature); the other four barely matter, and `influence_participation_ratio`
contributes exactly nothing on either dataset (dropping it doesn't hurt on
CIFAR, and *helps* by 1.5 points on FMNIST — it's net noise in this
combination, not signal). **Correction to Cycle 2: the "no single method
wins, you need the ensemble" story is dataset-dependent — on CIFAR-10 it's
closer to "one strong metric (GradCos `pos_fraction`, standalone AUC 0.941
for OOD) does most of the work, and the rest is a modest polish," not a
balanced 5-way combination.**

### Result 2 — Cross-dataset transfer works, imperfectly, which is the informative outcome

| Direction | Accuracy | macro-F1 | (native within-dataset CV, for reference) |
|---|---|---|---|
| Fashion-MNIST → CIFAR-10 (frozen) | **0.805** | 0.802 | 0.985 |
| CIFAR-10 → Fashion-MNIST (frozen) | **0.715** | 0.688 | 0.905 |

A classifier fit entirely on Fashion-MNIST/MLP features, with no access to
CIFAR-10/ResNet-18 at all beyond having its own features standardized to the
same scale, still gets 80.5% accuracy on CIFAR-10's 4-way task (vs. 25%
chance, 98.5% native). The reverse direction gets 71.5% (vs. 90.5% native).
**Neither number is as high as the native fit, but both are far above
chance and not far below native performance** — this is the signature of a
real, transferable relationship between these five standardized statistics
and the underlying uncertainty type, not two unrelated per-dataset curve
fits that coincidentally both scored well. The gap between transfer and
native accuracy is exactly what you'd expect if part of the signal is
architecture-specific (scale, feature dimensionality, gradient geometry all
differ between the 2-layer MLP and ResNet-18) while part is a genuine,
transferable pattern.

### Cycle 3 takeaway

Cycle 2's result survives scrutiny but needs two corrections: (1) the
"ensemble" framing is FMNIST-specific — on CIFAR-10 it's really
GradCos `pos_fraction` carrying the result; (2) `influence_participation_ratio`,
despite being Cycle 1's headline sparse-support finding, contributes zero
net value inside this particular 5-feature combination (its information is
apparently redundant with the other four once they're combined, even though
it's a real standalone signal). And the combination's relationships transfer
across architectures at well above chance (71.5–80.5%), which is evidence the
signal is a real property of how these attribution methods respond to
uncertainty, not an artifact of any one dataset/model pairing.

## Cycle 4 — Critique: transfer between FMNIST and CIFAR-10 might just mean they share a construction, not that the signal is universal

**Critique.** Cycle 3's cross-dataset transfer (71.5-80.5% accuracy) is
encouraging, but Fashion-MNIST and CIFAR-10 in this project share far more
than "both are images": identical region-construction methodology (30%
label noise on 4 fixed classes, 90% subsampling on 2 fixed classes, 2
classes held out entirely as OOD), identical `N_TEST_PER_REGION=50`
protocol, same `src/metrics.py` code path. Transfer success here could mean
"the recipe captures something universal about uncertainty" or, just as
plausibly, "the recipe captures something specific to *this experimental
design*, reproduced identically on two image datasets." A real test needs a
domain that shares the *concept* (aleatoric/epistemic-sparse/OOD) but not the
construction.

**Experiment.** Two Moons (`experiments/exp0_two_moons_clean/`) is exactly
this: 2D synthetic input (not images), binary classification (not 10-class),
geometric region definitions (a relocated patch, a boundary band, an outer
ring) instead of class-membership constructions, and a completely different
architecture (2-64-64-2 MLP vs. ResNet-18/512-256 MLP). Extracted the same
5-feature vector per query on its four zones
(`extract_features_transfer.py`, CPU only -- Two Moons is tiny, ~30s total
including EK-FAC refits from cache), mapped zones to regions geometrically
(`patch->sparse`, `boundary->noisy`, `in_dist->clean`, `ood->ood`), and applied
the *frozen* FMNIST- and CIFAR-10-fitted classifiers from Cycle 3, plus a
Two-Moons-native 5-fold CV fit for reference (`transfer_to_twomoons.py`).

### Result: cross-domain transfer collapses to below chance; a native fit still works well

| Source of classifier | Accuracy on Two Moons | macro-F1 |
|---|---|---|
| Fashion-MNIST (frozen, no refit) | 0.062 | 0.070 |
| CIFAR-10 (frozen, no refit) | 0.175 | 0.175 |
| Two-Moons-native (own 5-fold CV) | 0.760 | 0.746 |
| (chance level, 4-way) | 0.25 | 0.25 |

Both frozen image-trained classifiers score below the 0.25 chance baseline on
Two Moons -- worse than random guessing, not just weak transfer. The
FMNIST-trained model over-predicts "sparse"/"ood" almost everywhere (e.g. 89
of 100 true-`clean` Two-Moons queries get called something else); CIFAR's
does similarly. **This directly contradicts the "genuine transferable
relationship" reading of Cycle 3** -- that transfer success was apparently
contingent on FMNIST and CIFAR-10 sharing the same construction recipe, not
on the 5 features encoding something domain-general.

But the same 5 features, refit natively on Two Moons alone, reach 76.0%
accuracy -- far above chance and not far below the native FMNIST/CIFAR
numbers (90.5%/98.5%). **The set of features is still useful across
domains; only the specific fitted linear boundary is not.** The Two-Moons
confusion matrix (noisy: 78/100 correct, sparse: 97/100, clean: 40/100,
ood: 89/100) shows the same qualitative weak point as FMNIST's own matrix --
clean is the hardest region to pin down, confused mostly with noisy -- a
reassuring bit of qualitative consistency riding on top of the quantitative
transfer failure.

### Cycle 4 takeaway

**Revise Cycle 3's conclusion: cross-architecture transfer of the fitted
classifier only works between datasets sharing the same region-construction
methodology, not across genuinely different uncertainty paradigms.** The
71.5-80.5% FMNIST<->CIFAR-10 transfer should be read as "these two setups are
more alike than they look, both being controlled class-membership
constructions on images," not as evidence of a universal 5-feature
uncertainty signature. What does generalize is the choice of which 5
statistics to compute -- refit per domain, they reach 76-98% across three
structurally unrelated settings -- so the practical recommendation from
Cycle 2 (use this small combination of scale-free statistics) survives, but
the stronger claim (the fitted classifier itself is portable) does not.

## Cycle 5 — Critique: is the Two Moons transfer failure just a scale-mismatch artifact?

**Critique.** Cycle 4 used `StandardScaler` (matches mean/std per feature
only) before applying the frozen classifier. If Two Moons' per-feature
distributions have a very different *shape* (skew, heavy tails, different
support) even after mean/std matching, a linear boundary fit on FMNIST's
z-scores could land in a nonsensical region of Two Moons' z-score space
without the underlying feature-to-uncertainty relationship actually being
different — a superficial representation problem, not the deeper claim Cycle
4 made.

**Experiment.** `transfer_quantile.py`: repeat all four transfer directions
(FMNIST↔CIFAR-10, FMNIST/CIFAR-10→Two Moons) using `QuantileTransformer`
(uniform and normal output) instead of `StandardScaler` — this matches the
*entire marginal distribution* per feature within each domain, not just its
first two moments, so it's a much more aggressive attempt to paper over
representation mismatch. CPU only.

### Result: quantile normalization doesn't rescue Two Moons transfer, and doesn't move FMNIST↔CIFAR transfer either

| Train → Test | standard | quantile (uniform) | quantile (normal) |
|---|---|---|---|
| FMNIST → Two Moons | 0.062 | 0.098 | 0.160 |
| CIFAR-10 → Two Moons | 0.175 | 0.135 (↓) | 0.117 (↓) |
| FMNIST → CIFAR-10 | 0.805 | 0.805 | 0.770 |
| CIFAR-10 → FMNIST | 0.715 | 0.730 | 0.725 |

Best case (FMNIST→Two Moons, quantile-normal) reaches 0.160 — still below
the 0.25 chance baseline. CIFAR→Two Moons actively gets *worse* under
quantile transforms. Meanwhile FMNIST↔CIFAR-10 transfer is essentially
unaffected by the choice of normalization (0.805/0.805/0.770 and
0.715/0.730/0.725) — it doesn't need rescuing, and quantile transforms don't
move it either way.

### Cycle 5 takeaway

**Confirms Cycle 4 rather than overturning it.** The Two Moons transfer
failure survives a much more aggressive normalization than the one that
produced it, ruling out "it's just a scale-mismatch artifact" as the
explanation. Combined with FMNIST↔CIFAR-10 transfer being indifferent to
normalization choice (that relationship is robust, not fragile), the
evidence now points cleanly at Cycle 4's reading: the fitted 5-feature
classifier encodes something specific to the class-membership-construction
paradigm shared by FMNIST and CIFAR-10, not a domain-general mapping from
these statistics to uncertainty type. This closes the transfer line of
inquiry — the recommendation stands at "reuse the feature *set*, refit per
domain," with no cheaper shortcut available.

## Cycle 6 — Critique: clean/noisy is the recurring confusion — is there an untested feature that fixes it?

**Critique.** Every confusion matrix so far (FMNIST-native, Two-Moons-native)
makes the same mistake: clean queries get misread as noisy. The 5-feature
set was chosen by one-vs-rest AUC, which is dominated by how well a feature
separates a region from *everyone else* — none of the 5 features were
selected for clean-vs-noisy discrimination specifically, so this gap isn't
surprising in hindsight. Is there an untested `(method, metric)` combination
that closes it?

**Experiment.** `clean_noisy_confusion.py`: computed direct clean-vs-noisy
AUC (not vs-rest) for every metric in `compute_all()` across all 4 methods
(20 combinations), then tested whether adding the best candidate(s) as a 6th
feature to the Cycle 2 vector improves 4-way CV accuracy and specifically
the clean/noisy confusion count. CPU only.

### Result: the top standalone candidate is redundant; a different one gives a real, modest gain

| Method/metric | Clean-vs-noisy AUC (standalone) | Effect as 6th feature |
|---|---|---|
| `dualxda/top100_concentration` | **0.979** | **No improvement** (acc 0.905→0.900, clean→noisy errors unchanged at 8) |
| `dualxda/participation_ratio` | 0.876 | not tested (same method as above) |
| `graddot/top100_concentration` | 0.946 | **acc 0.905→0.915, clean→noisy errors 8→6** |
| `graddot/top10_concentration` | 0.940 | acc 0.905→0.910, clean→noisy errors 8→7 |
| `influence/pos_fraction` | 0.874 | No improvement (acc 0.900, errors unchanged at 8) |

The best *standalone* clean-vs-noisy discriminator, `dualxda/top100_concentration`
(AUC=0.979 — better than any feature in Cycle 1's original one-vs-rest scan),
contributes **nothing** when added to the existing set, because DualXDA
already supplies two of the five features (`abs_entropy`, `mean_abs`) and
its concentration metrics are evidently redundant with those — the same
`influence_participation_ratio`-contributes-nothing pattern from Cycle 3,
now confirmed as a general phenomenon: **a feature's standalone AUC for the
specific confusion you're trying to fix does not predict whether it helps
in combination — what matters is whether it's redundant with features
already representing that method.** `graddot/top100_concentration` — a
weaker standalone signal (0.946) but from a method (GradDot) contributing
only one existing feature — gives a real, if modest, improvement: a 25%
relative reduction in clean→noisy errors (8→6) and a full accuracy point
gain (0.905→0.915).

### Cycle 6 takeaway

The clean/noisy gap is partially fixable (91.5% vs. 90.5%, not a dramatic
jump) with a 6th feature drawn from an *under-represented* method, not the
best standalone candidate. This reinforces Cycle 3's redundancy finding with
a cleaner, controlled comparison: pick additional features by which method's
signal is missing from the combination, not by standalone AUC ranking alone.

## Cycle 7 — Critique: was the 5-feature set ever close to optimal, or just the first thing that worked?

**Critique.** Cycles 2–6 treated the hand-picked 5-feature set (each
feature chosen for being a Cycle-1 one-vs-rest AUC winner) as the object of
study, patching it incrementally (Cycle 6 added a 6th feature; Cycle 3 found
one of the 5 is dead weight). None of this establishes whether 5
hand-picked features are even close to the best a systematic search would
find, or how small the feature set could get.

**Experiment.** `greedy_feature_selection.py`: greedy forward selection over
the *full* candidate pool — all 8 `compute_all()` metrics × 4 methods = 36
candidate features (vs. the 5 hand-picked ones) — adding, at each step,
whichever feature most improves 5-fold CV accuracy, until no candidate
improves it further. Run independently on Fashion-MNIST and CIFAR-10. CPU
only, no GPU (ran while a separate CPU/GPU-free `exp_binary` CIFAR job — see
Cycle 8 — trained in the background on the free GPU).

### Result: the hand-picked set was neither minimal nor close to optimal

| Dataset | Cycle 2 hand-picked (5 features) | Greedy search |
|---|---|---|
| Fashion-MNIST | 0.905 acc | **0.990 acc, 8 features** |
| CIFAR-10 | 0.985 acc | **0.995 acc, only 3 features** |

Greedy selection order:

- **FMNIST**: `dualxda/mean_abs` (0.685) → `graddot/pos_fraction` (0.800) →
  `gradcos/participation_ratio` (0.860) → `graddot/abs_entropy` (0.935) →
  `gradcos/mean_abs` (0.970) → `dualxda/participation_ratio` (0.980) →
  `graddot/participation_ratio` (0.985) → `gradcos/var_attribution` (0.990).
- **CIFAR-10**: `gradcos/pos_fraction` (0.835) → `dualxda/mean_abs` (0.930)
  → `gradcos/top10_concentration` (0.995) → *search stops, nothing else helps*.

Two things stand out. First, **GradCos is far more informative than any
prior round credited it with** — its `participation_ratio`, `mean_abs`,
`var_attribution`, and `top10_concentration` all get picked, on top of the
already-known `pos_fraction`. Every earlier round treated GradCos mainly as
"the method whose entropy is degenerate and whose `pos_fraction` carries
the epistemic signal" — the greedy search shows several of its *other*
statistics are independently useful once combined properly. Second, **neither
`dualxda/abs_entropy` (Cycle 1's best single aleatoric AUC, 0.957/1.000) nor
`influence/participation_ratio` (Cycle 1's headline sparse-support finding)
gets selected on Fashion-MNIST at all** — reconfirming, from a completely
different angle, Cycle 3's ablation finding that `influence_pr` is
redundant inside a good combination, and extending it to DualXDA's entropy:
a feature can be the best individual detector for its region and still be
strictly dominated by combinations of other features once you search
properly. On CIFAR-10, only 3 features are needed at all, beating even the
5-feature hand-picked accuracy (0.995 vs 0.985) — confirming Cycle 3's
finding that CIFAR-10 doesn't need much beyond `gradcos/pos_fraction` plus a
couple of cheap additions.

### Cycle 7 takeaway

**The specific 5 features used throughout Cycles 2–6 were a reasonable but
suboptimal starting guess, not a principled minimal set.** A systematic
search over the full metric space does substantially better with comparable
or fewer features, and its selections reweight the project's own read of
which methods matter: GradCos turns out to be the most broadly useful
method once its full metric set (not just `pos_fraction`) is considered, and
two features previously treated as marquee findings (DualXDA entropy,
Influence participation ratio) turn out to be replaceable inside a good
combination — real standalone signals, per Cycle 1, but not necessary ones.

## Cycle 8 — Critique: what actually are the newly-discovered GradCos metrics — signal or combination artifact?

**Critique.** Cycle 7's greedy search surfaced `gradcos/participation_ratio`,
`gradcos/mean_abs`, `gradcos/var_attribution`, and `gradcos/top10_concentration`
as useful, but never characterized them individually the way Cycle 1
characterized the original 5 — it's unclear whether these are real
standalone signals (like `dualxda/mean_abs`) or artifacts that only look
useful inside one particular greedy trajectory (a known risk of forward
selection — it can pick a mediocre feature just because it happens to
complement whatever's already selected).

**Experiment.** One-vs-rest AUC and region means for the four
greedy-selected GradCos metrics, both datasets. CPU only, cached tensors.

### Result: a genuine split — two are real standalone signals, one is a "pure combination" feature

| Metric | FMNIST AUC (sparse / ood) | CIFAR-10 AUC (sparse / ood) |
|---|---|---|
| `gradcos/mean_abs` | 0.598 / **0.937** | 0.796 / **0.851** |
| `gradcos/var_attribution` | 0.567 / **0.932** | 0.789 / 0.848 |
| `gradcos/top10_concentration` | 0.721 / 0.714 | 0.803 / 0.833 |
| `gradcos/participation_ratio` | 0.622 / 0.634 | 0.520 / 0.532 (≈chance) |

`mean_abs` and `var_attribution` are real, strong standalone OOD detectors
(consistent with — and nearly identical to — the Cycle 1 `gradcos/mean_abs`
finding; `var_attribution` tracks `mean_abs` closely, unsurprising since
both summarize the spread of a roughly zero-centered profile).
`top10_concentration` is a solid, moderate all-around detector on both axes.

**`gradcos/participation_ratio`, though picked 3rd in the FMNIST greedy
search (raising accuracy from 0.800 to 0.860, a real +0.06 gain), is barely
above chance as a standalone one-vs-rest detector (0.622/0.634 on FMNIST,
essentially exactly chance at 0.520/0.532 on CIFAR-10).** This is the
mirror image of Cycle 6's finding (a feature can have great standalone AUC
and be useless in combination) — here a feature with unremarkable standalone
AUC is genuinely useful in combination, presumably because it encodes
information along a different axis of the 4-way problem than the marginal
noisy/sparse/clean/ood split (likely helping specifically with pairwise
confusions the vs-rest AUC framing doesn't isolate, in the same spirit as
Cycle 6's clean-vs-noisy scan). It is not an artifact of one specific greedy
path if this is the mechanism, but it can't be verified as "real" using the
one-vs-rest framing alone — this is a limitation of every AUC number
reported so far, including the original Cycle 1 matrix.

### Cycle 8 takeaway

The greedy search's picks are mostly real, characterizable standalone
signals (`mean_abs`, `var_attribution` — both strong OOD detectors nearly
identical in behavior; `top10_concentration` — solid moderate detector), plus
one (`participation_ratio`) that is a genuine "combination-only" feature:
weak or absent marginal signal, real conditional value. **One-vs-rest AUC,
used throughout Cycles 1 and this cycle, systematically under-values
features whose contribution is to resolving a *specific pairwise*
confusion rather than separating one region from the rest — a blind spot
worth flagging for any future metric search in this project.**

## Cycle 9 — Critique: does the improved (greedy) recipe transfer better than the hand-picked one?

**Critique.** Cycles 3–5 established that the hand-picked 5-feature
classifier transfers moderately between FMNIST and CIFAR-10 (71.5–80.5%).
Cycle 7 found a better, smaller CIFAR-10 recipe (3 features, 0.995 native
accuracy) and a larger, better FMNIST recipe (8 features, 0.990 native
accuracy). Does either transfer differently than the original hand-picked
set — does a more essential, less redundant feature set transfer better (less
overfitting to spurious per-dataset correlations) or worse (less redundancy
to fall back on when some features don't carry over)?

**Experiment.** `greedy_transfer.py`: build each greedy recipe's exact
feature set on *both* datasets, fit on one, freeze, evaluate on the other —
same protocol as Cycles 3–5. CPU only.

### Result: smaller is not uniformly better — it depends on direction

| Recipe | FMNIST→CIFAR-10 | CIFAR-10→FMNIST |
|---|---|---|
| Hand-picked 5-feature (Cycle 3) | 0.805 | 0.715 |
| FMNIST greedy 8-feature | **0.820** | **0.755** |
| CIFAR-10 greedy 3-feature | **0.925** | **0.635** |

The FMNIST-derived 8-feature recipe transfers slightly *better* than the
hand-picked set in both directions (0.820/0.755 vs 0.805/0.715) — a larger,
more method-diverse feature set (drawing on all four attribution methods,
several GradCos statistics) appears to be more transfer-robust, not less.

The CIFAR-derived 3-feature recipe is the more interesting case: applying
FMNIST-fitted weights to it scores *very* well on CIFAR-10 (0.925, better
than any other transfer number in this project), but the reverse — CIFAR-fit
weights evaluated on FMNIST — drops to 0.635, *worse* than the original
5-feature hand-picked transfer (0.715). The 3-feature recipe leans heavily
on `gradcos/pos_fraction` and `gradcos/top10_concentration` (per Cycle 3's
ablation, `gradcos/pos_fraction` alone is responsible for most of CIFAR-10's
accuracy); with only 3 features and little redundancy, a classifier fit on
CIFAR-10's particular feature geometry has nothing to fall back on when that
geometry doesn't carry over to FMNIST as cleanly.

### Cycle 9 takeaway

**Feature-set size trades off against transfer robustness in a
direction-dependent way.** A larger, method-diverse feature set (FMNIST's 8
greedy features) transfers a little better than a smaller hand-picked one in
both directions — redundancy across methods helps. A very small, minimal set
optimized for one dataset's idiosyncrasies (CIFAR's 3 greedy features, two of
which are GradCos-derived) can transfer *exceptionally* well in the direction
that happens to suit it (FMNIST→CIFAR: 0.925) and *worse* than the baseline
in the other (CIFAR→FMNIST: 0.635) — minimality that improves native
accuracy is not free, and the practical recommendation is to prefer the
larger, more diverse recipe (FMNIST's 8-feature set) if transfer robustness
matters, even though the minimal CIFAR-specific set is the single best
native classifier found in this project.

## Cycle 10 — Critique: does the GradCos ground-truth-label signal (found only on FMNIST binary) replicate on CIFAR-10/ResNet-18?

**Critique.** An open question flagged repeatedly in this document: the
`exp_binary` FMNIST results (GradCos `topk_purity`/`prop_imbalance`
collapsing for a mislabeled sub-class, rising for a data-starved one, using
true ground-truth sub-class labels rather than region proxies) were never
checked on CIFAR-10/ResNet-18. `exp_binary/cifar` was believed unrun.

**What actually happened.** Attempting to launch the CIFAR noise sweep on
the free GPU (`cuda:1`) revealed the data already existed — file timestamps
show it was computed in an earlier session (2026-04-14), several months
before this one, and never analyzed or written up. The freshly-launched
background job was therefore redundant; it eventually crashed on a
kronfluence out-of-memory error (`RuntimeError: No executable batch size
found, reached zero`) partway through, but did not overwrite or corrupt the
pre-existing complete results (verified: all 6 noise-sweep and 10
subset-sweep level directories have their full 9 files each, with the older
timestamps intact). No further GPU work was needed — the analysis below
uses the pre-existing data via
`experiments/exp_binary/analyze_new_metrics.py`.

### Result: the signal replicates, with near-perfect monotonicity on the noise axis

**Noise sweep** (sub-class B progressively mislabeled, GradCos):

| noise_rate | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| `topk_purity(B)` | 0.980 | 0.827 | 0.755 | 0.689 | 0.617 | 0.560 |
| `topk_purity(A)` (clean, reference) | 0.926 | 0.920 | 0.923 | 0.871 | 0.883 | 0.881 |
| `prop_imbalance(B)` | 0.616 | 0.425 | 0.242 | 0.121 | 0.065 | 0.039 |

`topk_purity(B)` falls monotonically at **every single step** (Spearman
ρ = **−1.000**, perfect rank correlation) while `topk_purity(A)` stays
roughly flat (0.87–0.93). `prop_imbalance(B)` shows the same perfect
monotone collapse (ρ = −1.000), moving from strongly proponent-dominated
(0.616) toward near-perfect balance (0.039) as B's labels get corrupted —
this is the CIFAR-10/ResNet-18 analogue of the FMNIST result
(`topk_purity(B)`: 0.933→0.481; `prop_imbalance(B)`: 0.32→−0.03), on a
completely different architecture and a real (not held-out-class) dataset.

**Subset sweep** (sub-class D progressively gets more data, GradCos):

| subset_frac | 0.1 | 0.2 | ... | 0.7 | 0.8 | 0.9 | 1.0 |
|---|---|---|---|---|---|---|---|
| `topk_purity(D)` | 0.799 | 0.810 | ... | 0.915 | 0.831 | 0.872 | 0.898 |
| `prop_imbalance(D)` | 0.314 | 0.297 | ... | 0.409 | 0.377 | 0.414 | 0.392 |

Both metrics rise with more data (Spearman ρ = **0.79** for `topk_purity`,
**0.72** for `prop_imbalance`) — noisier than the noise-axis result (as it
was on FMNIST too — the subset sweep was always the weaker of the two) but
clearly directional and consistent with FMNIST's own subset sweep
(`topk_purity(D)`: 0.776→0.921, `prop_imbalance(D)`: 0.155→0.325).

### A DualXDA anomaly worth flagging, not chasing further

DualXDA's `topk_purity` for sub-class D collapses to 0.04–0.12 across
*every* subset-sweep level (vs. 0.88–0.96 for A/B/C, and vs. GradDot/GradCos/
Influence's D purity of 0.2–0.9) — a much starker, more consistent failure
than anything seen on FMNIST. Since `topk_purity` checks whether DualXDA's
top-50 attributors share the *test point's binary label*, this says DualXDA's
dual-SVM decomposition for the sparse sub-class draws its heaviest weight
from the *opposite* binary class almost every time — a distinct, sharper
failure mode than the ≈0 (balanced) `prop_imbalance` degeneracy documented
in Round 1 §C. Left as an open item; not chased further this cycle.

### Cycle 10 takeaway

**The GradCos ground-truth-label opposition/purity signal is confirmed on
a second architecture (ResNet-18) and a second dataset (CIFAR-10), with the
noise-axis result reaching perfect rank correlation.** This closes one of
the longest-standing open items in this document and is the single most
unambiguous positive replication found across all ten cycles — a real,
scale-free, architecture-independent signal for exactly the two things this
project set out to detect (label noise and data scarcity), measured against
true labels rather than region proxies.

## Cycle 11 — Critique: the DualXDA anomaly from Cycle 10 was flagged, not explained — is it real?

**Critique.** Cycle 10 flagged DualXDA `topk_purity(D)` collapsing to
0.04–0.12 (vs. 0.88–0.96 for A/B/C) as "a distinct, sharper failure mode"
without checking the mechanism. Given Round 1 §C already found DualXDA's
`pos_fraction` degeneracy is a real mathematical artifact (massive
cancellation) rather than a meaningful property, the same caution applies
here — is this actually about DualXDA's epistemic behavior on sub-class D,
or is it another measurement artifact?

**Experiment.** Direct inspection of the raw DualXDA attribution vectors for
individual D and A test queries: fraction of nonzero entries, and the sign
composition of the "top-50 by \|attribution\|" set the `topk_purity` metric
uses. CPU only, cached tensors.

### Result: a tie-breaking artifact under extreme sparsity, not a real epistemic signal

For both an A query and a D query, only **0.03% of the 18,000 training
points have nonzero DualXDA attribution** (≈5–6 active points) — DualXDA's
well-established sparsity, equally extreme for both sub-classes, not
something specific to D. But `topk_purity` looks at the **top 50** \|attribution\|
values, so with only ~5–6 genuinely nonzero entries, **44–45 of the "top 50"
are exact zeros**, and `torch.topk`'s tie-breaking returns the *lowest
training-set index* among ties first. Since `BinarySubclassDataset`
constructs its training set with all binary-label-0 sub-classes (A, B, C)
before all binary-label-1 sub-classes (D, E, F), the zero-tied "top 50" is
dominated by early-index (label-0) points **regardless of the query** —
explaining exactly the observed pattern: near-perfect purity for A/B/C
queries (their true label matches what tie-breaking always returns) and
near-zero purity for D/E/F queries (their true label is the opposite of
what tie-breaking always returns).

**This is not a finding about DualXDA's epistemic behavior on sparse
sub-classes — it's an artifact of computing a top-50 metric on a vector
that is 99.97% exact zeros, interacting with training-set construction
order.** It doesn't invalidate DualXDA's other results in this document
(which rely on `mean_abs`/`abs_entropy`/full-vector `participation_ratio`,
not top-k selection under this degree of sparsity), but it does mean
`topk_purity` specifically should not be trusted for any method whose
attribution vectors are this sparse without first checking the nonzero
count against k.

### Cycle 11 takeaway

**Resolved, not a real anomaly.** Consistent with Round 1's DualXDA
`pos_fraction` finding, this is a second instance of the same broader
lesson: DualXDA's extreme attribution sparsity breaks metrics that assume a
meaningful ranking or non-degenerate mass distribution, and any such metric
needs a sparsity check before being trusted for this method. `topk_purity`
joins `pos_fraction`/`prop_imbalance` on the list of statistics that are
structurally unreliable for DualXDA specifically, for related but distinct
mathematical reasons (cancellation vs. tie-breaking).

## Cycle 12 — The long-deferred EK-FAC damping sweep

**Critique.** Round 1's "Suggested follow-ups" flagged the EK-FAC damping
sweep as the obvious mechanism test for Influence's inverted `abs_entropy`
ordering, and it sat untested through every subsequent round.

**Experiment.** kronfluence's damping lives in `ScoreArguments.damping_factor`
(default 1e-8), applied at score-computation time — separate from EK-FAC
factor fitting — so the already-cached factors in `results/exp1_fmnist/cache`
could be reused directly. Recomputed pairwise scores for 20 noisy + 20 clean
FMNIST test queries at `damping_factor ∈ {1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1,
100}` — seven orders of magnitude — and tracked `abs_entropy(noisy)` vs.
`abs_entropy(clean)` at each value. CPU only (`ekfac_damping_sweep.py`).

### Result: damping does not explain the entropy behavior — it's essentially inert

| damping_factor | entropy(noisy) | entropy(clean) | noisy > clean? |
|---|---|---|---|
| 1e-10 | 9.179 | 8.431 | yes |
| 1e-8 (default) | 9.181 | 8.165 | yes |
| 1e-6 | 9.250 | 8.194 | yes |
| 1e-4 | 9.269 | 8.356 | yes |
| 1e-2 | 9.274 | 8.359 | yes |
| 1 | 9.274 | 8.359 | yes |
| 100 | 9.274 | 8.359 | yes |

Across seven orders of magnitude, `noisy > clean` holds throughout, and the
gap barely moves (0.75–1.1 nats) — the entropy values are essentially flat
past `damping_factor ≈ 1e-2` and never come close to flipping. **Damping
regularization is not the mechanism behind whatever is unstable about
Influence's entropy ordering.**

**Important scope limitation**: this test bed (the currently-cached
`exp1_fmnist` factors, from the FMNIST-with-OOD "Experiment 1 Updated"
setup) already has `noisy > clean` at the default damping — it was never
inverted here to begin with (consistent with `results.md`'s own report for
this specific experiment). The clearest *documented* inversions
(`results.md`'s original 3-way FMNIST experiment, and CIFAR-10, both
showing `clean > noisy`) use different cached factors not available without
a fresh EK-FAC fit. This cycle answers "does damping explain FMNIST's
(already correct) ordering" (no, it's damping-invariant) but not "would
damping fix CIFAR-10's inverted ordering" — that remains genuinely open,
now for lack of the right cache rather than lack of trying.

### Cycle 12 takeaway

The long-deferred damping hypothesis is **ruled out as the mechanism**,
at least for the setting it could be tested on without a fresh EK-FAC fit —
entropy is damping-invariant across seven orders of magnitude. Whatever
causes Influence's entropy ordering to vary across the project's different
experiments (correct on FMNIST-with-OOD, inverted on the original FMNIST
3-way setup and on CIFAR-10) is not curvature regularization strength; it's
more likely tied to the specific dataset/architecture/region-construction
combination, consistent with Cycle 1's finding that Influence's entropy AUC
itself degrades from 0.842 (FMNIST) to 0.680 (CIFAR-10) — an architecture-
or dataset-dependent instability, not a single tunable knob.

## Cycle 12b — Completing the damping sweep on CIFAR-10 (the setting that actually showed inversion) — and finding something more interesting

**Follow-up experiment.** CIFAR-10's EK-FAC factors are also cached
(`results/exp1_cifar10/cache`), so the damping sweep from Cycle 12 was
repeated there — the dataset `results.md` explicitly reports as showing the
inversion ("Entropy again inverted (clean highest)"). Used the free GPU
(`cuda:1`; `cuda:0` was at 100% from another job) since ResNet-18 score
computation is heavier than the FMNIST MLP case
(`ekfac_damping_sweep_cifar.py`).

### Result: no inversion at any damping value — but also no inversion in the current cached data at all

| damping_factor | entropy(noisy) | entropy(clean) | noisy > clean? |
|---|---|---|---|
| 1e-10 | 8.637 | 8.610 | yes |
| 1e-8 (default) | 8.838 | 8.718 | yes |
| 1e-6 | 8.995 | 8.788 | yes |
| 1e-4 | 9.162 | 8.926 | yes |
| 1e-2 | 9.175 | 8.918 | yes |
| 1 | 9.169 | 8.913 | yes |
| 100 | 9.171 | 8.926 | yes |

`noisy > clean` holds at every damping value — no inversion, same
conclusion as Cycle 12's FMNIST test. But this used a fresh N=15 subsample
with different RNG-consumed indices than the original N=50. Checking
directly against the **exact cached tensors** the `results.md` CIFAR-10
table itself was built from (`attributions_influence.pt`, N=50 per region)
resolved the discrepancy — and it's not what Cycle 12 assumed:

| Region | noisy | sparse | clean | ood |
|---|---|---|---|---|
| Currently cached (N=50) | **8.831** | 8.527 | 8.650 | 8.936 |
| `results.md`'s documented 3-way table | 8.75 | 8.63 | **8.82** | *(no OOD column — different, earlier experiment)* |

**The currently cached CIFAR-10 attribution tensors do not show the
inversion `results.md` documents at all** — `noisy` (8.831) is clearly
above `clean` (8.650) in the data now on disk. The `results.md` numbers
(8.75/8.63/8.82, clean highest) come from a different, earlier experiment
run — a 3-region table without an OOD column, versus the current cache's
4-region structure — using a different trained model checkpoint (the
current `model.pt` is dated 2026-04-10, epoch 35, test_acc=84.8%,
consistent with the later OOD-extended experiment, not the original one the
inverted numbers were reported for).

### Cycle 12b takeaway

**The "EK-FAC entropy inversion" is not a fixed, reproducible property of
Influence on CIFAR-10 — it is sensitive to which specific trained model
checkpoint / experiment run you happen to be looking at.** The version of
the experiment currently on disk shows the *correct* ordering
(noisy > clean); an earlier version of the same experimental design,
whose numbers are preserved in `results.md`, showed the *inverted* one, by
a small margin (0.07 nats — well within the kind of run-to-run variance a
single retrained model could produce). This reframes the entire "EK-FAC
entropy inversion" finding: rather than a robust structural failure mode
of curvature-preconditioned influence functions (which the damping sweep
correctly ruled out as the mechanism), it looks more like a fragile,
small-magnitude effect that can flip sign between training runs — a much
weaker and more report-specific claim than `results.md`'s "consistently
inverted... requires further investigation" framing suggested. Combined
with Cycle 1's AUC finding (0.842 FMNIST → 0.680 CIFAR-10, still above
chance, never actually inverted in the one-vs-rest sense), the accumulated
evidence across this document no longer supports "Influence's entropy is
inverted on CIFAR-10" as a reliable finding at all.

## Cycle 13 — Critique: is the whole CIFAR-10 experiment a rerun, or is Influence uniquely unstable?

**Critique.** Cycle 12b showed the currently-cached Influence numbers don't
match `results.md`'s documented (inverted) ones. Before concluding
Influence specifically is fragile across reruns, it's worth checking
whether *all four methods'* cached numbers drifted from `results.md` by a
similar amount — if so, this is just "the experiment was rerun with OOD
added and everything shifted a little," not evidence Influence in
particular is unusually unstable.

**Experiment.** Compared the currently-cached GradDot entropy/`mean_abs`
means against `results.md`'s original 3-region GradDot (last-layer) table.
CPU only, cached tensors.

### Result: GradDot drifted much less than Influence did

| Region | GradDot entropy (then → now) | GradDot mean_abs (then → now) | Influence entropy (then → now) |
|---|---|---|---|
| noisy | 8.90 → 8.913 (Δ 0.01) | 0.180 → 0.217 (Δ 0.04) | 8.75 → 8.831 (Δ 0.08) |
| sparse | 8.58 → 8.670 (Δ 0.09) | 0.123 → 0.164 (Δ 0.04) | 8.63 → 8.527 (Δ −0.10) |
| clean | 8.73 → 8.653 (Δ −0.08) | 0.012 → 0.033 (Δ 0.02) | **8.82 → 8.650 (Δ −0.17)** |

GradDot's numbers drift by 0.01–0.09 between the two experiment versions —
small, consistent with ordinary resampling/retraining noise, and its
region *ranking* is essentially unchanged (noisy highest or tied-highest in
both). Influence's `clean` entropy alone drifted by 0.17 — roughly 2× the
largest GradDot drift — and that single shift is what flips the
noisy-vs-clean ordering. **This is not just "the whole experiment moved" —
Influence's entropy is disproportionately volatile compared to GradDot's
under the same rerun**, corroborating Cycle 1's independent finding that
Influence's entropy AUC degrades more across dataset changes than any other
method's.

### Cycle 13 takeaway

Confirms and sharpens Cycle 12b: the CIFAR-10 experiment as a whole was
rerun (small drift is universal), but Influence's entropy is the
outlier in how much it moved — consistent with a real, if hard to fully
explain, run-to-run fragility specific to EK-FAC's entropy signal, not
merely an artifact of comparing two different experiment versions. The
practical implication for the write-up: report Influence entropy results
with wider uncertainty bars (or a multi-seed average) before treating any
single ordering as a finding — a caveat that applies to `results.md`'s
original inversion claim and, by the same logic, to this document's own
single-run Influence numbers throughout.

## Cycle 14 — Critique: is the run-to-run volatility specific to entropy, or does it hit every metric equally?

**Critique.** Cycle 13 showed Influence's `abs_entropy` drifted more than
GradDot's across the CIFAR-10 experiment rerun, but only checked one
metric. Given this document's entire throughline is that scale-based
statistics (`mean_abs`) are more confound-prone than bounded/shape-based
ones (`pos_fraction`), the natural next question is whether that same split
predicts *which* statistics are volatile across reruns, not just which are
confounded by query norm within a single run.

**Experiment.** Compared `results.md`'s documented CIFAR-10 3-way Influence
table (`mean_abs`, `pos_fraction`) against the current cache's values,
the same "then vs. now" comparison as Cycle 13, extended to two more
metrics. CPU only.

### Result: `mean_abs` swings wildly; `pos_fraction` barely moves at all

| Region | `mean_abs` (then → now) | relative change | `pos_fraction` (then → now) | absolute change |
|---|---|---|---|---|
| noisy | 782.7 → 734.7 | −6% | 0.510 → 0.515 | +0.005 |
| sparse | 783.6 → 912.9 | +16% | 0.443 → 0.439 | −0.004 |
| clean | **57.5 → 245.8** | **+327%** | 0.546 → 0.531 | −0.015 |

`pos_fraction` is essentially invariant across the rerun (max drift 0.015,
on a [0,1] scale) — a genuinely stable statistic. `mean_abs` swings by up
to **4.3×** for the same region between runs — an order of magnitude more
volatile than `abs_entropy`'s already-elevated drift from Cycle 13. This is
exactly the scale-vs-shape split this document has argued for since Round 1
(`mean_abs` tracks query/model-dependent gradient magnitude; `pos_fraction`
is a bounded ratio largely insulated from it) — but demonstrated here along
a completely different axis (run-to-run stability across a model retrain)
rather than region discrimination within one run.

### Cycle 14 takeaway

**The scale-vs-shape distinction predicts run-to-run reproducibility, not
just within-run confounding.** Any result in this project (or `results.md`)
built on `mean_abs` — including the CIFAR-10 OOD-detection numbers praised
as strong in Cycle 1 (DualXDA `mean_abs`, AUC 0.978→1.000) — should be read
as potentially checkpoint-specific until re-verified across at least a
second training seed; results built on `pos_fraction`-family statistics are
comparatively safe to trust from a single run. This is a concrete,
actionable methodological recommendation for any future extension of this
project: **always report scale-based metrics across multiple training
seeds, and treat single-run scale-based numbers as provisional.**

## Cycle 15 — A controlled cross-seed test of Cycle 14's hypothesis

**Critique.** Cycle 14's "then vs. now" comparison was suggestive but
confounded — the two CIFAR-10 experiment versions differed in more than
just the trained checkpoint (region construction changed too, with OOD
added). A clean test needs two models that differ *only* in random training
seed, everything else held fixed.

**Experiment.** Two Moons' 10-member ensemble (`experiments/exp0_two_moons_clean/checkpoints/model_{0..9}.pt`)
already provides exactly this: 10 independently-trained MLPs, identical
architecture, identical data. Reran the full zone-level attribution pipeline
on `model_1` (fresh DualXDA SVM fit, fresh EK-FAC factor fit — both keyed by
model identity, so computed into a separate cache) and compared every metric
against the existing `model_0` results from Round 2 §G, zone by zone.
CPU only (`experiments/exp0_two_moons_clean/evaluate_seed1.py`).

### Result: `mean_abs` is 9–40× less reproducible than `pos_fraction`, controlling for everything else

| Method | Metric | Mean relative drift across 4 zones (model_0 vs. model_1) |
|---|---|---|
| DualXDA | `mean_abs` | **28.45%** (patch alone: 82.1%) |
| DualXDA | `abs_entropy` | 1.93% |
| DualXDA | `pos_fraction` | **0.71%** |
| GradCos | `mean_abs` | **11.00%** |
| GradCos | `abs_entropy` | 1.14% |
| GradCos | `pos_fraction` | **1.24%** |

With every other variable held fixed (architecture, data, hyperparameters —
only the random training seed differs), `mean_abs` drifts by 11–28% on
average and by as much as 82% in a single zone (DualXDA at the sparse
patch), while `pos_fraction` and `abs_entropy` both stay within ~1–2% for
both methods. This is the clean version of Cycle 14's result — no longer
confounded by comparing two different experimental setups, just ten minutes
of reusing already-trained ensemble members.

### Cycle 15 takeaway

**Confirmed under a controlled comparison: `mean_abs` is fundamentally less
reproducible across training runs than bounded, ratio-based statistics,
for at least two different attribution methods.** This closes the loop
opened in Cycle 14 and hardens the recommendation: any single-seed result
in this project built on `mean_abs` (which includes several of the
document's headline numbers — DualXDA `mean_abs` for OOD detection, GradDot/
Influence `mean_abs` throughout Round 1) should be treated as an estimate
with a wide, metric-specific error bar, not a point value — while results
built on `pos_fraction`, `abs_entropy`, or other bounded/normalized
statistics are comparatively trustworthy from a single run. Given how many
of this project's strongest claims (Cycle 1's AUC winners in particular)
rest on `mean_abs`, a full multi-seed re-verification of those specific
numbers would be the natural next major undertaking, larger in scope than
a single cycle.
