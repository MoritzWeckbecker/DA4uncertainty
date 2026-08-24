# DA4Uncertainty — Overview

## What this project is

An empirical investigation into whether **data attribution** methods (which
score how much each training example influenced a given prediction) can
substitute for Bayesian uncertainty quantification (BNNs, deep ensembles, MC
Dropout) when the goal is to tell apart *why* a model is uncertain about a
prediction:

- **Aleatoric** uncertainty — irreducible noise in the data (label noise,
  genuine class overlap).
- **Epistemic — sparse support** — the model has seen few relevant training
  examples for this region.
- **Epistemic — OOD** — the model has seen no relevant training examples at
  all (query is off the training manifold).

The pitch: existing uncertainty-decomposition methods require an ensemble or
a Bayesian model designed up front. Data attribution is a post-hoc lens
applied to an ordinary trained model — if the *shape* of a test point's
attribution scores over the training set (how concentrated, how balanced in
sign, how large) reliably differs across these three uncertainty types, you
get the decomposition for free, without retraining anything.

## Method / setup

Four attribution methods are compared throughout: **GradDot** (raw gradient
inner product), **GradCos** (cosine-normalized GradDot — same signal with
magnitude divided out), **Influence Functions** (EK-FAC, via `kronfluence`),
and **DualXDA** (SVM dual-coefficient attribution on penultimate features).
Each produces one attribution score per (test point, training point) pair;
several summary statistics are computed over each test point's score
distribution — `abs_entropy`, `pos_fraction`, `mean_abs`, and later
scale-free alternatives (`participation_ratio`, `topk_concentration`,
`mean_abs_normalized`).

Three experimental settings: **Two Moons** (2D synthetic, MLP, with a deep
ensemble / MC Dropout ground truth for aleatoric/epistemic uncertainty),
**Fashion-MNIST** (MLP, four constructed regions: noisy/sparse/clean/OOD by
class), and **CIFAR-10** (ResNet-18, same four-region construction).

The project was run as an iterative, self-critiquing research log: an
initial pass (`results.md`) established the headline claims, then two
rounds of adversarial follow-up (`additional-experiments.md` /
`additional-results.md`, culminating in 15 "critique cycles") went back and
attacked those claims for confounds, reproducibility, and generalization.

## What turned out to be correct

- **`abs_entropy` (or, better, `participation_ratio`/top-k concentration) is
  a genuine, scale-free aleatoric signal.** It reliably ranks noisy > clean
  and is monotone across a noise-rate sweep, on both Fashion-MNIST and
  CIFAR-10, and survives the gradient-norm-confound scrutiny (the query-side
  norm cancels exactly in this statistic).
- **Sparse-support epistemic uncertainty produces a genuinely concentrated
  attribution profile.** Participation ratio recovers this cleanly for EK-FAC
  Influence even where raw entropy and `mean_abs` had missed or inverted it.
- **`GradCos pos_fraction` is a real, scale-free epistemic-sparse signal**,
  monotone across the sparse-fraction sweep (ρ = 1.000) and stable (flat)
  across the noise-rate sweep — i.e., it responds specifically to the
  epistemic axis, not to any knob.
- **DualXDA gives the most internally consistent three-way picture**
  (noisy > clean > sparse > OOD ordering on `mean_abs`), including on a
  Two Moons patch later verified to be geometrically decorrelated from
  aleatoric overlap by construction.
- **A small combination of 5 cheap, already-computed features solves the
  full 4-way classification task** (noisy/sparse/clean/OOD) far better than
  any single feature: 90.5% accuracy on Fashion-MNIST, 98.5% on CIFAR-10,
  against ≤74% for the best single feature and 25% chance. This is the
  project's strongest positive result: *no single metric works, but a small
  ensemble of scale-free statistics does* — attribution-based uncertainty
  decomposition without a Bayesian model is achievable in practice.
- **That combination transfers across architectures well above chance**
  (71.5–80.5% accuracy fitting on one image dataset and evaluating frozen on
  the other), evidence the relationship is a real property of how these
  methods respond to uncertainty, not a per-dataset curve fit.

## What turned out to be wrong or confounded

- **`mean_abs` — the metric the original hypothesis leaned on hardest for
  epistemic detection — is largely a gradient-norm/predictive-loss
  artifact, not genuine attribution structure.** A training-data-free
  gradient-norm baseline matches or *exceeds* GradDot's/Influence's
  `mean_abs` correlation with ground-truth epistemic uncertainty on Two
  Moons (ρ = 0.964 vs. 0.955), and reproduces the same OOD-inflation failure
  on Fashion-MNIST. Concretely: GradDot and raw Influence predict OOD queries
  should have the *lowest* `mean_abs` (few/no relevant training points) but
  in fact show the *highest* — because loss/gradient magnitude for an unseen
  class swamps the attribution signal.
- **`mean_abs` is also 9–40× less reproducible across random training
  seeds than bounded/ratio statistics** (`pos_fraction`, `abs_entropy`),
  under a controlled same-architecture-same-data comparison — several of the
  project's headline `mean_abs`-based numbers should be read as noisy
  single-run estimates, not stable facts.
- **DualXDA's `pos_fraction` is structurally degenerate (always ≈0.5)** —
  confirmed to be a real property of the method (massive cancellation
  between large per-point terms), not an aggregation bug; a margin-based
  fix was tried and did not resolve it.
- **DualXDA's negative correlation with epistemic uncertainty on the
  original Two Moons patch is not caused by SVM sparsity** — a dense
  kernel-ridge surrogate with the same interface reproduces the same
  negative correlation, ruling out the sparsity-liability explanation that
  had been assumed.
- **The "5-feature ensemble" story is dataset-dependent, not universal.**
  On CIFAR-10, one feature (`gradcos_pos_fraction`) does almost all the
  work; on Fashion-MNIST it's a genuinely balanced combination. The
  Cycle-1 headline feature (`influence_participation_ratio`) contributes
  zero net value once combined with the other four, despite being a real
  standalone signal.
- **Cross-domain transfer (image → 2D synthetic) collapses to below
  chance**, unlike image-to-image transfer — the FMNIST/CIFAR-10 transfer
  success partly reflects a shared experimental construction (identical
  region-definition recipe), not a fully domain-general signature.
- **EK-FAC damping was ruled out as an explanation** for Influence's
  inverted entropy ordering (noisy showing lower entropy than clean) — a
  3-4-order-of-magnitude damping sweep found the effect essentially inert,
  so the inversion's cause remains unexplained.

## What this would not help with — already covered by cheaper measures

The null-baseline round (`additional-results.md` §B) directly tested whether
attribution beats measures that need no training-set machinery at all:
**gradient norm** at the test point, **kNN/Mahalanobis distance** in the
model's penultimate-feature space, and **max-softmax confidence**
(`1 − max prob`). The results draw a fairly sharp line around where
attribution is not earning its cost:

- **"Is this OOD?" is already well served by feature-space distance or a
  bare gradient norm.** On both Two Moons and Fashion-MNIST, kNN/Mahalanobis
  distance in feature space rank OOD far highest — the standard, much
  cheaper OOD-detection literature already handles this case. A raw
  gradient norm does too, and does it *for free inside the same forward/
  backward pass GradDot needs anyway* — no per-training-point attribution
  required.
- **GradDot's and raw EK-FAC Influence's headline "epistemic" `mean_abs`
  signal is, empirically, this same free gradient norm wearing a costlier
  hat.** It matches or exceeds GradDot's own correlation with ground-truth
  epistemic uncertainty (ρ = 0.964 vs. 0.955 on Two Moons) and reproduces
  the identical OOD-inflation failure on Fashion-MNIST. Wherever a project
  result rests on unnormalized `mean_abs`, running the full attribution
  pipeline (kronfluence factor fits, per-training-point gradients) bought
  nothing over a single scalar already sitting in the loss computation.
- **A single confidence number (max-softmax) is a weak, non-diagnostic
  summary** — on Fashion-MNIST it doesn't cleanly separate any of the four
  regions the way even the free gradient norm does. But more fundamentally,
  even a well-behaved confidence/entropy-of-logits score only answers "is
  the model uncertain," not "which of the three uncertainty types is this."
  That conflation — one scalar standing in for three different underlying
  causes — is exactly the gap the original ensemble/BNN decomposition
  methods exist to fill, and cheap single-model scores don't fill it either.
- **Practical implication:** any pitch for this line of work has to be
  explicit that "attribution beats a Bayesian model" is the wrong
  comparison to lead with — the comparison that matters is "attribution
  beats a free scalar already available from one forward/backward pass,"
  and for the raw/unnormalized methods (GradDot, Influence `mean_abs`) it
  largely doesn't.

## What it would genuinely add

Against that same baseline sweep, a real, non-redundant contribution shows
up specifically in the **normalized / scale-free** statistics, and
specifically for the **sparse-support** case that distance-based baselines
were shown to miss:

- **kNN and Mahalanobis distance — the standard cheap OOD baselines —
  failed to detect the sparse-support region on Two Moons** (ρ ≈ 0 with
  ground-truth epistemic uncertainty; the patch's features looked
  indistinguishable from ordinary in-distribution points in the model's
  64-d feature space). This is the one gap in the paper's own baseline
  coverage: feature-space density estimates see "far from any data" but not
  "supported by only a handful of specific points" — sparse support is a
  structural fact about the training set's relationship to a query, not a
  density fact, and density-based cheap baselines are blind to it by
  construction.
- **`GradCos pos_fraction` and participation-ratio-style concentration
  metrics fill exactly that gap**, and only they do: they are monotone
  across a sparse-fraction sweep, flat across an unrelated noise sweep, and
  they answer a question logits/distance can't — not just "is the query
  unusual" but "is its prediction resting on a large, mixed body of
  evidence (aleatoric), a small handful of specific training points
  (epistemic-sparse), or effectively nothing (epistemic-OOD)." That
  three-way causal attribution — *which* training examples, and how many,
  are actually responsible for this prediction — is information no scalar
  confidence or distance score can produce, cheap or not, because it
  requires the per-training-point relationship, not just a summary
  statistic of the query.
- **The 5-feature combination's 90–98% 4-way accuracy is the sharpest
  evidence of genuine added value**: it is solving a strictly harder task
  (4-way source attribution, not binary "uncertain vs. not") than any of the
  cheap baselines were even tested against, using signals whose individual
  behavior (concentration, sign-balance) has no analogue in a logit vector
  or a feature-space distance.
- **Caveat carried over from the reproducibility findings above:** this
  genuine value is tied to the *normalized* statistics specifically.
  Any future pitch of "attribution adds X over cheap baselines" should name
  which statistic is doing the work — `pos_fraction`/concentration metrics
  hold up, raw `mean_abs` does not.

## Still unclear / open

- Why EK-FAC Influence's `abs_entropy` ordering inverts (clean > noisy) in
  some runs — damping is ruled out, but no replacement explanation has been
  established, and later cycles found this inversion doesn't even reproduce
  consistently in cached data (run-to-run volatility itself became a topic).
- Two Moons remains a poor testbed for the "sparse support in a region the
  model can't trivially interpolate across" question — its smooth 2D
  manifold makes "far from training data" and "easy to extrapolate"
  confounded regardless of where a data-free patch is placed. A harder,
  higher-dimensional or locally non-smooth synthetic setting is needed to
  properly isolate sparse-support epistemic uncertainty from aleatoric
  overlap.
- A principled, non-degenerate normalization of DualXDA's `pos_fraction`
  (e.g., per-query min-max or max-abs normalized cancellation index) was
  proposed but not implemented.
- Whether the strong 4-way classification result and its cross-dataset
  transfer would hold under the multi-seed reproducibility standard that
  Cycle 15 established for `mean_abs` — most of the classification work
  used only `pos_fraction`/entropy-family features (comparatively
  trustworthy per Cycle 15), but this hasn't been explicitly re-verified
  across seeds.
- CIFAR-10H (natural human-disagreement aleatoric signal) and the two
  de Jong-style dataset-size / label-noise sweeps and the sub-class binary
  sweep, all scoped in `to-do.md`, are implemented in parts but not run to
  completion.

## Next steps (per to-do.md and the additional-results.md follow-up list)

1. **Run the still-pending sweeps**: Two Moons main run + heatmaps, the
   Fashion-MNIST ablation write-up, the deJong-style dataset-size and
   label-noise sweeps, and the sub-class binary noise/subset sweeps — several
   are implemented but not yet executed.
2. **Multi-seed re-verification** of the project's `mean_abs`-based headline
   claims (DualXDA OOD detection, GradDot/Influence Round-1 numbers, and the
   Cycle-1 AUC winners feeding the 4-way classifier), per Cycle 15's finding
   that `mean_abs` is far less reproducible than the bounded statistics.
3. **Design a harder synthetic epistemic testbed** that decorrelates "far
   from training data" from "easy to extrapolate," since Two Moons cannot
   cleanly isolate sparse-support uncertainty.
4. **Fix or replace DualXDA's `pos_fraction`** with a properly normalized
   cancellation index, since the current statistic is uninformative by
   construction.
5. Explore CIFAR-10H as a natural (non-synthetic) aleatoric benchmark.
6. Investigate why penultimate-feature kNN/Mahalanobis distance — otherwise
   reasonable epistemic proxies — fail specifically on the Two Moons sparse
   patch, before trusting feature-space distance as a ground truth elsewhere.
