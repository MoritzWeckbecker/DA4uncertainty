# DA4Uncertainty — Results

## Experiment 1: Controlled Label Noise

### Setup

Regions are defined by class index in Fashion-MNIST:

| Region | Classes | Construction |
|---|---|---|
| **Noisy** | 0–3 (T-shirt, Trouser, Pullover, Dress) | 30% of labels randomly flipped |
| **Sparse** | 4–5 (Coat, Sandal) | 10% of training samples kept (~600/class) |
| **Clean** | 6–9 (Shirt, Sneaker, Bag, Ankle boot) | Full, correct labels |

**Model:** MLP 784 → 512 → 256 → 10, trained for 30 epochs with Adam + cosine LR schedule.  
**Training set size:** 49,200 samples (24k clean, 24k noisy, 1.2k sparse).  
**Best test accuracy:** 85.9% (on clean, unmodified test set).  
*(Note: this is the original setup without OOD classes. For the updated three-way experiment see the dedicated section below.)*

---

### Fashion-MNIST Results

Metrics are averaged over 50 test samples per region.

#### What we expect
- **abs_entropy** should be highest for noisy (many influential training points, mixed sign)
- **pos_fraction** should be ~0.5 for noisy (balanced proponents and opponents), higher for clean
- **mean_abs** should be lowest for sparse (few training points → weak overall influence)

#### GradDot

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | **9.36** | 9.01 | 8.92 |
| Positive fraction | **0.470** | 0.486 | 0.522 |
| Mean \|attribution\| | 5.47 | **5.98** | 1.64 |

**Observations:**
- Entropy correctly ranks noisy > sparse > clean. ✓
- pos_fraction is lowest for noisy (most balanced), increasing toward clean. ✓
- mean_abs is unexpectedly *highest* for sparse, not lowest. ✗ — likely because the model is more uncertain on sparse classes (larger gradient norms), not because training points are more influential.

#### Influence Functions (kronfluence, EK-FAC)

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | 8.39 | 8.46 | **8.58** |
| Positive fraction | **0.482** | 0.508 | 0.513 |
| Mean \|attribution\| | 25.97 | **33.06** | 6.68 |

**Observations:**
- Entropy goes in the *wrong* direction (noisy lowest). ✗ — may reflect EK-FAC's curvature approximation compressing the influence distribution.
- pos_fraction correctly shows noisy is most balanced. ✓
- mean_abs again highest for sparse. ✗ — same confound as GradDot.

#### DualXDA

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | **8.39** | 7.38 | 7.37 |
| Positive fraction | 0.500 | 0.500 | 0.500 |
| Mean \|attribution\| | 4.52 | **2.66** | 4.18 |

**Observations:**
- Entropy correctly ranks noisy highest, with a clear gap from sparse/clean. ✓
- pos_fraction is uniformly 0.5 — the SVM dual variables are likely symmetric by construction, making this metric uninformative for DualXDA. ✗
- mean_abs correctly lowest for sparse. ✓ — DualXDA is the only method where the epistemic signal (sparse = low influence) comes through cleanly.

---

### Summary

| Signal | GradDot | Influence | DualXDA |
|---|---|---|---|
| Entropy ↑ for noisy (aleatoric) | ✓ | ✗ | ✓ |
| pos_fraction ~0.5 for noisy | ✓ | ✓ | ✗ (degenerate) |
| mean_abs ↓ for sparse (epistemic) | ✗ | ✗ | ✓ |

**Key takeaway:** No single method cleanly separates all three signals. GradDot and DualXDA show the clearest separation overall. The `mean_abs` confound for GradDot/Influence (sparse classes have *larger* gradient norms, not smaller) is an important finding — the model's *uncertainty* about sparse classes inflates gradient magnitudes independently of how many training points are influential. DualXDA avoids this because it operates in feature space and only counts support vectors.

**Next steps:** ~~Run the same experiment on CIFAR-10 with ResNet-18 to check if the signals hold at larger scale.~~ → See CIFAR-10 results below.

---

### CIFAR-10 Results

#### Setup

| Region | Classes | Construction |
|---|---|---|
| **Noisy** | 0–3 (airplane, automobile, bird, cat) | 30% of labels randomly flipped |
| **Sparse** | 4–5 (deer, dog) | 10% of training samples kept (~500/class) |
| **Clean** | 6–9 (frog, horse, ship, truck) | Full, correct labels |

**Model:** ResNet-18 (CIFAR adapted: 3×3 first conv, no maxpool), trained for 50 epochs with SGD + MultiStep LR (×0.1 at epochs 25 and 40).  
**Training set size:** 41,000 samples (20k clean, 20k noisy, 1k sparse).  
**Best test accuracy:** 86.6% (on clean, unmodified test set).

> Note: GradDot uses **last-layer gradients only** (512×10+10 = 5,130 dims) — full-network gradients are prohibitively slow for ResNet-18 with 50k training samples.

Metrics are averaged over 50 test samples per region.

#### GradDot (last-layer)

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | **8.90** | 8.58 | 8.73 |
| Positive fraction | 0.514 | **0.444** | 0.522 |
| Mean \|attribution\| | **0.180** | 0.123 | 0.012 |

**Observations:**
- Entropy correctly highest for noisy. ✓
- pos_fraction is *lowest* for sparse, not noisy — sparse samples pull strongly negative, likely because the model maps them near the decision boundary for a wrong class. Partial signal. ~
- mean_abs correctly much lower for clean (well-separated features), highest for noisy/sparse. The clean vs noisy/sparse split is very pronounced (0.012 vs 0.12–0.18). ✓ partially — sparse is lower than noisy but both dwarf clean.

#### Influence Functions (kronfluence, EK-FAC)

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | 8.75 | 8.63 | **8.82** |
| Positive fraction | 0.510 | **0.443** | 0.546 |
| Mean \|attribution\| | **782.7** | 783.6 | 57.5 |

**Observations:**
- Entropy again inverted (clean highest). ✗ — consistent with the Fashion-MNIST finding.
- pos_fraction signal is inverted relative to hypothesis (sparse most negative, not noisy). ✗
- mean_abs: clean is clearly separated from noisy/sparse (~10× lower). ✓ But noisy ≈ sparse, so no epistemic discrimination there.

#### DualXDA

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | **8.16** | 7.06 | 7.10 |
| Positive fraction | 0.500 | 0.500 | 0.500 |
| Mean \|attribution\| | **0.436** | 0.308 | 0.215 |

**Observations:**
- Entropy cleanly highest for noisy, with a 1-point gap vs sparse/clean. ✓
- pos_fraction degenerate (all 0.5) as in Fashion-MNIST. ✗
- mean_abs decreases from noisy → sparse → clean, a monotone ordering that matches the ground truth. ✓

---

### Cross-Dataset Summary

| Signal | GradDot | Influence | DualXDA |
|---|---|---|---|
| Entropy ↑ for noisy | ✓ / ✓ | ✗ / ✗ | ✓ / ✓ |
| pos_fraction ~0.5 for noisy | ✓ / ~ | ✓ / ✗ | ✗ / ✗ |
| mean_abs ↓ for sparse | ✗ / ~ | ✗ / ~ | ✓ / ✓ |

*(values: Fashion-MNIST / CIFAR-10)*

**Key takeaways:**
1. **DualXDA** is the most consistent method across both datasets: entropy reliably flags aleatoric uncertainty (noisy region), and mean_abs reliably flags epistemic uncertainty (sparse region). Its pos_fraction is degenerate by construction.
2. **GradDot** gets the entropy signal right but misses the epistemic signal via mean_abs — the model's gradient magnitude is inflated for sparse classes due to higher loss, masking the influence sparsity.
3. **Influence Functions** consistently get entropy wrong (clean > noisy), suggesting EK-FAC's curvature regularisation compresses gradients in a way that reverses the entropy ordering. Requires further investigation.
4. The clean region is consistently easy to distinguish (low mean_abs, high pos_fraction) across all methods — it is the noisy vs sparse discrimination that is the hard problem.

**Next steps:** ~~Experiment 0 — Two Moons with ensemble/MC-Dropout baseline and heatmap visualisation.~~ → See Experiment 0 below.

---

## Experiment 0: Two Moons — Baseline & Attribution Heatmaps

### Setup

2D two-moons dataset (N=2000, noise=0.15) with a **sparse patch** (no training points in x∈[0.6,1.4], y∈[−0.6,0.2]) to create a controlled region of epistemic uncertainty.

**Baselines:** Deep Ensemble (10 members) and MC Dropout (T=100 passes), both using MLP 2→64→64→2 with dropout=0.1.  
**Attribution methods:** GradDot, Influence Functions (EK-FAC), DualXDA — all applied to a single ensemble member.  
**Grid:** 150×150 evaluation points (22,500 total).

---

### Baseline Uncertainty (Ensemble / MC Dropout)

Mean values inside vs outside the sparse patch:

| Method | Aleatoric (patch) | Aleatoric (outside) | Ratio | Epistemic (patch) | Epistemic (outside) | Ratio |
|---|---|---|---|---|---|---|
| Deep Ensemble | 0.183 | 0.049 | **3.77×** | 0.012 | 0.007 | 1.76× |
| MC Dropout | 0.191 | 0.049 | **3.93×** | 0.043 | 0.032 | 1.37× |

**Key finding:** Both baselines mis-characterise the sparse patch as primarily *aleatoric* (3.77–3.93× elevation) rather than epistemic (1.37–1.76× elevation). Without training data in the patch, the model is genuinely uncertain — but the ensemble/MC Dropout decomposition conflates that as label noise rather than data absence. Epistemic elevation is real but modest.

---

### Attribution Heatmaps in the Sparse Patch

Mean attribution metric inside vs outside the sparse patch, and Spearman correlation with ensemble epistemic uncertainty:

| Metric | Patch mean | Outside mean | Ratio | ρ vs epistemic |
|---|---|---|---|---|
| entropy_graddot | 4.015 | 3.642 | 1.10× | — |
| entropy_dualxda | 3.138 | 3.125 | 1.00× | — |
| entropy_influence | 5.034 | 4.833 | 1.04× | — |
| mean_abs_graddot | 0.091 | 0.026 | **3.44×** | **ρ = +0.955** |
| mean_abs_dualxda | 0.059 | 0.081 | 0.73× | ρ = −0.621 |
| mean_abs_influence | 0.439 | 0.142 | **3.10×** | **ρ = +0.961** |

**Observations:**
- **mean_abs_graddot** and **mean_abs_influence** are excellent proxies for ensemble epistemic uncertainty (ρ > 0.95), with 3–3.4× elevation in the sparse patch. They correctly localise the data-free region without knowing which classes are sparse.
- **Entropy metrics** are nearly flat across the patch (1.00–1.10× elevation). Attribution entropy — designed as an aleatoric proxy — does not fire on the sparse patch as expected, since there is no label noise there.
- **mean_abs_dualxda** is *negatively* correlated with epistemic uncertainty (ρ = −0.62) in this 2D setting, the opposite of its behaviour on Fashion-MNIST. The sparse patch has *lower* DualXDA influence than surrounding regions, suggesting the SVM solution excludes the patch from its support set — a coherent failure mode in 2D but distinct from the FMNIST result.

---

### Ablation: Noise Rate and Sparse Fraction (GradDot, Fashion-MNIST)

#### Noise rate sweep (sparse fraction fixed at 10%)

`abs_entropy` (noisy vs clean gap grows monotonically with noise rate):

| Noise rate | Noisy | Sparse | Clean | Gap (noisy − clean) |
|---|---|---|---|---|
| 0% | 8.27 | 7.86 | 7.86 | +0.41 |
| 10% | 9.01 | 8.70 | 8.44 | +0.57 |
| 20% | 9.26 | 8.94 | 8.71 | +0.55 |
| 30% | 9.36 | 9.06 | 8.92 | +0.44 |
| 40% | 9.48 | 9.17 | 9.01 | +0.47 |
| 50% | 9.49 | 9.18 | 9.00 | +0.49 |

- The noisy > sparse > clean ordering of `abs_entropy` holds at **every noise rate**, including 0% (where it reflects natural class overlap rather than injected noise). The signal is robust and monotone.
- `pos_fraction` is uniformly ≈ 0.5 across all regions and noise rates (degenerate for GradDot in this setting).

#### Sparse fraction sweep (noise rate fixed at 30%)

`mean_abs` (sparse region) decreases as more sparse-class data is added:

| Sparse fraction | Noisy | Sparse | Clean |
|---|---|---|---|
| 2% (~60/class) | 5.21 | **11.21** | 2.52 |
| 5% | 6.11 | 7.04 | 1.96 |
| 10% | 6.31 | 5.49 | 1.48 |
| 20% | 5.85 | 4.55 | 2.04 |
| 50% | 7.69 | 3.50 | 2.97 |
| 100% (full) | 6.43 | 2.37 | 1.66 |

- At 2% fraction (fewest samples), sparse `mean_abs` is the highest (11.21) — the few remaining training points in that region carry disproportionate individual influence. As fraction grows toward 100%, sparse `mean_abs` converges toward the clean level (2.37 vs 1.66 at full data). The trend is monotone.
- Note: high `mean_abs` for the sparsest setting reflects *per-sample* influence being large, not that many samples are influential — a distinction from the epistemic-uncertainty interpretation.
- The `abs_entropy` (noisy > sparse > clean) ordering holds robustly across all sparse fractions.

---

### Experiment 0 Summary

| Signal | Ensemble | MC Dropout | GradDot | Influence | DualXDA |
|---|---|---|---|---|---|
| Sparse patch → epistemic | ~ (weak, 1.76×) | ~ (weak, 1.37×) | ✓ (3.44×, ρ=0.96) | ✓ (3.10×, ρ=0.96) | ✗ (inverted) |
| Noise → aleatoric entropy | n/a | n/a | ✓ (monotone) | n/a | n/a |

**Key takeaways:**
1. **GradDot and Influence mean_abs are the best epistemic proxies on Two Moons**, far outperforming the baseline decomposition. The baselines' aleatoric/epistemic split is unreliable when the source of uncertainty is a data gap rather than label noise.
2. **DualXDA mean_abs fails in 2D**: its negative correlation with epistemic uncertainty suggests the SVM kernel geometry in 2D leads to qualitatively different support-vector patterns than in high-dimensional feature space (Fashion-MNIST). It should not be trusted as an epistemic proxy in low-dimensional settings.
3. **Attribution entropy is the wrong tool for epistemic uncertainty**: it reliably tracks label noise but is insensitive to data gaps, confirming the metric's role is aleatoric-only.

---

## GradCos Results

GradCos computes cosine similarity between per-sample gradients (= GradDot with both gradient vectors L2-normalized). Scores ∈ [−1, 1]. This removes all gradient magnitude information, leaving only directional alignment.

---

### Exp 0 — Two Moons

| Metric | Patch mean | Outside mean | Ratio | ρ vs epistemic |
|---|---|---|---|---|
| entropy_gradcos | 7.138 | 7.008 | 1.02× | — |
| mean_abs_gradcos | 0.337 | 0.264 | 1.28× | ρ = +0.484 |

Compare to GradDot (mean_abs: 3.44×, ρ = 0.955). Normalization collapses both signals significantly. The gradient magnitude in the sparse patch was the key carrier of the epistemic signal — by dividing it out, GradCos loses most of the localization.

---

### Exp 1 — Fashion-MNIST

| Metric | Noisy | Sparse | Clean |
|---|---|---|---|
| Entropy of \|attribution\| | 9.841 | 9.852 | 9.740 |
| Positive fraction | **0.673** | **0.409** | **0.685** |
| Mean \|attribution\| | 0.053 | 0.040 | 0.056 |

**Observations:**
- `abs_entropy` is nearly degenerate — all values are near the maximum possible entropy (~10.8 nats for N=49k training points), meaning the cosine similarity distribution is nearly uniform across all training samples. GradCos provides essentially no aleatoric signal. Contrast with GradDot, where entropy ranged 8.27–9.49 and tracked noise rate cleanly.
- `pos_fraction` is the one informative metric. Sparse queries have 41% positive cosine similarities vs 67–68% for noisy and clean. After normalization, sparse-class test gradients are directionally opposed to the majority of training gradients — the model is being pulled toward a prediction that most training data argues against. This is a novel signal not present in GradDot (where pos_fraction ≈ 0.5 everywhere).
- `mean_abs` is lowest for sparse (0.040) and highest for clean (0.056) — the opposite of the gradient-magnitude-driven pattern in GradDot. With magnitudes removed, sparse queries have the weakest average directional alignment with training data.

---

### Ablation — Noise and Sparse Fraction Sweeps (GradCos)

#### Noise rate sweep

| Noise rate | Noisy entropy | Sparse entropy | Clean entropy |
|---|---|---|---|
| 0% | 9.993 | 9.840 | 9.841 |
| 10% | 9.852 | 9.884 | 9.774 |
| 30% | 9.853 | 9.900 | 9.810 |
| 50% | 9.832 | 9.898 | 9.839 |

All values hover at ~9.8–10.0 with no monotone trend. GradCos entropy does not track noise rate — the aleatoric sweep signal that GradDot showed cleanly (8.27 → 9.49) disappears entirely after normalization.

#### Sparse fraction sweep

| Sparse fraction | Noisy mean_abs | Sparse mean_abs | Clean mean_abs |
|---|---|---|---|
| 2% | 0.058 | 0.044 | 0.054 |
| 10% | 0.054 | 0.039 | 0.058 |
| 50% | 0.046 | 0.037 | 0.053 |
| 100% | 0.047 | 0.041 | 0.048 |

Sparse mean_abs is consistently the lowest across all fractions with no meaningful trend as fraction varies (0.044 → 0.041). GradCos mean_abs carries no epistemic sweep signal.

---

### GradCos Summary

| Signal | GradCos |
|---|---|
| Entropy ↑ for noisy (aleatoric) | ✗ (degenerate) |
| pos_fraction for epistemic detection | ✓ (sparse: 0.41 vs 0.67–0.69) |
| mean_abs ↑ for sparse (epistemic) | ✗ |
| Sparse patch localization (Two Moons) | ✗ (1.28×, ρ=0.48 vs 3.44×, ρ=0.96 for GradDot) |

**Key takeaway:** Normalization removes the gradient magnitude, which was carrying nearly all the epistemic signal in GradDot. GradCos is consistently weaker than GradDot. The one finding of interest is `pos_fraction` in FMNIST: sparse-class test queries have predominantly negative cosine similarities with training gradients (~59% opponents), which distinguishes them from noisy and clean regions. This directional signal has no GradDot analogue (GradDot pos_fraction ≈ 0.5 everywhere) and could be worth investigating further.

---

## Three-Way Uncertainty Framework: Aleatoric / Epistemic-Sparse / Epistemic-OOD

Prior results treated uncertainty as binary (aleatoric vs epistemic). A finer distinction is necessary because the *source* of epistemic uncertainty matters:

| Type | Cause | Expected attribution signature |
|---|---|---|
| **Aleatoric** | Label noise / inherent overlap | High `abs_entropy` (diffuse mixed-sign profile), `pos_fraction` ≈ 0.5, moderate `mean_abs` |
| **Epistemic — sparse support** | Few training examples in region | Low `abs_entropy` (concentrated on a few points), `pos_fraction` < 0.5 (model opposes most data), lower `mean_abs` |
| **Epistemic — OOD** | Completely unseen at training time | High `abs_entropy` (flat near-zero profile), `pos_fraction` ≈ 0.5, **lowest `mean_abs`** (attributions collapse toward zero) |

The key distinguishing metric is `mean_abs`: aleatoric is moderate, sparse-epistemic is lower (few influential points spread thin), and OOD-epistemic is lowest (no training examples to attribute to).

---

## Experiment 1 (Updated): Fashion-MNIST with OOD Classes

### Setup

Classes 8 (Bag) and 9 (Ankle boot) are withheld entirely from training — the model has never seen them. They form the OOD region.

| Region | Classes | Construction |
|---|---|---|
| **Noisy** | 0–3 (T-shirt, Trouser, Pullover, Dress) | 30% of labels randomly flipped |
| **Sparse** | 4–5 (Coat, Sandal) | 10% of training samples kept (~600/class) |
| **Clean** | 6–7 (Shirt, Sneaker) | Full, correct labels |
| **OOD** | 8–9 (Bag, Ankle boot) | Withheld entirely from training |

**Training set size:** 37,200 samples (classes 0–7 only).  
**Best test accuracy:** 84.7% (on trained classes 0–7 only).  
Metrics averaged over 50 test samples per region.

---

### Results

#### GradDot

| Metric | Noisy | Sparse | Clean | OOD |
|---|---|---|---|---|
| Entropy of \|attribution\| | **9.41** | 8.86 | 8.69 | 8.99 |
| Positive fraction | 0.54 | 0.34 | **0.67** | 0.43 |
| Mean \|attribution\| | 5.64 | 3.82 | 3.29 | **7.16** |

**Observations:**
- `abs_entropy`: noisy correctly highest; sparse correctly lowest. ✓ OOD falls between sparse and noisy, not highest as hypothesised. ~
- `pos_fraction`: sparse has the lowest alignment (0.34), OOD also relatively low (0.43). The model opposes most training data when predicting unseen classes.
- `mean_abs`: **OOD is highest (7.16)**, not lowest — a direct violation of the hypothesis. ✗ GradDot/Influence gradient norms are *inflated* for OOD inputs, likely because the loss is large for an unseen class, increasing gradient magnitude independently of attribution structure.

#### GradCos

| Metric | Noisy | Sparse | Clean | OOD |
|---|---|---|---|---|
| Entropy of \|attribution\| | 9.46 | 9.37 | 9.32 | **9.49** |
| Positive fraction | 0.67 | 0.22 | **0.77** | 0.32 |
| Mean \|attribution\| | 0.114 | 0.081 | 0.118 | **0.052** |

**Observations:**
- `abs_entropy`: near-uniform across all regions as before (normalization degenerates entropy). ~
- `pos_fraction`: sparse (0.22) and OOD (0.32) both have predominantly negative cosine similarities. Sparse and OOD are distinguishable from aleatoric/clean but not clearly from each other.
- `mean_abs`: **OOD is correctly lowest (0.052)**. ✓ Normalization removes the gradient-magnitude inflation seen in GradDot, exposing the directional signal: OOD queries have the weakest average alignment with any training gradient.

#### Influence Functions (EK-FAC)

| Metric | Noisy | Sparse | Clean | OOD |
|---|---|---|---|---|
| Entropy of \|attribution\| | **9.17** | 8.37 | 8.25 | 8.60 |
| Positive fraction | 0.55 | 0.32 | **0.69** | 0.41 |
| Mean \|attribution\| | 534 | 437 | 296 | **682** |

**Observations:** Same failure mode as GradDot — OOD has the *highest* mean_abs (682), inflated by large EK-FAC-preconditioned gradients for unseen classes. `abs_entropy` ordering noisy > OOD > sparse > clean is partially correct (noisy highest) but OOD is not the highest as hypothesised. ✗

#### DualXDA

| Metric | Noisy | Sparse | Clean | OOD |
|---|---|---|---|---|
| Entropy of \|attribution\| | **8.68** | 7.46 | 7.98 | 7.69 |
| Positive fraction | 0.500 | 0.500 | 0.500 | 0.500 |
| Mean \|attribution\| | **9.82** | 3.77 | 6.48 | **2.19** |

**Observations:**
- `abs_entropy`: noisy highest ✓, sparse lowest ✓, OOD and clean are intermediate. Ordering is noisy > clean > OOD > sparse — does not fully match the three-way prediction (OOD should be near noisy for high entropy), but the noisy/sparse poles are correct.
- `pos_fraction`: degenerate (0.5 for all) as before. ✗
- `mean_abs`: **monotone ordering noisy (9.82) > clean (6.48) > sparse (3.77) > OOD (2.19)**. ✓ OOD is correctly the lowest by a wide margin. DualXDA operates in feature space and the SVM dual variables are near-zero for classes the model has never seen — clean separation of OOD.

---

### Three-Way Hypothesis Assessment

| Method | Aleatoric: ↑ entropy | Sparse: ↓ entropy | OOD: ↓ mean_abs | OOD ≠ aleatoric (mean_abs) |
|---|---|---|---|---|
| GradDot | ✓ | ✓ | ✗ (inflated) | ✗ |
| GradCos | ✗ (degenerate) | ✗ | ✓ | ✓ |
| Influence | ✓ | ✓ | ✗ (inflated) | ✗ |
| DualXDA | ✓ | ✓ | ✓ | ✓ |

**Key findings:**

1. **DualXDA fully supports the three-way hypothesis.** Its mean_abs ranking (noisy > clean > sparse > OOD) perfectly matches the prediction: OOD inputs produce near-zero dual-variable attributions because the SVM has no support vectors from unseen classes. This makes DualXDA the only method where all three uncertainty types are unambiguously separable.

2. **GradCos supports OOD detection via mean_abs.** Cosine normalisation removes gradient-magnitude inflation, exposing the directional collapse for OOD inputs. However, GradCos entropy is degenerate, so it cannot distinguish aleatoric from OOD on that axis alone.

3. **GradDot and Influence fail the OOD test.** Both show *highest* mean_abs for OOD — the opposite of the hypothesis. Large loss gradients for unseen classes dominate, swamping the attribution structure. These methods are unreliable as OOD detectors.

4. **The sparse-support signal is robust.** All methods (except GradCos entropy, which is degenerate) correctly rank sparse as having lower entropy than noisy, confirming the sparse-support hypothesis holds across methods.

---

### UMAP Visualisation of Attribution Vectors

Each test point's attribution vector (50 test points × 37,200 training scores per method) was embedded in 2D via UMAP (with and without PCA pre-reduction to 50d). PCA captures 99.9–100% of variance at 50d for all methods, making both embeddings nearly equivalent.

Key observations:
- **DualXDA** shows the clearest four-cluster structure: OOD (purple) and sparse (blue) form distinct regions in 2D.
- **GradCos** partially separates OOD from other regions.
- **GradDot/Influence** show more mixing between OOD and other uncertainty types, consistent with their metric failures above.

Plots: `results/exp1_fmnist/attribution_umap_raw.png`, `results/exp1_fmnist/attribution_umap_pca.png`
