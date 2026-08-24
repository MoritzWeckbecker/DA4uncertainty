# DA4Uncertainty

**Data Attribution for Uncertainty Classification**

Can data attribution methods distinguish between *aleatoric* and *epistemic* uncertainty in ML models?

---

## Background

Two types of uncertainty arise in ML models:

- **Aleatoric uncertainty** (irreducible): Caused by inherent noise in the data-generating process. More data cannot resolve it.
- **Epistemic uncertainty** (reducible): Caused by lack of data or model coverage. More data can resolve it.

Distinguishing between the two is crucial for deciding how to improve a model — but existing methods for decomposing uncertainty typically rely on Bayesian Neural Networks (BNNs), which must be designed in advance and are computationally expensive.

---

## Research Question

Can **data attribution** help us differentiate between samples with high *aleatoric* uncertainty and samples with high *epistemic* uncertainty — without requiring a Bayesian model?

---

## Hypothesis

For a test sample with high uncertainty, run data attribution over all training samples and examine the distribution of attribution scores. We distinguish **three** qualitatively different regimes:

| Uncertainty type | Attribution profile | Description |
|---|---|---|
| **Aleatoric** | Flat, diffuse, mixed-sign | Many training points with moderate IF values; proponents and opponents roughly balanced; values cancel out in aggregate |
| **Epistemic — sparse support** | Sparse, peaked | A handful of training points carry large IF values; the rest are near zero; the model extrapolates from a few relevant examples |
| **Epistemic — OOD** | Flat, uniformly near zero | No training point has meaningful influence; the query is outside the support of the training distribution entirely |

The sparse-support and OOD cases both represent epistemic uncertainty but arise from different causes — insufficient data vs. absent data — and have distinct attribution signatures.

### Predicted metric behaviour

| Metric | Aleatoric | Epistemic (sparse) | Epistemic (OOD) |
|---|---|---|---|
| `abs_entropy` | **High** (flat, many contributors) | **Low** (concentrated on few) | **High** (flat, all near zero) |
| `pos_fraction` | **≈ 0.5** (balanced proponents/opponents) | Varies (few dominant, often one-sided) | **≈ 0.5** (random near-zero) |
| `mean_abs` | **Moderate** (many moderate values) | **High** (few large values pull mean up) | **Very low** (all near zero) |

The two epistemic cases are distinguished by `mean_abs` alone:
- Aleatoric vs. OOD: both show high entropy and pos_fraction ≈ 0.5, but aleatoric has moderate `mean_abs` while OOD has near-zero `mean_abs`.
- Aleatoric vs. sparse: `abs_entropy` discriminates — sparse has concentrated influence, aleatoric does not.
- Sparse vs. OOD: `mean_abs` and `abs_entropy` both flip — sparse has high `mean_abs` and low entropy, OOD has very low `mean_abs` and high entropy.

---

## Experiments

### Experiment 0: Two Moons (2D Synthetic Baseline)

*More involved setup — to be done after Experiment 1 as a thorough sanity check.*

**Dataset:** `sklearn.datasets.make_moons` (2D, two interleaving crescents)

**Engineered uncertainty regions:**

| Region | Description | Expected Uncertainty |
|---|---|---|
| A | Dense, well-separated (far from boundary) | Low aleatoric, low epistemic |
| B | Dense, overlapping (near noisy boundary) | High aleatoric, low epistemic |
| C | Sparse/empty patch (training points deleted) | Low aleatoric, high epistemic |
| D | Sparse AND noisy | High aleatoric, high epistemic |

**Model:** Small MLP — `2 → 64 → 64 → 2`, ReLU, softmax. Fast to retrain, reliable influence functions.

**Baseline uncertainty estimates (ground truth for correlation):**

- **MC Dropout** (T=100 passes):
  - Epistemic ≈ variance of mean predictions across passes
  - Aleatoric ≈ mean of per-pass predictive entropy
- **Deep Ensembles** (M=10 models):
  - Same decomposition: inter-model disagreement = epistemic, intra-model uncertainty = aleatoric

**Visualization:** 200×200 grid over input space → two heatmaps (aleatoric / epistemic), overlaid with training points.

**Expected heatmap behavior:**
- Aleatoric map: hot along the noisy decision boundary; cool in well-separated regions; **independent of data density**
- Epistemic map: hot in the carved-out empty region; cool wherever training data is dense; **independent of class overlap**

**Quantitative evaluation:**
- Rank correlation between influence-based uncertainty estimates and ensemble-based estimates
- Correlation of epistemic estimate with distance-to-nearest-training-point proxy
- Correlation of aleatoric estimate with local label disagreement rate

**Connecting attribution to uncertainty:**

For each grid point, examine the influence scores of all training points:
1. **How many have significant influence?** Few distant points → epistemic. Many nearby → low epistemic.
2. **Do influential points agree?** Mixed class labels among top-k → aleatoric. Unanimous → low aleatoric.
3. **How far are the most influential points?** Far → extrapolation → epistemic.

---

### Experiment 1: Controlled Label Noise (Main Experiment)

**Setup:** Take a clean classification dataset. Partition input space into three regions:

| Region | Construction | Expected Flag |
|---|---|---|
| Noisy | Flip labels with p=0.30 for a dense subset | High aleatoric (contradictory evidence) |
| Sparse | Very few training points | High epistemic (insufficient evidence) |
| Clean | Dense, correct labels | Low on both |

**Datasets / Models:**

| Dataset | Model |
|---|---|
| Fashion-MNIST | Small MLP |
| CIFAR-10 | ResNet-18 |
| CIFAR-10H *(later)* | ResNet-18 (natural aleatoric signal from human disagreement) |

**Data Attribution Methods:**

| Method | Notes |
|---|---|
| GradDot | Inner product of gradients — fast baseline |
| GradCos | Cosine similarity of gradients (= GradDot with L2-normalised vectors); scores ∈ [−1, 1]; removes magnitude, leaving only directional alignment |
| Influence Functions | Via [`kronfluence`](https://github.com/pomonam/kronfluence) |
| DualXDA | `pip install dualxda` |

---

## Repository Structure

*(To be filled in as the project develops)*

---

## Open Questions

- [ ] Is entropy of normalized absolute attribution scores the right measure, or is there a better scalar summary?
- [ ] How sensitive are the results to the choice of data attribution method?
- [ ] Does the signal hold for deeper/larger models where influence functions are less theoretically grounded?