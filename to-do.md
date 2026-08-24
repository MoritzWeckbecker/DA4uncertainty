# DA4Uncertainty — To-Do

## Setup
- [x] Initialize repo structure (`src/`, `experiments/`, `notebooks/`, `data/`, `results/`)
- [x] Set up uv project (`pyproject.toml`, `.python-version`, `uv.lock`)
- [x] Add core dependencies (torch, torchvision, scikit-learn, kronfluence, numpy, matplotlib)
- [x] Add DualXDA as a dependency (`pip install dualxda`)
- [x] Set up `.gitignore` (`data/`, `results/`, `__pycache__`, `.venv`, etc.)

## Experiment 1: Controlled Label Noise

### Fashion-MNIST (MLP)
- [x] Implement dataset construction for Fashion-MNIST (noisy / sparse / clean regions)
- [x] Train small MLP on Fashion-MNIST Experiment 1 setup
- [x] Run all three attribution methods on Fashion-MNIST and evaluate

### CIFAR-10 (ResNet-18)
- [x] Implement Experiment 1 dataset construction for CIFAR-10
- [x] Train ResNet-18 on CIFAR-10 Experiment 1 setup
- [x] Run all three attribution methods on CIFAR-10 and evaluate

## Experiment 0: Two Moons (2D Synthetic Baseline)
- [x] Implement Two Moons dataset generation with engineered uncertainty regions (A, B, C, D)
- [x] Implement small MLP for Two Moons (2→64→64→2, ReLU, softmax) with MC Dropout support
- [x] Train MLP on Two Moons and implement Deep Ensembles baseline (M=10)
- [x] Implement MC Dropout inference and aleatoric/epistemic decomposition
- [x] Implement GradDot attribution for Two Moons
- [x] Implement Influence Functions attribution (kronfluence) for Two Moons
- [x] Implement DualXDA attribution for Two Moons
- [x] Implement attribution-based uncertainty scores (entropy of abs scores, pos/neg ratio)
- [ ] **Run** Two Moons experiment (via run_all.sh)
- [ ] Generate Two Moons heatmaps and evaluate rank correlations (auto after run)

## Ablation
- [x] Implement Fashion-MNIST ablation (noise rate sweep + sparse fraction sweep)
- [ ] **Run** ablation (via run_all.sh)
- [ ] Update results.md with ablation findings

## Experiment deJong 1: Decreasing Dataset Size (Epistemic Sweep)

Replicate the epistemic uncertainty manipulation from de Jong et al. (2026).
Train on increasing fractions of the training set; as N grows, EU should decrease.

For each dataset fraction {1%, 5%, 10%, 25%, 50%, 75%, 100%}:
- [ ] Train the model (Fashion-MNIST MLP or CIFAR-10 ResNet-18) on that fraction
- [ ] Record test accuracy (proxy for true U_e: higher acc → lower EU)
- [ ] Run all attribution methods on a fixed held-out test set
- [ ] Compute attribution-based metrics (abs_entropy, pos_fraction, mean_abs, mean_signed, var_attribution) per test sample
- [ ] Compute Pearson ρ between each metric and −accuracy across the 7 fraction levels
- [ ] Expected: epistemic metrics (e.g. mean_abs, abs_entropy for OOD/sparse samples) should correlate with −acc (↑ ρ); aleatoric metrics for noisy samples should not (ρ → 0)

## Experiment deJong 2: Label Noise Sweep (Aleatoric Sweep)

Replicate the aleatoric uncertainty manipulation from de Jong et al. (2026).
Inject increasing label noise; as noise grows, AU should increase.

For each noise fraction {0%, 10%, 25%, 50%, 75%, 100%}:
- [ ] Train the model with that fraction of training labels randomly shuffled
- [ ] Record test accuracy
- [ ] Run all attribution methods on a fixed held-out test set
- [ ] Compute attribution-based metrics per test sample
- [ ] Compute Pearson ρ between each metric and noise level across the 6 noise levels
- [ ] Expected: aleatoric metrics (e.g. abs_entropy, pos_fraction for noisy samples) should correlate with noise level (↑ ρ); epistemic metrics for OOD/sparse samples should not (ρ → 0)

## Experiment binary: Sub-class Binary Classification Sweep

Binary classification: sub-classes A/B/C → label 0, D/E/F → label 1.
- FMNIST: A=T-shirt(0), B=Trouser(1), C=Pullover(2), D=Dress(3), E=Coat(4), F=Sandal(5)
- CIFAR:  A=airplane(0), B=automobile(1), C=bird(2), D=cat(3), E=deer(4), F=dog(5)
- n=500 samples per sub-class (fixed; A, B, C, E always get exactly n; D gets y%·n; F gets (200-y)%·n)
- Noise: x% of B samples relabelled as class 2; x% of E samples relabelled as class 1
- Subset: D subsampled to y%·n, F compensates to (200-y)%·n so classes stay balanced
- Total train set size = 6n = 3000 (constant across all sweep levels)

### Reuse analysis (completed)
- `src/models.py` MLP used as-is with num_classes=2 for FMNIST
- ResNet-18 (as in exp1_cifar10) used with num_classes=2 for CIFAR; last-layer grads
- `exp_dejong/sweep.py` training loop and attribution helper patterns copied/adapted
- `exp1_cifar10/run_attribution.py` CIFAR attribution patterns (last-layer GradDot/GradCos)
- kronfluence `compute_self_scores` API used for influence self-attribution
- DualXDA: classifier_layer="classifier" (MLP) / "fc" (ResNet-18); no self-attr

### Implementation
- [x] `experiments/exp_binary/config.py` — sub-class mappings, sweep levels, model params
- [x] `experiments/exp_binary/dataset.py` — `BinarySubclassDataset` (FMNIST + CIFAR)
- [x] `experiments/exp_binary/sweep.py` — orchestration, train, attribution, save tensors

### Sweeps
Sweep 1 (noise): y=100%, x ∈ {0%, 10%, 20%, 30%, 40%, 50%}
Sweep 2 (subset): x=0%, y ∈ {10%, 20%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%}

### Outputs per (dataset, sweep, level)
Saved to `results/exp_binary/{fmnist,cifar}/{noise_sweep,subset_sweep}/level_{value}/`:
- `logits.pt` — (N_test, 2) raw model logits
- `attr_{method}.pt` — (N_test, N_train=3000) for graddot, gradcos, influence, dualxda
- `self_attr_{method}.pt` — (N_test,) for graddot, gradcos, influence (not dualxda)
- `test_subclasses.pt` — (N_test,) int 0-5 mapping test index → sub-class A-F (saved once)

### Runs
- [ ] **Run** FMNIST noise sweep   `sweep.py --dataset fmnist --sweep noise`
- [ ] **Run** FMNIST subset sweep  `sweep.py --dataset fmnist --sweep subset`
- [ ] **Run** CIFAR noise sweep    `sweep.py --dataset cifar  --sweep noise`
- [ ] **Run** CIFAR subset sweep   `sweep.py --dataset cifar  --sweep subset`

## Extensions
- [ ] Explore CIFAR-10H as a natural aleatoric benchmark
