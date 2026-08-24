"""
Cycle 12 -- Critique: Round 1's "Suggested follow-ups" flagged the EK-FAC
damping sweep as an untested mechanism check for Influence's inverted
abs_entropy ordering (clean > noisy, the opposite of every other method) --
deferred ever since. kronfluence's damping lives in ScoreArguments.damping_factor
(default 1e-8), applied at score-computation time, not factor-fit time -- so
the already-cached EK-FAC factors (results/exp1_fmnist/cache) can be reused
directly across many damping values without refitting.

Experiment: recompute pairwise EK-FAC scores for a fixed set of noisy and
clean test queries at damping_factor in {1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0,
100.0}, and track abs_entropy(noisy) vs abs_entropy(clean) at each value. If
the ordering flips at some damping level, that's the mechanism; if it never
flips, damping is not the explanation and Influence's entropy inversion is
structural.

CPU only.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp1_fmnist"))

import numpy as np
import torch

from config import HIDDEN_DIMS, NUM_CLASSES, CKPT_PATH, RESULTS_DIR, CACHE_DIR, SEED
from dataset import FMNISTRegions, get_test_dataset
from src.models import MLP
from src.metrics import abs_entropy

DEVICE = torch.device("cpu")
DAMPING_VALUES = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0]
N_PER_REGION = 20   # smaller than the original 50 -- just need the ordering, not precise means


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
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import ScoreArguments
    from kronfluence.task import Task
    import torch.nn as nn
    from torch.utils.data import TensorDataset

    rng = np.random.default_rng(SEED)
    model = load_model()
    train_ds = FMNISTRegions(train=True)
    test_ds = get_test_dataset()
    crit = nn.CrossEntropyLoss()

    class FMNISTTask(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch
            return crit(model(x), y)
        def compute_measurement(self, batch, model):
            x, y = batch
            return crit(model(x), y)

    task = FMNISTTask()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(analysis_name="exp1_fmnist", model=prepared, task=task, output_dir=CACHE_DIR)
    # Factors already cached on disk from the original exp1_fmnist run -- this
    # call will find and reuse them without refitting.
    from kronfluence.arguments import FactorArguments
    analyzer.fit_all_factors(factors_name="ekfac", dataset=train_ds, per_device_batch_size=256,
                              factor_args=FactorArguments(strategy="ekfac"), overwrite_output_dir=False)

    regions = {}
    for region in ["noisy", "clean"]:
        idx = sample_test_indices(test_ds, region, N_PER_REGION, rng)
        x = torch.stack([test_ds[i][0] for i in idx])
        y = torch.tensor([test_ds[i][1] for i in idx])
        regions[region] = (x, y)

    print(f"{'damping_factor':>16}  {'entropy(noisy)':>16}  {'entropy(clean)':>16}  {'noisy>clean?':>14}")
    print("-" * 70)
    results = {}
    for damping in DAMPING_VALUES:
        row = {}
        for region, (x, y) in regions.items():
            q_ds = TensorDataset(x, y)
            scores_name = f"damping_{damping}_{region}"
            analyzer.compute_pairwise_scores(
                scores_name=scores_name, factors_name="ekfac", query_dataset=q_ds, train_dataset=train_ds,
                per_device_query_batch_size=len(x),
                score_args=ScoreArguments(per_sample_gradient_dtype=torch.float32, damping_factor=damping),
                overwrite_output_dir=True,
            )
            scores = analyzer.load_pairwise_scores(scores_name)["all_modules"]
            ent = np.mean([abs_entropy(scores[i]) for i in range(scores.shape[0])])
            row[region] = ent
        flip = "YES (inverted)" if row["noisy"] > row["clean"] else "no (still clean>noisy)"
        print(f"{damping:>16.0e}  {row['noisy']:>16.4f}  {row['clean']:>16.4f}  {flip:>14}")
        results[damping] = row

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save(results, os.path.join(out_dir, "ekfac_damping_sweep.pt"))
    print(f"\nSaved -> {out_dir}/ekfac_damping_sweep.pt")
    print(f"\nReference (results.md, damping=1e-8 default, N=50): noisy=9.17, clean=8.25 in the 4-way OOD experiment"
          f" -- wait, that's NOT inverted. The inverted result (clean>noisy) was reported for CIFAR-10 specifically.")


if __name__ == "__main__":
    run()
