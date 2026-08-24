"""
Cycle 12b -- completes Cycle 12: the FMNIST test bed available there wasn't
actually inverted to begin with (noisy > clean held throughout, damping-
invariant). results.md's clearest DOCUMENTED inversion (clean > noisy) was
on CIFAR-10 specifically ("Entropy again inverted (clean highest)"). CIFAR-10's
EK-FAC factors are also cached (results/exp1_cifar10/cache) -- this completes
the originally-intended damping sweep on the setting that actually shows the
phenomenon.

GPU: cuda:1 was free (cuda:0 at 100% from another job) -- used it since
ResNet-18 score computation is heavier than the FMNIST MLP case.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "exp1_cifar10"))

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18

from config import NUM_CLASSES, CKPT_PATH, CACHE_DIR, SEED, NOISY_CLASSES, CLEAN_CLASSES
from dataset import CIFAR10Regions, get_test_dataset
from src.metrics import abs_entropy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DAMPING_VALUES = [1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1.0, 100.0]
N_PER_REGION = 15


def load_model():
    model = resnet18(num_classes=NUM_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(DEVICE)
    model.eval()
    return model


def sample_test_indices(test_ds, region, n, rng):
    region_map = {"noisy": NOISY_CLASSES, "clean": CLEAN_CLASSES}
    classes = set(region_map[region])
    candidates = [i for i, (_, y) in enumerate(test_ds) if int(y) in classes]
    chosen = rng.choice(candidates, size=min(n, len(candidates)), replace=False)
    return chosen.tolist()


def run():
    from kronfluence.analyzer import Analyzer, prepare_model
    from kronfluence.arguments import ScoreArguments, FactorArguments
    from kronfluence.task import Task
    from torch.utils.data import TensorDataset

    rng = np.random.default_rng(SEED)
    model = load_model()
    train_ds = CIFAR10Regions(train=True)
    test_ds = get_test_dataset()
    crit = nn.CrossEntropyLoss()

    class CIFAR10Task(Task):
        def compute_train_loss(self, batch, model, sample=False):
            x, y = batch
            return crit(model(x), y)
        def compute_measurement(self, batch, model):
            x, y = batch
            return crit(model(x), y)

    task = CIFAR10Task()
    prepared = prepare_model(model, task)
    analyzer = Analyzer(analysis_name="exp1_cifar10", model=prepared, task=task, output_dir=CACHE_DIR)
    analyzer.fit_all_factors(factors_name="ekfac", dataset=train_ds, per_device_batch_size=128,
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
        flip = "noisy>clean" if row["noisy"] > row["clean"] else "INVERTED (clean>noisy)"
        print(f"{damping:>16.0e}  {row['noisy']:>16.4f}  {row['clean']:>16.4f}  {flip:>22}")
        results[damping] = row

    out_dir = os.path.join(os.path.dirname(__file__), "..", "..", "results", "exp_null_baselines")
    torch.save(results, os.path.join(out_dir, "ekfac_damping_sweep_cifar.pt"))
    print(f"\nSaved -> {out_dir}/ekfac_damping_sweep_cifar.pt")


if __name__ == "__main__":
    run()
