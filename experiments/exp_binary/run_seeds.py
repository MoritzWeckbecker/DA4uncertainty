"""
Run exp_binary sweep for multiple seeds, each with a different FMNIST class
assignment for A–F.

For each seed the EXP_SEED environment variable is set before launching
sweep.py as a subprocess.  config.py reads EXP_SEED at import time, draws a
new random class_assignment, and dataset.py uses that assignment for every
pool lookup — so each seed genuinely uses a different set of 6 FMNIST classes.

Usage:
    # noise sweep, seeds 0–4, FMNIST
    uv run python experiments/exp_binary/run_seeds.py

    # subset sweep
    uv run python experiments/exp_binary/run_seeds.py --sweep subset

    # CIFAR, custom seeds
    uv run python experiments/exp_binary/run_seeds.py --dataset cifar --seeds 0 1 2 3 4

    # single seed (useful for resuming)
    uv run python experiments/exp_binary/run_seeds.py --seeds 3
"""

import argparse, os, subprocess, sys


def run_one(seed: int, dataset: str, sweep: str) -> int:
    env = {**os.environ, "EXP_SEED": str(seed)}
    cmd = [
        "uv", "run", "python",
        "experiments/exp_binary/sweep.py",
        "--dataset", dataset,
        "--sweep",   sweep,
    ]
    print(f"\n{'='*60}")
    print(f"Seed {seed}  |  dataset={dataset}  sweep={sweep}")
    print(f"Class assignment printed by config.py on import ↓")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd, env=env)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Run exp_binary sweep for multiple seeds.")
    parser.add_argument("--dataset", default="fmnist", choices=["fmnist", "cifar"])
    parser.add_argument("--sweep",   default="noise",  choices=["noise", "subset"])
    parser.add_argument("--seeds",   nargs="+", type=int, default=list(range(5)),
                        help="Seeds to run (default: 0 1 2 3 4)")
    parser.add_argument("--stop-on-error", action="store_true",
                        help="Abort if any seed fails (default: continue)")
    args = parser.parse_args()

    failed = []
    for seed in args.seeds:
        rc = run_one(seed, args.dataset, args.sweep)
        if rc != 0:
            print(f"\n[ERROR] Seed {seed} exited with code {rc}")
            failed.append(seed)
            if args.stop_on_error:
                sys.exit(rc)

    print(f"\n{'='*60}")
    if failed:
        print(f"Finished with failures: seeds {failed}")
        sys.exit(1)
    else:
        print(f"All seeds {args.seeds} completed successfully.")


if __name__ == "__main__":
    main()
