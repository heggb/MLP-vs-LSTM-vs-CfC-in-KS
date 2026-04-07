from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["mlp", "lstm", "cfc"], choices=["mlp", "lstm", "cfc"])
    parser.add_argument("--tasks", nargs="+", default=["reconstruction", "forecasting"], choices=["reconstruction", "forecasting"])
    parser.add_argument("--noise-levels", nargs="+", type=float, default=[0.02, 0.05])
    parser.add_argument("--sensors", nargs="+", type=int, default=[32])
    parser.add_argument("--num-trajectories", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--transient-steps", type=int, default=2000)
    parser.add_argument("--regime", type=str, default="configs/regime/noisy_noisy.yaml")
    return parser.parse_args()


def build_config_path(model: str, task: str) -> str:
    return f"configs/experiment/{model}_{task}_base.yaml"


def main() -> None:
    args = parse_args()
    for model in args.models:
        for task in args.tasks:
            base_config = build_config_path(model, task)
            for noise in args.noise_levels:
                for n_sensors in args.sensors:
                    cmd = [
                        sys.executable, "-m", "src.experiments.run_baseline",
                        "--config", base_config,
                        "--override-regime-config", args.regime,
                        "--override-noise-level", str(noise),
                        "--override-n-sensors", str(n_sensors),
                        "--num-trajectories", str(args.num_trajectories),
                        "--n-steps", str(args.n_steps),
                        "--transient-steps", str(args.transient_steps),
                    ]
                    print("="*80)
                    print("Running:", " ".join(cmd))
                    print("="*80)
                    result = subprocess.run(cmd, cwd=ROOT)
                    if result.returncode != 0:
                        raise RuntimeError(f"Run failed for model={model}, task={task}, noise={noise}, n_sensors={n_sensors}")


if __name__ == "__main__":
    main()
