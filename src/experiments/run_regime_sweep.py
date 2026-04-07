from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlp", "lstm", "cfc"],
        choices=["mlp", "lstm", "cfc"],
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["reconstruction", "forecasting"],
        choices=["reconstruction", "forecasting"],
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["clean_clean", "noisy_noisy", "clean_noisy"],
        choices=["clean_clean", "noisy_noisy", "clean_noisy"],
    )
    parser.add_argument(
        "--sensors",
        nargs="+",
        type=int,
        default=[32],
    )
    parser.add_argument("--num-trajectories", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--transient-steps", type=int, default=2000)
    return parser.parse_args()


def build_config_path(model: str, task: str) -> str:
    return f"configs/experiment/{model}_{task}_base.yaml"


def main() -> None:
    args = parse_args()

    for model in args.models:
        for task in args.tasks:
            base_config = build_config_path(model, task)

            for regime in args.regimes:
                regime_path = f"configs/regime/{regime}.yaml"

                for n_sensors in args.sensors:
                    cmd = [
                        sys.executable,
                        "-m",
                        "src.experiments.run_baseline",
                        "--config",
                        base_config,
                        "--override-regime-config",
                        regime_path,
                        "--override-n-sensors",
                        str(n_sensors),
                        "--num-trajectories",
                        str(args.num_trajectories),
                        "--n-steps",
                        str(args.n_steps),
                        "--transient-steps",
                        str(args.transient_steps),
                    ]

                    print("=" * 80)
                    print("Running:", " ".join(cmd))
                    print("=" * 80)

                    result = subprocess.run(cmd, cwd=ROOT)
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"Run failed for model={model}, task={task}, regime={regime}, n_sensors={n_sensors}"
                        )


if __name__ == "__main__":
    main()