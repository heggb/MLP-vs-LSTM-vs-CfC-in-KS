from __future__ import annotations

import argparse
from pathlib import Path

from src.experiments.data_pipeline import (
    DEFAULT_DOMAIN_LENGTH,
    DEFAULT_N_STEPS,
    DEFAULT_NUM_TRAJECTORIES,
    DEFAULT_TRANSIENT_STEPS,
    build_prepared_dataset_payload,
    default_dataset_cache_path,
    generate_trajectories,
    save_prepared_dataset,
)
from src.utils.io import load_yaml
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiment/mlp_reconstruction_base.yaml")
    parser.add_argument("--num-trajectories", type=int, default=DEFAULT_NUM_TRAJECTORIES)
    parser.add_argument("--n-steps", type=int, default=DEFAULT_N_STEPS)
    parser.add_argument("--transient-steps", type=int, default=DEFAULT_TRANSIENT_STEPS)
    parser.add_argument("--override-n-sensors", type=int, default=None)
    parser.add_argument("--override-regime-config", type=str, default=None)
    parser.add_argument("--override-dt-obs-stride", type=int, default=None)
    parser.add_argument("--override-normalization", type=str, default=None, choices=["on", "off"])
    parser.add_argument("--override-horizon", type=int, default=None)
    parser.add_argument("--override-noise-level", type=float, default=None)
    parser.add_argument("--override-seed", type=int, default=None)
    parser.add_argument("--out-path", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exp_cfg = load_yaml(ROOT / args.config)

    if args.override_regime_config is not None:
        exp_cfg["regime_config"] = args.override_regime_config

    data_cfg = load_yaml(ROOT / exp_cfg["data_config"])
    regime_cfg = load_yaml(ROOT / exp_cfg["regime_config"])

    if args.override_horizon is not None:
        data_cfg["horizon"] = int(args.override_horizon)
    if args.override_noise_level is not None:
        data_cfg["noise_level"] = float(args.override_noise_level)
    if args.override_n_sensors is not None:
        data_cfg["n_sensors"] = int(args.override_n_sensors)
    if args.override_dt_obs_stride is not None:
        data_cfg["dt_obs_stride"] = int(args.override_dt_obs_stride)
    if args.override_normalization is not None:
        data_cfg["normalize"] = args.override_normalization == "on"

    data_cfg.setdefault("domain_length", DEFAULT_DOMAIN_LENGTH)

    seed = int(args.override_seed) if args.override_seed is not None else int(exp_cfg["seed"])
    set_seed(seed)

    out_path = (
        Path(args.out_path)
        if args.out_path is not None
        else default_dataset_cache_path(
            root=ROOT,
            task=exp_cfg["task"],
            data_cfg=data_cfg,
            regime_cfg_path=exp_cfg["regime_config"],
            seed=seed,
            num_trajectories=args.num_trajectories,
            n_steps=args.n_steps,
            transient_steps=args.transient_steps,
        )
    )

    if out_path.exists() and not args.force:
        print(f"Dataset cache already exists: {out_path}")
        return

    trajectories = generate_trajectories(
        n_ref=int(data_cfg["n_ref"]),
        dt_solver=float(data_cfg["dt_solver"]),
        num_trajectories=args.num_trajectories,
        n_steps=args.n_steps,
        transient_steps=args.transient_steps,
        seed=seed,
        domain_length=float(data_cfg["domain_length"]),
    )

    payload = build_prepared_dataset_payload(
        task=exp_cfg["task"],
        data_cfg=data_cfg,
        regime_cfg=regime_cfg,
        trajectories=trajectories,
        seed=seed,
        num_trajectories=args.num_trajectories,
        n_steps=args.n_steps,
        transient_steps=args.transient_steps,
    )
    save_prepared_dataset(payload, out_path)

    print(f"Dataset cache: {out_path}")
    print(
        "Shapes: "
        f"train_x={tuple(payload['train_x'].shape)}, "
        f"train_y={tuple(payload['train_y'].shape)}, "
        f"val_x={tuple(payload['val_x'].shape)}, "
        f"val_y={tuple(payload['val_y'].shape)}, "
        f"test_x={tuple(payload['test_x'].shape)}, "
        f"test_y={tuple(payload['test_y'].shape)}"
    )


if __name__ == "__main__":
    main()
