from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.experiments.run_baseline import DEFAULT_DOMAIN_LENGTH, generate_trajectories, split_trajectories
from src.utils.io import ensure_dir, load_yaml, save_json
from src.utils.seed import set_seed

ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/experiment/mlp_forecasting_base.yaml")
    parser.add_argument("--num-trajectories", type=int, default=64)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--transient-steps", type=int, default=2000)
    parser.add_argument("--override-horizon", type=int, default=None)
    parser.add_argument("--override-n-sensors", type=int, default=None)
    parser.add_argument("--override-regime-config", type=str, default=None)
    parser.add_argument("--override-dt-obs-stride", type=int, default=None)
    return parser.parse_args()


def relative_l2(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    diff_norm = np.linalg.norm(pred - target, axis=1)
    target_norm = np.linalg.norm(target, axis=1)
    target_norm = np.maximum(target_norm, eps)
    return float(np.mean(diff_norm / target_norm))


def evaluate_oracle_persistence(
    trajectories: list[np.ndarray],
    window: int,
    horizon: int,
    dt_obs_stride: int,
) -> dict[str, float]:
    all_pred = []
    all_target = []
    start_t = (window - 1) * dt_obs_stride

    for states in trajectories:
        max_t = len(states) - 1 - horizon
        for t in range(start_t, max_t + 1):
            all_pred.append(states[t].astype(np.float32))
            all_target.append(states[t + horizon].astype(np.float32))

    pred_arr = np.stack(all_pred, axis=0)
    target_arr = np.stack(all_target, axis=0)
    mse = float(np.mean((pred_arr - target_arr) ** 2))
    rel = relative_l2(pred_arr, target_arr)

    return {"mse": mse, "relative_l2": rel, "num_samples": int(pred_arr.shape[0])}


def main() -> None:
    args = parse_args()

    exp_cfg = load_yaml(ROOT / args.config)
    if args.override_regime_config is not None:
        exp_cfg["regime_config"] = args.override_regime_config

    data_cfg = load_yaml(ROOT / exp_cfg["data_config"])
    regime_cfg = load_yaml(ROOT / exp_cfg["regime_config"])

    if exp_cfg["task"] != "forecasting":
        raise ValueError("Persistence baseline is only meaningful for forecasting")

    if args.override_horizon is not None:
        data_cfg["horizon"] = int(args.override_horizon)
    if args.override_n_sensors is not None:
        data_cfg["n_sensors"] = int(args.override_n_sensors)
    if args.override_dt_obs_stride is not None:
        data_cfg["dt_obs_stride"] = int(args.override_dt_obs_stride)

    data_cfg.setdefault("domain_length", DEFAULT_DOMAIN_LENGTH)

    seed = int(exp_cfg["seed"])
    set_seed(seed)

    trajectories = generate_trajectories(
        n_ref=data_cfg["n_ref"],
        dt_solver=data_cfg["dt_solver"],
        num_trajectories=args.num_trajectories,
        n_steps=args.n_steps,
        transient_steps=args.transient_steps,
        seed=seed,
        domain_length=float(data_cfg["domain_length"]),
    )

    split_cfg = data_cfg["split"]
    _, _, test_traj = split_trajectories(
        trajectories=trajectories,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        seed=seed,
    )

    test_metrics = evaluate_oracle_persistence(
        trajectories=test_traj,
        window=int(data_cfg["window"]),
        horizon=int(data_cfg["horizon"]),
        dt_obs_stride=int(data_cfg["dt_obs_stride"]),
    )

    regime_name = Path(exp_cfg["regime_config"]).stem
    run_name = (
        f"forecasting"
        f"__model=persistence_oracle"
        f"__regime={regime_name}"
        f"__sensors={data_cfg['n_sensors']}"
        f"__window={data_cfg['window']}"
        f"__horizon={data_cfg['horizon']}"
        f"__dtobs={data_cfg['dt_obs_stride']}"
        f"__noise={data_cfg['noise_level']}"
        f"__norm=na"
        f"__seed={seed}"
        f"__traj={args.num_trajectories}"
        f"__steps={args.n_steps}"
    )

    metrics_dir = ensure_dir(ROOT / "outputs" / "metrics")
    result = {
        "run_name": run_name,
        "device": "cpu",
        "best_val_mse": None,
        "best_epoch": None,
        "test_metrics": {"mse": test_metrics["mse"], "relative_l2": test_metrics["relative_l2"]},
        "latency": {
            "milliseconds_per_sample": None,
            "milliseconds_per_sample_std": None,
            "seconds_per_sample": None,
            "seconds_per_sample_std": None,
            "batches_measured": 0,
            "repeats": 0,
        },
        "num_parameters": 0,
        "history": {},
        "data_cfg": data_cfg,
        "model_cfg": {"name": "persistence_oracle"},
        "regime_cfg": regime_cfg,
        "experiment_cfg": exp_cfg,
        "normalization_enabled": None,
        "notes": {
            "type": "oracle_persistence_baseline",
            "description": "Diagnostic baseline: predicts future full state by current true full state",
            "num_samples": test_metrics["num_samples"],
        },
    }

    metrics_path = metrics_dir / f"{run_name}.json"
    save_json(result, metrics_path)

    print("Saved metrics   :", metrics_path)
    print("Test metrics    :", result["test_metrics"])


if __name__ == "__main__":
    main()
