from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.datasets.forecasting_dataset import ForecastingDataset
from src.datasets.normalization import Standardizer, apply_standardization_inplace
from src.datasets.reconstruction_dataset import ReconstructionDataset
from src.ks.initial_conditions import make_initial_state
from src.ks.solver import simulate_ks
from src.utils.io import ensure_dir

DEFAULT_DOMAIN_LENGTH = 64.0
DEFAULT_NUM_TRAJECTORIES = 64
DEFAULT_N_STEPS = 200
DEFAULT_TRANSIENT_STEPS = 2000


def generate_trajectories(
    n_ref: int,
    dt_solver: float,
    num_trajectories: int,
    n_steps: int,
    transient_steps: int,
    seed: int,
    domain_length: float,
) -> list[np.ndarray]:
    trajectories: list[np.ndarray] = []

    for trajectory_idx in range(num_trajectories):
        rng = np.random.default_rng(seed + trajectory_idx)
        initial_state = make_initial_state(
            n_ref=n_ref,
            domain_length=domain_length,
            rng=rng,
        )
        states = simulate_ks(
            n_ref=n_ref,
            dt=dt_solver,
            n_steps=n_steps,
            transient_steps=transient_steps,
            initial_state=initial_state,
            domain_length=domain_length,
        )
        trajectories.append(states)

    return trajectories


def split_trajectories(
    trajectories: list[np.ndarray],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    if len(trajectories) < 7:
        raise ValueError(
            "Too few trajectories for stable train/val/test split. "
            "Use at least 7 trajectories."
        )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(trajectories))

    n_total = len(trajectories)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    train_traj = [trajectories[i] for i in train_idx]
    val_traj = [trajectories[i] for i in val_idx]
    test_traj = [trajectories[i] for i in test_idx]
    return train_traj, val_traj, test_traj


def build_datasets(
    task: str,
    data_cfg: dict,
    regime_cfg: dict,
    trajectories: list[np.ndarray],
    seed: int,
    flatten_input: bool,
) -> tuple[ReconstructionDataset | ForecastingDataset, ...]:
    split_cfg = data_cfg["split"]
    train_traj, val_traj, test_traj = split_trajectories(
        trajectories=trajectories,
        train_ratio=split_cfg["train"],
        val_ratio=split_cfg["val"],
        seed=seed,
    )

    train_use_noisy = regime_cfg["train_input"] == "noisy"
    eval_use_noisy = regime_cfg["test_input"] == "noisy"

    common_kwargs = {
        "n_ref": data_cfg["n_ref"],
        "n_sensors": data_cfg["n_sensors"],
        "window": data_cfg["window"],
        "noise_level": data_cfg["noise_level"],
        "flatten_input": flatten_input,
        "dt_obs_stride": data_cfg["dt_obs_stride"],
    }

    train_rng = np.random.default_rng(seed + 101)
    val_rng = np.random.default_rng(seed + 202)
    test_rng = np.random.default_rng(seed + 303)

    if task == "reconstruction":
        train_ds = ReconstructionDataset(trajectories=train_traj, use_noisy_input=train_use_noisy, rng=train_rng, **common_kwargs)
        val_ds = ReconstructionDataset(trajectories=val_traj, use_noisy_input=eval_use_noisy, rng=val_rng, **common_kwargs)
        test_ds = ReconstructionDataset(trajectories=test_traj, use_noisy_input=eval_use_noisy, rng=test_rng, **common_kwargs)
        return train_ds, val_ds, test_ds

    if task == "forecasting":
        forecast_kwargs = {**common_kwargs, "horizon": data_cfg["horizon"]}
        train_ds = ForecastingDataset(trajectories=train_traj, use_noisy_input=train_use_noisy, rng=train_rng, **forecast_kwargs)
        val_ds = ForecastingDataset(trajectories=val_traj, use_noisy_input=eval_use_noisy, rng=val_rng, **forecast_kwargs)
        test_ds = ForecastingDataset(trajectories=test_traj, use_noisy_input=eval_use_noisy, rng=test_rng, **forecast_kwargs)
        return train_ds, val_ds, test_ds

    raise ValueError(f"Unsupported task: {task}")


def _stack_samples(samples: list[np.ndarray], name: str) -> torch.Tensor:
    if not samples:
        raise ValueError(f"No samples found for {name}")
    arr = np.stack(samples, axis=0).astype(np.float32)
    return torch.from_numpy(arr)


def build_prepared_dataset_payload(
    task: str,
    data_cfg: dict,
    regime_cfg: dict,
    trajectories: list[np.ndarray],
    seed: int,
    num_trajectories: int,
    n_steps: int,
    transient_steps: int,
) -> dict:
    train_ds, val_ds, test_ds = build_datasets(
        task=task,
        data_cfg=data_cfg,
        regime_cfg=regime_cfg,
        trajectories=trajectories,
        seed=seed,
        flatten_input=False,
    )

    normalize_enabled = bool(data_cfg.get("normalize", False))
    x_mean = x_std = y_mean = y_std = None

    if normalize_enabled:
        x_standardizer = Standardizer.fit(train_ds.samples_x)
        y_standardizer = Standardizer.fit(train_ds.samples_y)
        apply_standardization_inplace(train_ds, x_standardizer, y_standardizer)
        apply_standardization_inplace(val_ds, x_standardizer, y_standardizer)
        apply_standardization_inplace(test_ds, x_standardizer, y_standardizer)
        x_mean = torch.from_numpy(x_standardizer.mean.astype(np.float32))
        x_std = torch.from_numpy(x_standardizer.std.astype(np.float32))
        y_mean = torch.from_numpy(y_standardizer.mean.astype(np.float32))
        y_std = torch.from_numpy(y_standardizer.std.astype(np.float32))

    return {
        "task": task,
        "seed": int(seed),
        "normalize_enabled": normalize_enabled,
        "data_cfg": dict(data_cfg),
        "regime_cfg": dict(regime_cfg),
        "runtime_args": {
            "num_trajectories": int(num_trajectories),
            "n_steps": int(n_steps),
            "transient_steps": int(transient_steps),
        },
        "train_x": _stack_samples(train_ds.samples_x, "train_x"),
        "train_y": _stack_samples(train_ds.samples_y, "train_y"),
        "val_x": _stack_samples(val_ds.samples_x, "val_x"),
        "val_y": _stack_samples(val_ds.samples_y, "val_y"),
        "test_x": _stack_samples(test_ds.samples_x, "test_x"),
        "test_y": _stack_samples(test_ds.samples_y, "test_y"),
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
    }


def build_dataset_cache_stem(
    task: str,
    data_cfg: dict,
    regime_cfg_path: str,
    seed: int,
    num_trajectories: int,
    n_steps: int,
    transient_steps: int,
) -> str:
    regime_name = Path(regime_cfg_path).stem
    parts = [
        task,
        f"regime={regime_name}",
        f"sensors={int(data_cfg['n_sensors'])}",
        f"window={int(data_cfg['window'])}",
        f"dtobs={int(data_cfg['dt_obs_stride'])}",
        f"noise={float(data_cfg['noise_level'])}",
        f"norm={'on' if bool(data_cfg.get('normalize', False)) else 'off'}",
        f"seed={int(seed)}",
        f"traj={int(num_trajectories)}",
        f"steps={int(n_steps)}",
        f"transient={int(transient_steps)}",
    ]
    if task == "forecasting":
        parts.append(f"horizon={int(data_cfg['horizon'])}")
    return "__".join(parts)


def default_dataset_cache_path(
    root: Path,
    task: str,
    data_cfg: dict,
    regime_cfg_path: str,
    seed: int,
    num_trajectories: int,
    n_steps: int,
    transient_steps: int,
) -> Path:
    stem = build_dataset_cache_stem(
        task=task,
        data_cfg=data_cfg,
        regime_cfg_path=regime_cfg_path,
        seed=seed,
        num_trajectories=num_trajectories,
        n_steps=n_steps,
        transient_steps=transient_steps,
    )
    return ensure_dir(root / "outputs" / "datasets") / f"{stem}.pt"


def save_prepared_dataset(payload: dict, path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(payload, path)
    return path


def load_prepared_dataset(path: str | Path) -> dict:
    path = Path(path)
    return torch.load(path, map_location="cpu")
