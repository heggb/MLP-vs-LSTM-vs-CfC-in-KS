from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.array_dataset import ArrayDataset
from src.datasets.normalization import Standardizer
from src.experiments.data_pipeline import (
    DEFAULT_DOMAIN_LENGTH,
    DEFAULT_NUM_TRAJECTORIES,
    DEFAULT_N_STEPS,
    DEFAULT_TRANSIENT_STEPS,
    build_datasets,
    default_dataset_cache_path,
    generate_trajectories,
    load_prepared_dataset,
    split_trajectories,
)
from src.models.factory import build_model
from src.training.metrics import count_parameters
from src.training.trainer import evaluate_model, measure_inference_latency, train_model
from src.utils.io import ensure_dir, load_yaml, save_json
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
    parser.add_argument("--override-model-config", type=str, default=None)
    parser.add_argument("--override-dt-obs-stride", type=int, default=None)
    parser.add_argument("--override-normalization", type=str, default=None, choices=["on", "off"])
    parser.add_argument("--override-horizon", type=int, default=None)
    parser.add_argument("--override-noise-level", type=float, default=None)
    parser.add_argument("--override-seed", type=int, default=None)
    parser.add_argument("--use-dataset-cache", action="store_true")
    parser.add_argument("--dataset-cache-path", type=str, default=None)
    return parser.parse_args()


# Backward-compatibility for imports from run_persistence_baseline.py
DEFAULT_DOMAIN_LENGTH = DEFAULT_DOMAIN_LENGTH
DEFAULT_NUM_TRAJECTORIES = DEFAULT_NUM_TRAJECTORIES
DEFAULT_N_STEPS = DEFAULT_N_STEPS
DEFAULT_TRANSIENT_STEPS = DEFAULT_TRANSIENT_STEPS


def _resolve_epochs(exp_cfg: dict) -> int:
    if "max_epochs" in exp_cfg:
        return int(exp_cfg["max_epochs"])
    if "epochs" in exp_cfg:
        return int(exp_cfg["epochs"])
    raise KeyError("Experiment config must contain `max_epochs` or `epochs`")


def _load_resolved_configs(args: argparse.Namespace) -> tuple[dict, dict, dict, dict, int]:
    exp_cfg = load_yaml(ROOT / args.config)

    if args.override_regime_config is not None:
        exp_cfg["regime_config"] = args.override_regime_config
    if args.override_model_config is not None:
        exp_cfg["model_config"] = args.override_model_config

    data_cfg = load_yaml(ROOT / exp_cfg["data_config"])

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

    model_cfg = load_yaml(ROOT / exp_cfg["model_config"])
    regime_cfg = load_yaml(ROOT / exp_cfg["regime_config"])

    seed = int(args.override_seed) if args.override_seed is not None else int(exp_cfg["seed"])
    exp_cfg["seed"] = seed
    return exp_cfg, data_cfg, model_cfg, regime_cfg, seed


def _build_array_datasets_from_payload(payload: dict, flatten_input: bool):
    train_ds = ArrayDataset(payload["train_x"], payload["train_y"], flatten_input=flatten_input)
    val_ds = ArrayDataset(payload["val_x"], payload["val_y"], flatten_input=flatten_input)
    test_ds = ArrayDataset(payload["test_x"], payload["test_y"], flatten_input=flatten_input)
    return train_ds, val_ds, test_ds


def _resolve_dataset_cache_path(args: argparse.Namespace, exp_cfg: dict, data_cfg: dict, seed: int) -> Path:
    if args.dataset_cache_path is not None:
        return ROOT / args.dataset_cache_path if not Path(args.dataset_cache_path).is_absolute() else Path(args.dataset_cache_path)
    return default_dataset_cache_path(
        root=ROOT,
        task=exp_cfg["task"],
        data_cfg=data_cfg,
        regime_cfg_path=exp_cfg["regime_config"],
        seed=seed,
        num_trajectories=args.num_trajectories,
        n_steps=args.n_steps,
        transient_steps=args.transient_steps,
    )


def main() -> None:
    args = parse_args()
    exp_cfg, data_cfg, model_cfg, regime_cfg, seed = _load_resolved_configs(args)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model_name = model_cfg["name"].lower()
    flatten_input = model_name == "mlp"

    normalize_enabled = bool(data_cfg.get("normalize", False))
    y_inverse_transform = None
    dataset_cache_path = None

    if args.use_dataset_cache or args.dataset_cache_path is not None:
        dataset_cache_path = _resolve_dataset_cache_path(args, exp_cfg, data_cfg, seed)
        if not dataset_cache_path.exists():
            raise FileNotFoundError(
                f"Dataset cache not found: {dataset_cache_path}\n"
                f"Prepare the dataset cache first or run without --use-dataset-cache."
            )
        payload = load_prepared_dataset(dataset_cache_path)
        train_ds, val_ds, test_ds = _build_array_datasets_from_payload(payload, flatten_input=flatten_input)
        normalize_enabled = bool(payload.get("normalize_enabled", False))
        if normalize_enabled:
            y_standardizer = Standardizer(
                mean=payload["y_mean"].cpu().numpy(),
                std=payload["y_std"].cpu().numpy(),
            )
            y_inverse_transform = y_standardizer.inverse_torch
    else:
        trajectories = generate_trajectories(
            n_ref=int(data_cfg["n_ref"]),
            dt_solver=float(data_cfg["dt_solver"]),
            num_trajectories=args.num_trajectories,
            n_steps=args.n_steps,
            transient_steps=args.transient_steps,
            seed=seed,
            domain_length=float(data_cfg["domain_length"]),
        )

        train_ds, val_ds, test_ds = build_datasets(
            task=exp_cfg["task"],
            data_cfg=data_cfg,
            regime_cfg=regime_cfg,
            trajectories=trajectories,
            seed=seed,
            flatten_input=flatten_input,
        )

        if normalize_enabled:
            from src.datasets.normalization import Standardizer as _Standardizer, apply_standardization_inplace

            x_standardizer = _Standardizer.fit(train_ds.samples_x)
            y_standardizer = _Standardizer.fit(train_ds.samples_y)
            apply_standardization_inplace(train_ds, x_standardizer, y_standardizer)
            apply_standardization_inplace(val_ds, x_standardizer, y_standardizer)
            apply_standardization_inplace(test_ds, x_standardizer, y_standardizer)
            y_inverse_transform = y_standardizer.inverse_torch

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    batch_size = int(exp_cfg["batch_size"])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=train_generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = build_model(model_cfg=model_cfg, data_cfg=data_cfg).to(device)

    monitor_metric = str(exp_cfg.get("monitor_metric", "relative_l2"))
    train_epochs = _resolve_epochs(exp_cfg)
    weight_decay = float(exp_cfg.get("weight_decay", 0.0))

    model, history, best_monitor_value, best_epoch = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=train_epochs,
        lr=float(exp_cfg["lr"]),
        weight_decay=weight_decay,
        patience=int(exp_cfg.get("patience", 10)),
        min_delta=float(exp_cfg.get("min_delta", 1e-5)),
        monitor_metric=monitor_metric,
        y_inverse_transform=y_inverse_transform,
    )

    test_metrics = evaluate_model(model, test_loader, device, y_inverse_transform=y_inverse_transform)
    latency = measure_inference_latency(model, test_loader, device)

    task_name = exp_cfg["task"]
    regime_name = Path(exp_cfg["regime_config"]).stem
    model_cfg_name = Path(exp_cfg["model_config"]).stem

    run_name_parts = [
        task_name,
        f"model={model_cfg['name']}",
        f"modelcfg={model_cfg_name}",
        f"regime={regime_name}",
        f"sensors={data_cfg['n_sensors']}",
        f"window={data_cfg['window']}",
        f"dtobs={data_cfg['dt_obs_stride']}",
        f"noise={data_cfg['noise_level']}",
        f"norm={'on' if normalize_enabled else 'off'}",
        f"seed={seed}",
        f"traj={args.num_trajectories}",
        f"steps={args.n_steps}",
        f"transient={args.transient_steps}",
    ]
    if task_name == "forecasting":
        run_name_parts.append(f"horizon={data_cfg['horizon']}")
    run_name = "__".join(run_name_parts)

    ckpt_dir = ensure_dir(ROOT / "outputs" / "checkpoints")
    metrics_dir = ensure_dir(ROOT / "outputs" / "metrics")

    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save(model.state_dict(), ckpt_path)

    result = {
        "run_name": run_name,
        "device": str(device),
        "best_monitor_value": best_monitor_value,
        "best_epoch": best_epoch,
        "monitor_metric": monitor_metric,
        "test_metrics": test_metrics,
        "latency": latency,
        "num_parameters": count_parameters(model),
        "history": history,
        "data_cfg": data_cfg,
        "model_cfg": model_cfg,
        "model_config_name": model_cfg_name,
        "regime_cfg": regime_cfg,
        "experiment_cfg": exp_cfg,
        "normalization_enabled": normalize_enabled,
        "runtime_args": {
            "num_trajectories": args.num_trajectories,
            "n_steps": args.n_steps,
            "transient_steps": args.transient_steps,
            "override_n_sensors": args.override_n_sensors,
            "override_dt_obs_stride": args.override_dt_obs_stride,
            "override_horizon": args.override_horizon,
            "override_noise_level": args.override_noise_level,
            "override_seed": args.override_seed,
            "use_dataset_cache": bool(args.use_dataset_cache or args.dataset_cache_path is not None),
            "dataset_cache_path": str(dataset_cache_path) if dataset_cache_path is not None else None,
        },
    }

    metrics_path = metrics_dir / f"{run_name}.json"
    save_json(result, metrics_path)

    print("Checkpoint:", ckpt_path)
    print("Metrics   :", metrics_path)
    print("Test      :", test_metrics)
    print("Latency   :", latency)


if __name__ == "__main__":
    main()
