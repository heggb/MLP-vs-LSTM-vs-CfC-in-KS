from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.experiments.data_pipeline import default_dataset_cache_path, generate_trajectories, load_prepared_dataset, split_trajectories
from src.models.factory import build_model

plt.rcParams["font.family"] = "DejaVu Sans"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-json", type=str, required=True)
    parser.add_argument("--selection", type=str, default="median", choices=["best", "median", "worst"])
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="outputs/presentation_examples")
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def inverse_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return x * std + mean


def standardize_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def resolve_dataset_cache_path(metrics: dict) -> Path:
    runtime = metrics["runtime_args"]
    explicit = runtime.get("dataset_cache_path")
    if explicit:
        return PROJECT_ROOT / "outputs" / "datasets" / Path(explicit).name
    exp_cfg = metrics["experiment_cfg"]
    data_cfg = metrics["data_cfg"]
    return default_dataset_cache_path(root=PROJECT_ROOT, task=exp_cfg["task"], data_cfg=data_cfg, regime_cfg_path=exp_cfg["regime_config"], seed=int(exp_cfg["seed"]), num_trajectories=int(runtime["num_trajectories"]), n_steps=int(runtime["n_steps"]), transient_steps=int(runtime["transient_steps"]))


def resolve_checkpoint_path(metrics: dict) -> Path:
    return PROJECT_ROOT / "outputs" / "checkpoints" / f"{metrics['run_name']}.pt"


def build_examples(metrics: dict):
    payload = load_prepared_dataset(resolve_dataset_cache_path(metrics))
    examples = []
    for split_name in ["test"]:
        x = payload[f"{split_name}_x"].cpu().numpy()
        y = payload[f"{split_name}_y"].cpu().numpy()
        for i in range(x.shape[0]):
            examples.append({"x": x[i], "y": y[i]})
    return examples, payload


def load_norm_stats(payload: dict):
    if not bool(payload.get("normalize_enabled", False)):
        return {"normalize_enabled": False, "x_mean": None, "x_std": None, "y_mean": None, "y_std": None}
    return {"normalize_enabled": True, "x_mean": payload["x_mean"].cpu().numpy(), "x_std": payload["x_std"].cpu().numpy(), "y_mean": payload["y_mean"].cpu().numpy(), "y_std": payload["y_std"].cpu().numpy()}


def predict_one(model, x_arr, device):
    x_tensor = torch.from_numpy(x_arr).float().unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(x_tensor).squeeze(0).cpu().numpy()
    return pred.astype(np.float32)


def rel_l2(pred, target):
    return float(np.linalg.norm(pred - target) / (np.linalg.norm(target) + 1e-8))


def choose_example(model, examples, device, selection, sample_index):
    preds, errors = [], []
    for ex in examples:
        pred = predict_one(model, ex["x"], device)
        preds.append(pred)
        errors.append(rel_l2(pred, ex["y"]))
    order = np.argsort(np.asarray(errors))
    if sample_index is not None:
        idx = max(0, min(sample_index, len(examples) - 1))
    elif selection == "best":
        idx = int(order[0])
    elif selection == "worst":
        idx = int(order[-1])
    else:
        idx = int(order[len(order)//2])
    return idx, examples[idx], preds[idx], float(errors[idx])


def make_x_grid(data_cfg: dict) -> np.ndarray:
    n_ref = int(data_cfg["n_ref"])
    domain_length = float(data_cfg["domain_length"])
    return np.linspace(0.0, domain_length, n_ref, endpoint=False)


def infer_sensor_positions(data_cfg: dict) -> np.ndarray:
    n_ref = int(data_cfg["n_ref"])
    n_sensors = int(data_cfg["n_sensors"])
    return np.linspace(0, n_ref - 1, n_sensors, dtype=int)


def plot_reconstruction(example, pred, rel_l2_value, data_cfg, out_path):
    x = make_x_grid(data_cfg)
    sensor_idx = infer_sensor_positions(data_cfg)
    window = example["x"]
    sensor_values = window[-1, :len(sensor_idx)] if window.ndim == 2 else np.full(len(sensor_idx), np.nan)
    plt.figure(figsize=(10, 4.8))
    plt.plot(x, example["y"], linewidth=2.3, label="Истинное состояние")
    if window.ndim == 2:
        plt.scatter(x[sensor_idx], sensor_values, s=42, zorder=3, label="Разреженные наблюдения")
    plt.plot(x, pred, "--", linewidth=2.3, label="Восстановление модели")
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title(f"Пример восстановления | Relative L2={rel_l2_value:.3f}")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_forecasting(example, pred, rel_l2_value, data_cfg, out_path):
    x = make_x_grid(data_cfg)
    sensor_idx = infer_sensor_positions(data_cfg)
    window = example["x"]
    current_state_proxy = np.interp(x, x[sensor_idx], window[-1, :len(sensor_idx)]) if window.ndim == 2 else np.zeros_like(x)
    sensor_values = window[-1, :len(sensor_idx)] if window.ndim == 2 else np.full(len(sensor_idx), np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    axes[0].plot(x, current_state_proxy, linewidth=2.1, label="Текущее состояние (по наблюдениям)")
    if window.ndim == 2:
        axes[0].scatter(x[sensor_idx], sensor_values, s=40, zorder=3, label="Наблюдения")
    axes[0].set_title("Текущее состояние и наблюдения")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("u")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(x, example["y"], linewidth=2.3, label="Истинное будущее")
    axes[1].plot(x, pred, "--", linewidth=2.3, label="Прогноз модели")
    axes[1].plot(x, current_state_proxy, linewidth=1.5, alpha=0.35, label="Текущее состояние")
    axes[1].set_title(f"Прогноз на горизонт {int(data_cfg.get('horizon', 1))}")
    axes[1].set_xlabel("x")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.suptitle(f"Пример прогноза | Relative L2={rel_l2_value:.3f}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    args = parse_args()
    metrics = load_metrics(Path(args.metrics_json))
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = resolve_checkpoint_path(metrics)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    model_cfg = metrics["model_cfg"]
    data_cfg = metrics["data_cfg"]
    device = torch.device(args.device)
    model = build_model(model_cfg=model_cfg, data_cfg=data_cfg).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    examples, _payload = build_examples(metrics)
    idx, ex, pred, err = choose_example(model, examples, device, args.selection, args.sample_index)
    run_name = metrics["run_name"]
    if metrics["experiment_cfg"]["task"] == "reconstruction":
        out_path = out_dir / f"{run_name}__example_reconstruction.png"
        plot_reconstruction(ex, pred, err, data_cfg, out_path)
    else:
        out_path = out_dir / f"{run_name}__example_forecasting.png"
        plot_forecasting(ex, pred, err, data_cfg, out_path)
    print(f"Chosen sample index: {idx}")
    print(f"Relative L2       : {err:.6f}")
    print(f"Saved to          : {out_path}")


if __name__ == "__main__":
    main()
