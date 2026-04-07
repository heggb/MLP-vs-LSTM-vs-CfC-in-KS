from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.experiments.plot_labels_ru import model_label, task_label

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams["font.family"] = "DejaVu Sans"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="outputs/tables/all_results.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/plots")
    parser.add_argument("--task", type=str, default=None, choices=["reconstruction", "forecasting"])
    parser.add_argument("--noise-level", type=float, default=0.02)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--dt-obs-stride", type=int, default=1)
    parser.add_argument("--regime-train-input", type=str, default="noisy")
    parser.add_argument("--regime-test-input", type=str, default="noisy")
    parser.add_argument("--models", nargs="+", default=["mlp", "lstm", "cfc"], choices=["mlp", "lstm", "cfc"])
    parser.add_argument("--model-config-names", nargs="+", default=None)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def prepare_sensor_sweep(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filtered = df.copy()
    filtered = filtered[(filtered["noise_level"] == args.noise_level) & (filtered["window"] == args.window) & (filtered["dt_obs_stride"] == args.dt_obs_stride) & (filtered["regime_train_input"] == args.regime_train_input) & (filtered["regime_test_input"] == args.regime_test_input) & (filtered["model"].isin(args.models))]
    if args.horizon is not None:
        filtered = filtered[filtered["horizon"] == args.horizon]
    if args.task is not None:
        filtered = filtered[filtered["task"] == args.task]
    if args.model_config_names is not None:
        filtered = filtered[filtered["model_config_name"].isin(args.model_config_names)]
    if filtered.empty:
        raise ValueError("Нет строк для построения графика по числу датчиков.")
    filtered = filtered.copy()
    filtered["plot_label"] = filtered["model_config_name"].fillna(filtered["model"]).map(model_label)
    grouped = filtered.groupby(["task", "plot_label", "n_sensors"], as_index=False).agg(
        test_relative_l2_mean=("test_relative_l2", "mean"),
        test_relative_l2_std=("test_relative_l2", "std"),
        test_mse_mean=("test_mse", "mean"),
        test_mse_std=("test_mse", "std"),
        latency_ms_mean=("latency_ms_per_sample", "mean"),
        latency_ms_std=("latency_ms_per_sample", "std"),
        n_runs=("test_relative_l2", "count"),
    )
    for col in ["test_relative_l2_std", "test_mse_std", "latency_ms_std"]:
        grouped[col] = grouped[col].fillna(0.0)
    return grouped.sort_values(["task", "plot_label", "n_sensors"])


def plot_sensor_metric(df: pd.DataFrame, task: str, value_col: str, std_col: str, ylabel: str, out_path: Path, title_suffix: str) -> None:
    task_df = df[df["task"] == task].copy()
    labels = sorted(task_df["plot_label"].unique())
    plt.figure(figsize=(8, 5))
    for label in labels:
        model_df = task_df[task_df["plot_label"] == label].sort_values("n_sensors")
        plt.errorbar(model_df["n_sensors"], model_df[value_col], yerr=model_df[std_col], marker="o", capsize=4, label=label)
    plt.xlabel("Число датчиков")
    plt.ylabel(ylabel)
    plt.title(f"{task_label(task)}: {title_suffix}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Сохранено: {out_path}")


def main() -> None:
    args = parse_args()
    df = pd.read_csv(ROOT / args.input)
    out_dir = ensure_dir(ROOT / args.out_dir)
    sweep_df = prepare_sensor_sweep(df=df, args=args)
    for task in sorted(sweep_df["task"].unique()):
        plot_sensor_metric(sweep_df, task, "test_relative_l2_mean", "test_relative_l2_std", "Relative L2", out_dir / f"sensor_sweep_relative_l2_{task}.png", "зависимость качества от числа датчиков")
        plot_sensor_metric(sweep_df, task, "test_mse_mean", "test_mse_std", "MSE", out_dir / f"sensor_sweep_mse_{task}.png", "зависимость MSE от числа датчиков")
        plot_sensor_metric(sweep_df, task, "latency_ms_mean", "latency_ms_std", "Латентность, мс/образец", out_dir / f"sensor_sweep_latency_{task}.png", "латентность")


if __name__ == "__main__":
    main()
