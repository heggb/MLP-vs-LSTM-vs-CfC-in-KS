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
    parser.add_argument("--input", type=str, default="outputs/tables/aggregate_results.csv")
    parser.add_argument("--out-dir", type=str, default="outputs/plots")
    parser.add_argument("--regime-train-input", type=str, default=None)
    parser.add_argument("--regime-test-input", type=str, default=None)
    parser.add_argument("--task", type=str, default=None, choices=["reconstruction", "forecasting"])
    parser.add_argument("--n-sensors", type=int, default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--noise-level", type=float, default=None)
    parser.add_argument("--dt-obs-stride", type=int, default=None)
    parser.add_argument("--num-trajectories", type=int, default=None)
    parser.add_argument("--n-steps", type=int, default=None)
    parser.add_argument("--transient-steps", type=int, default=None)
    parser.add_argument("--normalization-enabled", type=str, default=None, choices=["on", "off"])
    parser.add_argument("--model-config-names", nargs="+", default=None)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_results(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Не найден агрегированный CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    required_columns = {"task", "model", "test_mse_mean", "test_relative_l2_mean", "test_relative_l2_std", "num_parameters", "latency_ms_per_sample_mean"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"В aggregate CSV отсутствуют колонки: {sorted(missing)}")
    return df


def apply_filters(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    filtered = df.copy()
    scalar_filters = {
        "task": args.task,
        "regime_train_input": args.regime_train_input,
        "regime_test_input": args.regime_test_input,
        "n_sensors": args.n_sensors,
        "window": args.window,
        "horizon": args.horizon,
        "noise_level": args.noise_level,
        "dt_obs_stride": args.dt_obs_stride,
        "num_trajectories": args.num_trajectories,
        "n_steps": args.n_steps,
        "transient_steps": args.transient_steps,
    }
    for col, value in scalar_filters.items():
        if value is not None and col in filtered.columns:
            filtered = filtered[filtered[col] == value]
    if args.normalization_enabled is not None and "normalization_enabled" in filtered.columns:
        filtered = filtered[filtered["normalization_enabled"] == (args.normalization_enabled == "on")]
    if args.model_config_names is not None and "model_config_name" in filtered.columns:
        filtered = filtered[filtered["model_config_name"].isin(args.model_config_names)]
    if filtered.empty:
        raise ValueError("Нет данных, соответствующих выбранным фильтрам.")
    filtered = filtered.copy()
    filtered["plot_label"] = filtered["model_config_name"].fillna(filtered["model"]).map(model_label)
    return filtered


def aggregate_for_plot(df: pd.DataFrame, value_col: str, std_col: str | None = None) -> pd.DataFrame:
    grouped = df.groupby(["task", "plot_label"], as_index=False).agg(
        value=(value_col, "mean"),
        value_std_from_rows=(value_col, "std"),
        fallback_std=(std_col, "mean") if std_col is not None else (value_col, "size"),
        num_parameters=("num_parameters", "first"),
    )
    if std_col is not None:
        grouped["error"] = grouped["value_std_from_rows"].fillna(grouped["fallback_std"]).fillna(0.0)
    else:
        grouped["error"] = 0.0
    return grouped.sort_values(["task", "plot_label"])


def plot_metric_by_task(df: pd.DataFrame, mean_col: str, std_col: str | None, ylabel: str, out_dir: Path, filename_prefix: str, title_suffix: str) -> None:
    plot_df = aggregate_for_plot(df, value_col=mean_col, std_col=std_col)
    for task in sorted(plot_df["task"].unique()):
        task_df = plot_df[plot_df["task"] == task].copy()
        plt.figure(figsize=(8, 5))
        plt.bar(task_df["plot_label"], task_df["value"], yerr=task_df["error"] if std_col else None, capsize=4)
        plt.title(f"{task_label(task)}: {title_suffix}")
        plt.xlabel("Конфигурация модели")
        plt.ylabel(ylabel)
        plt.xticks(rotation=15)
        plt.tight_layout()
        out_path = out_dir / f"{filename_prefix}_{task}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Сохранено: {out_path}")


def plot_combined_metric(df: pd.DataFrame, mean_col: str, ylabel: str, out_dir: Path, filename: str, title_suffix: str) -> None:
    plot_df = aggregate_for_plot(df, value_col=mean_col, std_col=None)
    pivot = plot_df.pivot(index="plot_label", columns="task", values="value")
    pivot = pivot.rename(columns={c: task_label(c) for c in pivot.columns})
    ax = pivot.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Конфигурация модели")
    ax.set_title(title_suffix)
    plt.xticks(rotation=15)
    plt.tight_layout()
    out_path = out_dir / filename
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Сохранено: {out_path}")


def plot_num_parameters(df: pd.DataFrame, out_dir: Path) -> None:
    plot_df = df.groupby(["task", "plot_label"], as_index=False).agg(num_parameters=("num_parameters", "first")).sort_values(["task", "plot_label"])
    for task in sorted(plot_df["task"].unique()):
        task_df = plot_df[plot_df["task"] == task].copy()
        plt.figure(figsize=(8, 5))
        plt.bar(task_df["plot_label"], task_df["num_parameters"])
        plt.title(f"{task_label(task)}: число параметров")
        plt.xlabel("Конфигурация модели")
        plt.ylabel("Обучаемые параметры")
        plt.xticks(rotation=15)
        plt.tight_layout()
        out_path = out_dir / f"num_parameters_{task}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Сохранено: {out_path}")
    if len(plot_df["task"].unique()) > 1:
        pivot = plot_df.pivot(index="plot_label", columns="task", values="num_parameters")
        pivot = pivot.rename(columns={c: task_label(c) for c in pivot.columns})
        ax = pivot.plot(kind="bar", figsize=(9, 5))
        ax.set_ylabel("Обучаемые параметры")
        ax.set_xlabel("Конфигурация модели")
        ax.set_title("Число параметров")
        plt.xticks(rotation=15)
        plt.tight_layout()
        out_path = out_dir / "num_parameters_combined.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Сохранено: {out_path}")


def main() -> None:
    args = parse_args()
    input_path = ROOT / args.input
    out_dir = ensure_dir(ROOT / args.out_dir)
    df = load_results(input_path)
    df = apply_filters(df=df, args=args)
    plot_metric_by_task(df, "test_relative_l2_mean", "test_relative_l2_std", "Relative L2", out_dir, "relative_l2", "относительная ошибка")
    plot_metric_by_task(df, "test_mse_mean", "test_mse_std", "MSE", out_dir, "mse", "среднеквадратичная ошибка")
    plot_metric_by_task(df, "latency_ms_per_sample_mean", "latency_ms_per_sample_std", "Латентность, мс/образец", out_dir, "latency_ms", "латентность")
    plot_num_parameters(df, out_dir)
    if len(df["task"].unique()) > 1:
        plot_combined_metric(df, "test_relative_l2_mean", "Relative L2", out_dir, "relative_l2_combined.png", "Сравнение Relative L2")


if __name__ == "__main__":
    main()
