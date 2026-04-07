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
    parser.add_argument("--task", type=str, default="forecasting", choices=["reconstruction", "forecasting"])
    parser.add_argument("--models", nargs="+", default=["mlp", "lstm", "cfc"])
    parser.add_argument("--model-config-names", nargs="+", default=None)
    parser.add_argument("--sensors", type=int, default=32)
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--noise-level", type=float, default=0.02)
    parser.add_argument("--dt-obs-stride", type=int, default=1)
    parser.add_argument("--regime-train-input", type=str, default="noisy")
    parser.add_argument("--regime-test-input", type=str, default="noisy")
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def main() -> None:
    args = parse_args()
    df = pd.read_csv(ROOT / args.input)
    df = df[(df["task"] == args.task) & (df["n_sensors"] == args.sensors) & (df["window"] == args.window) & (df["noise_level"] == args.noise_level) & (df["dt_obs_stride"] == args.dt_obs_stride) & (df["model"].isin(args.models)) & (df["regime_train_input"] == args.regime_train_input) & (df["regime_test_input"] == args.regime_test_input)]
    if args.horizon is not None:
        df = df[df["horizon"] == args.horizon]
    if args.model_config_names is not None:
        df = df[df["model_config_name"].isin(args.model_config_names)]
    if df.empty:
        raise ValueError("Нет строк для графика scaling study")
    df = df.copy()
    df["plot_label"] = df["model_config_name"].fillna(df["model"]).map(model_label)
    grouped = df.groupby(["model", "plot_label", "num_parameters"], as_index=False).agg(test_relative_l2_mean=("test_relative_l2", "mean"), test_relative_l2_std=("test_relative_l2", "std"), n_runs=("test_relative_l2", "count"))
    grouped["test_relative_l2_std"] = grouped["test_relative_l2_std"].fillna(0.0)
    plt.figure(figsize=(8, 5))
    for model in sorted(grouped["model"].unique()):
        sub = grouped[grouped["model"] == model].sort_values(by=["num_parameters"])
        plt.errorbar(sub["num_parameters"], sub["test_relative_l2_mean"], yerr=sub["test_relative_l2_std"], marker="o", capsize=4, label=model_label(model))
        for _, row in sub.iterrows():
            plt.annotate(row["plot_label"], (row["num_parameters"], row["test_relative_l2_mean"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    plt.xlabel("Число параметров")
    plt.ylabel("Relative L2")
    plt.title(f"{task_label(args.task)}: масштабирование внутри семейства")
    plt.legend()
    plt.tight_layout()
    out = ensure_dir(ROOT / args.out_dir) / f"scaling_study_relative_l2_{args.task}_sensors={args.sensors}.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(grouped.to_string(index=False))
    print(f"Сохранено: {out}")


if __name__ == "__main__":
    main()
