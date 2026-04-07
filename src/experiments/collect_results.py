from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-dir", type=str, default="outputs/metrics")
    parser.add_argument("--out-dir", type=str, default="outputs/tables")
    return parser.parse_args()


def safe_get(mapping: dict | None, key: str, default=None):
    if mapping is None:
        return default
    return mapping.get(key, default)


def load_metric_file(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def flatten_result(result: dict, source_file: str) -> dict:
    experiment_cfg = result.get("experiment_cfg", {})
    model_cfg = result.get("model_cfg", {})
    data_cfg = result.get("data_cfg", {})
    regime_cfg = result.get("regime_cfg", {})
    test_metrics = result.get("test_metrics", {})
    latency = result.get("latency", {})
    runtime_args = result.get("runtime_args", {})

    dt_solver = safe_get(data_cfg, "dt_solver")
    dt_obs_stride = safe_get(data_cfg, "dt_obs_stride")
    window = safe_get(data_cfg, "window")
    obs_dt = None if dt_solver is None or dt_obs_stride is None else float(dt_solver) * int(dt_obs_stride)
    context_span = None if obs_dt is None or window is None else max(int(window) - 1, 0) * obs_dt

    return {
        "source_file": source_file,
        "run_name": result.get("run_name"),
        "task": safe_get(experiment_cfg, "task"),
        "model": safe_get(model_cfg, "name"),
        "model_config_name": result.get("model_config_name"),
        "regime_train_input": safe_get(regime_cfg, "train_input"),
        "regime_test_input": safe_get(regime_cfg, "test_input"),
        "seed": safe_get(experiment_cfg, "seed"),
        "epochs": safe_get(experiment_cfg, "epochs"),
        "max_epochs": safe_get(experiment_cfg, "max_epochs"),
        "batch_size": safe_get(experiment_cfg, "batch_size"),
        "lr": safe_get(experiment_cfg, "lr"),
        "weight_decay": safe_get(experiment_cfg, "weight_decay"),
        "patience": safe_get(experiment_cfg, "patience"),
        "monitor_metric": result.get("monitor_metric", safe_get(experiment_cfg, "monitor_metric", "relative_l2")),
        "best_monitor_value": result.get("best_monitor_value"),
        "best_epoch": result.get("best_epoch"),
        "n_ref": safe_get(data_cfg, "n_ref"),
        "n_sensors": safe_get(data_cfg, "n_sensors"),
        "window": window,
        "horizon": safe_get(data_cfg, "horizon"),
        "noise_level": safe_get(data_cfg, "noise_level"),
        "dt_solver": dt_solver,
        "dt_obs_stride": dt_obs_stride,
        "obs_dt": obs_dt,
        "context_span": context_span,
        "num_trajectories": safe_get(runtime_args, "num_trajectories"),
        "n_steps": safe_get(runtime_args, "n_steps"),
        "transient_steps": safe_get(runtime_args, "transient_steps"),
        "test_mse": test_metrics.get("mse"),
        "test_relative_l2": test_metrics.get("relative_l2"),
        "num_parameters": result.get("num_parameters"),
        "latency_ms_per_sample": latency.get("milliseconds_per_sample"),
        "latency_s_per_sample": latency.get("seconds_per_sample"),
        "normalization_enabled": result.get("normalization_enabled"),
    }


def build_aggregate_table(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = [
        "task",
        "model",
        "model_config_name",
        "regime_train_input",
        "regime_test_input",
        "normalization_enabled",
        "n_sensors",
        "window",
        "horizon",
        "noise_level",
        "dt_obs_stride",
        "num_trajectories",
        "n_steps",
        "transient_steps",
        "monitor_metric",
    ]

    grouped = df.groupby(group_cols, dropna=False).agg(
        test_mse_mean=("test_mse", "mean"),
        test_mse_std=("test_mse", "std"),
        test_relative_l2_mean=("test_relative_l2", "mean"),
        test_relative_l2_std=("test_relative_l2", "std"),
        latency_ms_per_sample_mean=("latency_ms_per_sample", "mean"),
        latency_ms_per_sample_std=("latency_ms_per_sample", "std"),
        best_epoch_mean=("best_epoch", "mean"),
        num_parameters=("num_parameters", "first"),
        dt_solver=("dt_solver", "first"),
        obs_dt=("obs_dt", "first"),
        context_span=("context_span", "first"),
        n_runs=("seed", "count"),
    ).reset_index()

    for col in [
        "test_mse_std",
        "test_relative_l2_std",
        "latency_ms_per_sample_std",
    ]:
        grouped[col] = grouped[col].fillna(0.0)

    return grouped.sort_values(by=["task", "model", "n_sensors", "noise_level", "dt_obs_stride"])


def main() -> None:
    args = parse_args()

    metrics_dir = ROOT / args.metrics_dir
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not metrics_dir.exists():
        raise FileNotFoundError(f"Metrics directory not found: {metrics_dir}")

    metric_files = sorted(metrics_dir.glob("*.json"))
    if not metric_files:
        raise FileNotFoundError(f"No metric JSON files found in: {metrics_dir}")

    rows = []
    for path in metric_files:
        result = load_metric_file(path)
        rows.append(flatten_result(result, source_file=path.name))

    df = pd.DataFrame(rows)

    full_csv = out_dir / "all_results.csv"
    full_json = out_dir / "all_results.json"
    df.to_csv(full_csv, index=False)
    df.to_json(full_json, orient="records", indent=2, force_ascii=False)

    aggregate_df = build_aggregate_table(df)
    aggregate_csv = out_dir / "aggregate_results.csv"
    aggregate_json = out_dir / "aggregate_results.json"
    aggregate_df.to_csv(aggregate_csv, index=False)
    aggregate_df.to_json(aggregate_json, orient="records", indent=2, force_ascii=False)

    print(f"Full table     : {full_csv}")
    print(f"Summary table  : {aggregate_csv}")
    print()
    print(aggregate_df.to_string(index=False))


if __name__ == "__main__":
    main()
