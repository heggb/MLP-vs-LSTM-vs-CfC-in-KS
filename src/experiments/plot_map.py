from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from src.ks.initial_conditions import make_initial_state
from src.ks.solver import simulate_ks
from src.observations.noise import apply_noise
from src.observations.sensors import make_uniform_sensor_indices, observe_states
from src.utils.io import ensure_dir

ROOT = Path(__file__).resolve().parents[2]
plt.rcParams["font.family"] = "DejaVu Sans"


def parse_int_list(text: str) -> list[int]:
    if not text.strip():
        return []
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-ref", type=int, default=128)
    parser.add_argument("--domain-length", type=float, default=64.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--n-steps", type=int, default=1500)
    parser.add_argument("--transient-steps", type=int, default=1000)
    parser.add_argument("--n-sensors", type=int, default=8)
    parser.add_argument("--noise-level", type=float, default=0.02)
    parser.add_argument("--num-trajectories", type=int, default=4)
    parser.add_argument("--trajectory-index", type=int, default=0)
    parser.add_argument("--snapshot-times", type=str, default="0,50,100,200,400,800")
    parser.add_argument("--persistence-horizons", type=str, default="1,5,10,20,50,100,150")
    parser.add_argument("--out-dir", type=str, default="outputs/plots/data_examples")
    return parser.parse_args()


def generate_trajectories(n_ref, domain_length, dt, n_steps, transient_steps, num_trajectories):
    trajectories = []
    for trajectory_idx in range(num_trajectories):
        rng = np.random.default_rng(42 + trajectory_idx)
        initial_state = make_initial_state(n_ref=n_ref, domain_length=domain_length, rng=rng)
        states = simulate_ks(n_ref=n_ref, dt=dt, n_steps=n_steps, transient_steps=transient_steps, initial_state=initial_state, domain_length=domain_length)
        trajectories.append(states)
    return trajectories


def build_example_data(n_ref, domain_length, dt, n_steps, transient_steps, n_sensors, noise_level, num_trajectories, trajectory_index):
    trajectories = generate_trajectories(n_ref, domain_length, dt, n_steps, transient_steps, num_trajectories)
    trajectory_index = max(0, min(trajectory_index, len(trajectories) - 1))
    states = trajectories[trajectory_index]
    sensor_indices = make_uniform_sensor_indices(n_ref, n_sensors)
    clean_obs = observe_states(states, sensor_indices)
    rng = np.random.default_rng(12345 + trajectory_index)
    noisy_obs = apply_noise(clean_obs, mode="gaussian", noise_level=noise_level, rng=rng)
    x = np.linspace(0.0, domain_length, n_ref, endpoint=False)
    t = np.arange(states.shape[0]) * dt
    return trajectories, states, clean_obs, noisy_obs, sensor_indices, x, t


def plot_field_heatmap(states, sensor_indices, x, t, out_path):
    plt.figure(figsize=(10, 5))
    plt.imshow(states, aspect="auto", origin="lower", extent=[x.min(), x.max(), t.min(), t.max()], cmap="coolwarm")
    plt.colorbar(label="u(x,t)")
    for sensor_index in sensor_indices:
        plt.axvline(x[x.size-1 if sensor_index >= x.size else sensor_index], linestyle="--", linewidth=1, color="white", alpha=0.6)
    plt.xlabel("Пространственная координата x")
    plt.ylabel("Время t")
    plt.title("Поле Куромото–Сивашинского u(x,t) и положения датчиков")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_field_surface(states, x, t, out_path):
    xx, tt = np.meshgrid(x, t)
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(xx, tt, states, cmap=cm.viridis, linewidth=0, antialiased=True)
    ax.set_xlabel("Пространственная координата x")
    ax.set_ylabel("Время t")
    ax.set_zlabel("u(x,t)")
    ax.set_title("3D-поверхность поля KS")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_observation_heatmap(clean_obs, noisy_obs, t, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    im0 = axes[0].imshow(clean_obs, aspect="auto", origin="lower", extent=[0, clean_obs.shape[1] - 1, t.min(), t.max()], cmap="coolwarm")
    axes[0].set_title("Чистые наблюдения датчиков")
    axes[0].set_xlabel("Индекс датчика")
    axes[0].set_ylabel("Время t")
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].imshow(noisy_obs, aspect="auto", origin="lower", extent=[0, noisy_obs.shape[1] - 1, t.min(), t.max()], cmap="coolwarm")
    axes[1].set_title("Шумные наблюдения датчиков")
    axes[1].set_xlabel("Индекс датчика")
    fig.colorbar(im1, ax=axes[1])
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_state_snapshots(states, sensor_indices, x, snapshot_times, out_path):
    if not snapshot_times:
        snapshot_times = [0, states.shape[0] // 4, states.shape[0] // 2, states.shape[0] - 1]
    snapshot_times = [max(0, min(time_idx, states.shape[0] - 1)) for time_idx in snapshot_times]
    plt.figure(figsize=(10, 5))
    for time_index in snapshot_times:
        plt.plot(x, states[time_index], label=f"t={time_index}")
    reference_time = snapshot_times[min(len(snapshot_times) - 1, 2)]
    plt.scatter(x[sensor_indices], states[reference_time, sensor_indices], marker="o", s=35, label=f"датчики при t={reference_time}")
    plt.xlabel("Пространственная координата x")
    plt.ylabel("u")
    plt.title("Срезы поля KS по пространству")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_spatial_spectrum(trajectories, out_path):
    all_states = np.concatenate(trajectories, axis=0)
    fft_vals = np.fft.rfft(all_states, axis=1)
    power = np.mean(np.abs(fft_vals) ** 2, axis=0)
    plt.figure(figsize=(8, 4))
    plt.semilogy(power, marker="o")
    plt.xlabel("Пространственная мода")
    plt.ylabel("Средняя мощность")
    plt.title("Средний пространственный спектр")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_temporal_change(states, dt, out_path):
    diff_from_start = np.sqrt(np.mean((states - states[0:1]) ** 2, axis=1))
    step_to_step = np.sqrt(np.mean((states[1:] - states[:-1]) ** 2, axis=1))
    t_full = np.arange(states.shape[0]) * dt
    t_step = np.arange(1, states.shape[0]) * dt
    plt.figure(figsize=(10, 4))
    plt.plot(t_full, diff_from_start, label="RMS-расстояние от u(0)")
    plt.plot(t_step, step_to_step, label="RMS-изменение между соседними шагами")
    plt.xlabel("Время t")
    plt.ylabel("RMS-разность")
    plt.title("Временная изменчивость траектории KS")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def compute_persistence_errors(trajectories, horizons):
    valid_horizons, errors = [], []
    for horizon in horizons:
        if horizon <= 0:
            continue
        rel_values = []
        for states in trajectories:
            if horizon >= len(states):
                continue
            future = states[horizon:]
            current = states[:-horizon]
            numerator = np.linalg.norm(future - current, axis=1)
            denominator = np.linalg.norm(future, axis=1)
            rel_values.append(numerator / (denominator + 1e-8))
        if rel_values:
            valid_horizons.append(horizon)
            errors.append(float(np.mean(np.concatenate(rel_values))))
    return valid_horizons, errors


def plot_persistence_difficulty(trajectories, horizons, out_path):
    valid_horizons, errors = compute_persistence_errors(trajectories, horizons)
    plt.figure(figsize=(8, 4))
    plt.plot(valid_horizons, errors, marker="o")
    plt.xlabel("Горизонт")
    plt.ylabel("Средняя относительная ошибка persistence")
    plt.title("Сложность прогноза через persistence baseline")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(ROOT / args.out_dir)
    snapshot_times = parse_int_list(args.snapshot_times)
    persistence_horizons = parse_int_list(args.persistence_horizons)
    trajectories, states, clean_obs, noisy_obs, sensor_indices, x, t = build_example_data(args.n_ref, args.domain_length, args.dt, args.n_steps, args.transient_steps, args.n_sensors, args.noise_level, args.num_trajectories, args.trajectory_index)
    plot_field_heatmap(states, sensor_indices, x, t, out_dir / "ks_field_heatmap.png")
    plot_field_surface(states, x, t, out_dir / "ks_field_surface_3d.png")
    plot_observation_heatmap(clean_obs, noisy_obs, t, out_dir / "sensor_observations.png")
    plot_state_snapshots(states, sensor_indices, x, snapshot_times, out_dir / "state_snapshots.png")
    plot_spatial_spectrum(trajectories, out_dir / "spatial_spectrum.png")
    plot_temporal_change(states, args.dt, out_dir / "trajectory_temporal_change.png")
    plot_persistence_difficulty(trajectories, persistence_horizons, out_dir / "persistence_difficulty.png")
    print(f"Сохранено в: {out_dir}")


if __name__ == "__main__":
    main()
