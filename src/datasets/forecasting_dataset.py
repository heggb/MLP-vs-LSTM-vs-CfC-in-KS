from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from src.observations.noise import apply_noise
from src.observations.sensors import make_uniform_sensor_indices, observe_states


class ForecastingDataset(Dataset):
    def __init__(
        self,
        trajectories: list[np.ndarray],
        n_ref: int,
        n_sensors: int,
        window: int,
        horizon: int,
        noise_level: float,
        use_noisy_input: bool = True,
        flatten_input: bool = True,
        dt_obs_stride: int = 1,
        rng: np.random.Generator | None = None,
    ) -> None:
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if dt_obs_stride <= 0:
            raise ValueError("dt_obs_stride must be positive")

        self.samples_x: list[np.ndarray] = []
        self.samples_y: list[np.ndarray] = []

        sensor_indices = make_uniform_sensor_indices(n_ref, n_sensors)

        if rng is None:
            rng = np.random.default_rng()

        for states in trajectories:
            clean_obs_full = observe_states(states, sensor_indices)
            noisy_obs_full = apply_noise(
                clean_obs_full,
                mode="gaussian",
                noise_level=noise_level,
                rng=rng,
            )

            obs_full = noisy_obs_full if use_noisy_input else clean_obs_full
            start_t = (window - 1) * dt_obs_stride
            max_t = len(states) - 1 - horizon

            for t in range(start_t, max_t + 1):
                x_window = obs_full[
                    t - (window - 1) * dt_obs_stride : t + 1 : dt_obs_stride
                ]  # [window, m]
                y_target = states[t + horizon]  # [n_ref]

                if flatten_input:
                    x_sample = x_window.reshape(-1).astype(np.float32)
                else:
                    x_sample = x_window.astype(np.float32)

                self.samples_x.append(x_sample)
                self.samples_y.append(y_target.astype(np.float32))

    def __len__(self) -> int:
        return len(self.samples_x)

    def __getitem__(self, idx: int):
        x = torch.from_numpy(self.samples_x[idx])
        y = torch.from_numpy(self.samples_y[idx])
        return x, y