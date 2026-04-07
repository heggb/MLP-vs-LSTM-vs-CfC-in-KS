from __future__ import annotations

import numpy as np


def make_uniform_sensor_indices(n_ref: int, n_sensors: int) -> np.ndarray:
    if n_sensors <= 0:
        raise ValueError("n_sensors must be positive")
    if n_sensors > n_ref:
        raise ValueError("n_sensors cannot exceed n_ref")

    indices = np.linspace(0, n_ref - 1, n_sensors, dtype=int)
    return np.unique(indices)


def observe_states(states: np.ndarray, sensor_indices: np.ndarray) -> np.ndarray:
    """
    states: [T, N]
    sensor_indices: [m]
    returns: [T, m]
    """
    if states.ndim != 2:
        raise ValueError("states must have shape [T, N]")
    return states[:, sensor_indices]