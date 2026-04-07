from __future__ import annotations

import numpy as np


def add_gaussian_noise(
    observations: np.ndarray,
    noise_level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if noise_level < 0:
        raise ValueError("noise_level must be non-negative")

    scale = float(np.std(observations))
    sigma = noise_level * scale
    noise = rng.normal(loc=0.0, scale=sigma, size=observations.shape)
    return observations + noise


def apply_noise(
    observations: np.ndarray,
    mode: str = "gaussian",
    noise_level: float = 0.02,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    if mode == "gaussian":
        return add_gaussian_noise(observations, noise_level, rng=rng)

    raise ValueError(f"Unsupported noise mode: {mode}")