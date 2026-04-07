from __future__ import annotations

import numpy as np


def make_initial_state(
    n_ref: int,
    domain_length: float,
    rng: np.random.Generator,
    n_modes: int = 16,
    amplitude_scale: float = 0.8,
) -> np.ndarray:
    """Generate a smooth but nontrivial periodic initial condition for KS."""
    if n_ref <= 0:
        raise ValueError("n_ref must be positive")
    if domain_length <= 0:
        raise ValueError("domain_length must be positive")
    if n_modes <= 0:
        raise ValueError("n_modes must be positive")
    if amplitude_scale <= 0:
        raise ValueError("amplitude_scale must be positive")

    x = np.linspace(0.0, domain_length, n_ref, endpoint=False)
    state = np.zeros_like(x)

    for mode in range(1, n_modes + 1):
        amplitude = rng.normal() / (mode ** 0.7)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        state += amplitude * np.cos(2.0 * np.pi * mode * x / domain_length + phase)

    state -= state.mean()
    state_std = max(float(state.std()), 1e-8)
    state = amplitude_scale * state / state_std
    return state.astype(np.float64)
