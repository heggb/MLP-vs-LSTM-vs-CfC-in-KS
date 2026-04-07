from __future__ import annotations

import numpy as np


def _etdrk4_coefficients(linear_operator: np.ndarray, dt: float, m: int = 16):
    exp_full = np.exp(dt * linear_operator)
    exp_half = np.exp(dt * linear_operator / 2.0)

    roots = np.exp(1j * np.pi * (np.arange(1, m + 1) - 0.5) / m)
    lr = dt * linear_operator[:, None] + roots[None, :]

    q = dt * np.real(np.mean((np.exp(lr / 2.0) - 1.0) / lr, axis=1))
    f1 = dt * np.real(
        np.mean(
            (-4.0 - lr + np.exp(lr) * (4.0 - 3.0 * lr + lr**2)) / (lr**3),
            axis=1,
        )
    )
    f2 = dt * np.real(
        np.mean(
            (2.0 + lr + np.exp(lr) * (-2.0 + lr)) / (lr**3),
            axis=1,
        )
    )
    f3 = dt * np.real(
        np.mean(
            (-4.0 - 3.0 * lr - lr**2 + np.exp(lr) * (4.0 - lr)) / (lr**3),
            axis=1,
        )
    )
    return exp_full, exp_half, q, f1, f2, f3


def simulate_ks(
    n_ref: int = 64,
    dt: float = 0.01,
    n_steps: int = 500,
    domain_length: float = 64.0,
    initial_state: np.ndarray | None = None,
    transient_steps: int = 0,
) -> np.ndarray:
    """Simulate the periodic Kuramoto-Sivashinsky equation.

    Returns an array of shape [n_steps, n_ref].
    PDE: u_t = -u u_x - u_xx - u_xxxx.
    """
    if n_ref <= 0 or n_ref % 2 != 0:
        raise ValueError("n_ref must be a positive even integer")
    if dt <= 0:
        raise ValueError("dt must be positive")
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if transient_steps < 0:
        raise ValueError("transient_steps must be non-negative")
    if domain_length <= 0:
        raise ValueError("domain_length must be positive")

    x = domain_length * np.arange(n_ref) / n_ref

    if initial_state is None:
        state0 = np.cos(x / 16.0) * (1.0 + np.sin(x / 16.0))
    else:
        if initial_state.shape != (n_ref,):
            raise ValueError(f"initial_state must have shape ({n_ref},)")
        state0 = initial_state.astype(np.float64, copy=True)

    dx = domain_length / n_ref
    wavenumbers = 2.0 * np.pi * np.fft.fftfreq(n_ref, d=dx)
    linear_operator = wavenumbers**2 - wavenumbers**4

    exp_full, exp_half, q, f1, f2, f3 = _etdrk4_coefficients(linear_operator, dt)

    def nonlinear_term(state_hat: np.ndarray) -> np.ndarray:
        state = np.fft.ifft(state_hat).real
        return -0.5j * wavenumbers * np.fft.fft(state * state)

    state_hat = np.fft.fft(state0)
    total_steps = transient_steps + n_steps
    states = np.zeros((n_steps, n_ref), dtype=np.float64)

    output_index = 0
    for step in range(total_steps):
        nonlinear = nonlinear_term(state_hat)
        a = exp_half * state_hat + q * nonlinear
        nonlinear_a = nonlinear_term(a)
        b = exp_half * state_hat + q * nonlinear_a
        nonlinear_b = nonlinear_term(b)
        c = exp_half * a + q * (2.0 * nonlinear_b - nonlinear)
        nonlinear_c = nonlinear_term(c)

        state_hat = (
            exp_full * state_hat
            + f1 * nonlinear
            + 2.0 * f2 * (nonlinear_a + nonlinear_b)
            + f3 * nonlinear_c
        )

        if step >= transient_steps:
            states[output_index] = np.fft.ifft(state_hat).real
            output_index += 1

    return states
