"""1D Black-Scholes Crank-Nicolson PDE & American Put PSOR Free-Boundary Solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import erf


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + float(erf(x / np.sqrt(2.0))))


def bs_price(s0: float, k: float, t: float, r: float, sigma: float, is_call: bool = True) -> float:
    if t <= 0.0:
        return max(s0 - k, 0.0) if is_call else max(k - s0, 0.0)
    sqrt_t = float(np.sqrt(t))
    d1 = (float(np.log(s0 / k)) + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc = float(np.exp(-r * t))
    if is_call:
        return s0 * _norm_cdf(d1) - k * disc * _norm_cdf(d2)
    return k * disc * _norm_cdf(-d2) - s0 * _norm_cdf(-d1)


@dataclass(frozen=True)
class PDE1DResult:
    s_grid: np.ndarray
    values: np.ndarray
    price_s0: float
    delta_s0: float
    gamma_s0: float


@dataclass(frozen=True)
class AmericanPSORResult:
    s_grid: np.ndarray
    values: np.ndarray
    price_s0: float
    european_s0: float
    early_exercise_premium: float
    tau_grid: np.ndarray
    free_boundary: np.ndarray


def crank_nicolson_european(
    s0: float,
    k: float,
    t_mat: float,
    r: float,
    sigma: float,
    is_call: bool = True,
    s_max: float = 300.0,
    n_s: int = 300,
    n_t: int = 200,
) -> PDE1DResult:
    """Crank-Nicolson 1D Black-Scholes PDE with Rannacher 4-half-step startup smoothing."""
    ds = s_max / n_s
    s = np.linspace(0.0, s_max, n_s + 1)
    v = np.maximum(s - k, 0.0) if is_call else np.maximum(k - s, 0.0)

    m = n_s - 1
    j = np.arange(1, n_s, dtype=float)
    a = 0.5 * (sigma * sigma * j * j - r * j)
    b = -(sigma * sigma * j * j + r)
    c = 0.5 * (sigma * sigma * j * j + r * j)

    dt = t_mat / n_t
    # Rannacher smoothing: first 2 steps split into 4 fully-implicit half-steps
    schedule: list[tuple[float, float]] = [(0.5 * dt, 1.0)] * 4 + [(dt, 0.5)] * (n_t - 2)

    tau = 0.0
    for step_dt, theta in schedule:
        tau_next = tau + step_dt
        v0_old = 0.0 if is_call else k * float(np.exp(-r * tau))
        vm_old = (s_max - k * float(np.exp(-r * tau))) if is_call else 0.0
        v0_new = 0.0 if is_call else k * float(np.exp(-r * tau_next))
        vm_new = (s_max - k * float(np.exp(-r * tau_next))) if is_call else 0.0

        # RHS = (I + (1 - theta) * dt * L) V^n
        rhs = (
            (1.0 - theta) * step_dt * a * v[:-2]
            + (1.0 + (1.0 - theta) * step_dt * b) * v[1:-1]
            + (1.0 - theta) * step_dt * c * v[2:]
        )
        rhs[0] += theta * step_dt * a[0] * v0_new
        rhs[-1] += theta * step_dt * c[-1] * vm_new

        # LHS banded tridiagonal: (I - theta * dt * L)
        ab = np.zeros((3, m), dtype=float)
        ab[0, 1:] = -theta * step_dt * c[:-1]
        ab[1, :] = 1.0 - theta * step_dt * b
        ab[2, :-1] = -theta * step_dt * a[1:]

        v_inner = solve_banded((1, 1), ab, rhs)
        v = np.empty(n_s + 1, dtype=float)
        v[0] = v0_new
        v[1:-1] = v_inner
        v[-1] = vm_new
        tau = tau_next
        _ = v0_old, vm_old

    price = float(np.interp(s0, s, v))
    dv = np.gradient(v, ds)
    d2v = np.gradient(dv, ds)
    delta = float(np.interp(s0, s, dv))
    gamma = float(np.interp(s0, s, d2v))
    return PDE1DResult(s_grid=s, values=v, price_s0=price, delta_s0=delta, gamma_s0=gamma)


def verify_cn_convergence_order(
    s0: float = 100.0,
    k: float = 100.0,
    t_mat: float = 1.0,
    r: float = 0.05,
    sigma: float = 0.20,
    grids: tuple[tuple[int, int], ...] = ((75, 50), (150, 100), (300, 200)),
) -> tuple[list[float], float]:
    """Computes Crank-Nicolson absolute errors across refined grids and empirical O(h^p) slope."""
    exact = bs_price(s0, k, t_mat, r, sigma, is_call=True)
    errors = [
        abs(crank_nicolson_european(s0, k, t_mat, r, sigma, n_s=ns, n_t=nt).price_s0 - exact)
        for ns, nt in grids
    ]
    ratios = [np.log2(errors[i] / max(errors[i + 1], 1e-15)) for i in range(len(errors) - 1)]
    return errors, float(np.mean(ratios))


def psor_american_put(
    s0: float,
    k: float,
    t_mat: float,
    r: float,
    sigma: float,
    s_max: float = 250.0,
    n_s: int = 250,
    n_t: int = 160,
    omega: float = 1.25,
    tol: float = 1e-7,
) -> AmericanPSORResult:
    """American Put Linear Complementarity Problem via Crank-Nicolson + PSOR.

    Extracts both the American put value and the early-exercise free boundary S*(tau).
    """
    s = np.linspace(0.0, s_max, n_s + 1)
    payoff = np.maximum(k - s, 0.0)
    v = payoff.copy()

    j = np.arange(1, n_s, dtype=float)
    dt = t_mat / n_t
    alpha = 0.25 * dt * (sigma * sigma * j * j - r * j)
    beta = -0.5 * dt * (sigma * sigma * j * j + r)
    gamma_c = 0.25 * dt * (sigma * sigma * j * j + r * j)

    diag = 1.0 - beta
    tau_grid = np.linspace(dt, t_mat, n_t)
    free_boundary = np.zeros(n_t, dtype=float)

    for step in range(n_t):
        rhs = alpha * v[:-2] + (1.0 + beta) * v[1:-1] + gamma_c * v[2:]
        rhs[0] += alpha[0] * k  # V(0, tau) = K for American put

        x = v[1:-1].copy()
        g = payoff[1:-1]
        for _ in range(400):
            max_diff = 0.0
            for i in range(len(x)):
                left = x[i - 1] if i > 0 else 0.0
                right = x[i + 1] if i + 1 < len(x) else 0.0
                gs = (rhs[i] + alpha[i] * left + gamma_c[i] * right) / diag[i]
                cand = max(g[i], x[i] + omega * (gs - x[i]))
                diff = abs(cand - x[i])
                if diff > max_diff:
                    max_diff = diff
                x[i] = cand
            if max_diff < tol:
                break

        v[0] = k
        v[1:-1] = x
        v[-1] = 0.0

        # Free boundary S*(tau) = largest S where V(S, tau) == intrinsic payoff (K - S)
        ex_idx = np.where((v - payoff) <= 1e-4)[0]
        ex_idx = ex_idx[s[ex_idx] < k]
        free_boundary[step] = float(s[ex_idx[-1]]) if len(ex_idx) > 0 else 0.0

    am_price = float(np.interp(s0, s, v))
    eu_price = bs_price(s0, k, t_mat, r, sigma, is_call=False)
    return AmericanPSORResult(
        s_grid=s,
        values=v,
        price_s0=am_price,
        european_s0=eu_price,
        early_exercise_premium=am_price - eu_price,
        tau_grid=tau_grid,
        free_boundary=free_boundary,
    )
