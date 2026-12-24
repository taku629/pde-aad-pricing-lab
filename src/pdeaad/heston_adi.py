"""2D Heston Stochastic Volatility PDE via Douglas-Rachford ADI & Semi-Analytical CF Reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class HestonParams:
    v0: float = 0.04
    kappa: float = 2.0
    theta: float = 0.04
    xi: float = 0.35
    rho: float = -0.65


@dataclass(frozen=True)
class HestonADIResult:
    s_grid: np.ndarray
    v_grid: np.ndarray
    surface: np.ndarray  # shape (n_s+1, n_v+1)
    price_s0_v0: float
    cf_reference: float
    abs_error: float


def _heston_cf(u: complex, t: float, s0: float, r: float, p: HestonParams) -> complex:
    i_u = 1j * u
    a = p.kappa * p.theta
    b = p.kappa
    d = np.sqrt((p.rho * p.xi * i_u - b) ** 2 + p.xi * p.xi * (i_u + u * u))
    g = (b - p.rho * p.xi * i_u - d) / (b - p.rho * p.xi * i_u + d)
    exp_dt = np.exp(-d * t)
    c_term = r * i_u * t + (a / (p.xi * p.xi)) * (
        (b - p.rho * p.xi * i_u - d) * t - 2.0 * np.log((1.0 - g * exp_dt) / (1.0 - g))
    )
    d_term = ((b - p.rho * p.xi * i_u - d) / (p.xi * p.xi)) * ((1.0 - exp_dt) / (1.0 - g * exp_dt))
    return complex(np.exp(c_term + d_term * p.v0 + i_u * np.log(s0)))


def heston_cf_call(s0: float, k: float, t: float, r: float, p: HestonParams) -> float:
    """Exact Heston European call price via Lewis / Gil-Pelaez Fourier inversion."""
    log_k = float(np.log(k))

    def integrand_p1(u: float) -> float:
        cf = _heston_cf(u - 1j, t, s0, r, p)
        cf_m1 = _heston_cf(-1j, t, s0, r, p)
        return float(np.real(np.exp(-1j * u * log_k) * cf / (1j * u * cf_m1)))

    def integrand_p2(u: float) -> float:
        cf = _heston_cf(u, t, s0, r, p)
        return float(np.real(np.exp(-1j * u * log_k) * cf / (1j * u)))

    p1 = 0.5 + (1.0 / np.pi) * quad(integrand_p1, 1e-6, 120.0, limit=200)[0]
    p2 = 0.5 + (1.0 / np.pi) * quad(integrand_p2, 1e-6, 120.0, limit=200)[0]
    return float(s0 * p1 - k * np.exp(-r * t) * p2)


def heston_adi_call(
    s0: float,
    k: float,
    t_mat: float,
    r: float,
    p: HestonParams,
    s_max: float = 260.0,
    v_max: float = 0.60,
    n_s: int = 80,
    n_v: int = 40,
    n_t: int = 80,
    theta_adi: float = 0.5,
) -> HestonADIResult:
    """2D Heston European Call PDE via Douglas-Rachford Alternating Direction Implicit (ADI).

    Splits L = A0 (mixed cross-derivative) + A1 (S-direction) + A2 (v-direction).
    Each time step solves N_v tridiagonal systems in S and N_s tridiagonal systems in v.
    """
    ds = s_max / n_s
    dv = v_max / n_v
    dt = t_mat / n_t

    s = np.linspace(0.0, s_max, n_s + 1)
    v = np.linspace(0.0, v_max, n_v + 1)

    # Initial payoff at tau = 0
    u = np.repeat(np.maximum(s - k, 0.0)[:, None], n_v + 1, axis=1)

    # Precompute S-direction tridiagonal coefficients for interior i=1..n_s-1, each j=1..n_v-1
    si = s[1:-1]
    vj = v[1:-1]

    def apply_a0(mat: np.ndarray) -> np.ndarray:
        """Explicit mixed derivative rho * xi * v * S * V_{Sv} on interior."""
        d2 = (
            mat[2:, 2:] - mat[2:, :-2] - mat[:-2, 2:] + mat[:-2, :-2]
        ) / (4.0 * ds * dv)
        return p.rho * p.xi * (si[:, None] * vj[None, :]) * d2

    def apply_a1(mat: np.ndarray) -> np.ndarray:
        """S-direction operator: 0.5*v*S^2*V_SS + r*S*V_S - 0.5*r*V on interior."""
        d1 = (mat[2:, 1:-1] - mat[:-2, 1:-1]) / (2.0 * ds)
        d2 = (mat[2:, 1:-1] - 2.0 * mat[1:-1, 1:-1] + mat[:-2, 1:-1]) / (ds * ds)
        return 0.5 * (si[:, None] ** 2) * vj[None, :] * d2 + r * si[:, None] * d1 - 0.5 * r * mat[1:-1, 1:-1]

    def apply_a2(mat: np.ndarray) -> np.ndarray:
        """v-direction operator: 0.5*xi^2*v*V_vv + kappa*(theta-v)*V_v - 0.5*r*V on interior."""
        d1 = (mat[1:-1, 2:] - mat[1:-1, :-2]) / (2.0 * dv)
        d2 = (mat[1:-1, 2:] - 2.0 * mat[1:-1, 1:-1] + mat[1:-1, :-2]) / (dv * dv)
        return (
            0.5 * (p.xi ** 2) * vj[None, :] * d2
            + p.kappa * (p.theta - vj[None, :]) * d1
            - 0.5 * r * mat[1:-1, 1:-1]
        )

    def apply_bc(mat: np.ndarray, tau_val: float) -> None:
        mat[0, :] = 0.0
        mat[-1, :] = s_max - k * float(np.exp(-r * tau_val))
        # Neumann at v = v_max
        mat[:, -1] = mat[:, -2]
        # Linear extrapolation at v = 0 (Feller boundary)
        mat[:, 0] = np.maximum(2.0 * mat[:, 1] - mat[:, 2], 0.0)

    m_s = n_s - 1
    m_v = n_v - 1

    # Precompute banded matrices for S-sweep (one per j=1..n_v-1)
    ab_s_list: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for j in range(m_v):
        vval = vj[j]
        sub = 0.5 * vval * si * si / (ds * ds) - r * si / (2.0 * ds)
        main = -vval * si * si / (ds * ds) - 0.5 * r
        sup = 0.5 * vval * si * si / (ds * ds) + r * si / (2.0 * ds)
        ab = np.zeros((3, m_s), dtype=float)
        ab[0, 1:] = -theta_adi * dt * sup[:-1]
        ab[1, :] = 1.0 - theta_adi * dt * main
        ab[2, :-1] = -theta_adi * dt * sub[1:]
        ab_s_list.append((ab, sub, sup))

    # Precompute banded matrix for v-sweep (shared across all i=1..n_s-1)
    sub_v = 0.5 * (p.xi ** 2) * vj / (dv * dv) - p.kappa * (p.theta - vj) / (2.0 * dv)
    main_v = -(p.xi ** 2) * vj / (dv * dv) - 0.5 * r
    sup_v = 0.5 * (p.xi ** 2) * vj / (dv * dv) + p.kappa * (p.theta - vj) / (2.0 * dv)
    ab_v = np.zeros((3, m_v), dtype=float)
    ab_v[0, 1:] = -theta_adi * dt * sup_v[:-1]
    ab_v[1, :] = 1.0 - theta_adi * dt * main_v
    ab_v[2, :-1] = -theta_adi * dt * sub_v[1:]
    # Neumann at v=v_max -> fold upper coefficient into last diagonal
    ab_v[1, -1] += -theta_adi * dt * sup_v[-1]

    tau = 0.0
    for _ in range(n_t):
        tau_next = tau + dt
        a0_u = apply_a0(u)
        a1_u = apply_a1(u)
        a2_u = apply_a2(u)

        # Predictor Y0 = U + dt * (A0 + A1 + A2) U
        y0 = u[1:-1, 1:-1] + dt * (a0_u + a1_u + a2_u)

        # S-direction implicit sweep: (I - theta*dt*A1) Y1 = Y0 - theta*dt*A1 U
        rhs_s = y0 - theta_adi * dt * a1_u
        y1 = np.empty_like(y0)
        bc_s_max = s_max - k * float(np.exp(-r * tau_next))
        for j in range(m_v):
            ab, _, sup = ab_s_list[j]
            col_rhs = rhs_s[:, j].copy()
            col_rhs[-1] += theta_adi * dt * sup[-1] * bc_s_max
            y1[:, j] = solve_banded((1, 1), ab, col_rhs)

        # v-direction implicit sweep: (I - theta*dt*A2) Y2 = Y1 - theta*dt*A2 U
        rhs_v = y1 - theta_adi * dt * a2_u
        y2 = np.empty_like(y0)
        for i in range(m_s):
            row_rhs = rhs_v[i, :].copy()
            row_rhs[0] += theta_adi * dt * sub_v[0] * u[i + 1, 0]
            y2[i, :] = solve_banded((1, 1), ab_v, row_rhs)

        u[1:-1, 1:-1] = y2
        apply_bc(u, tau_next)
        tau = tau_next

    # Bilinear interpolation at (s0, v0)
    i_s = int(np.searchsorted(s, s0)) - 1
    i_v = int(np.searchsorted(v, p.v0)) - 1
    i_s = int(np.clip(i_s, 0, n_s - 1))
    i_v = int(np.clip(i_v, 0, n_v - 1))
    ws = (s0 - s[i_s]) / ds
    wv = (p.v0 - v[i_v]) / dv
    price = float(
        (1.0 - ws) * (1.0 - wv) * u[i_s, i_v]
        + ws * (1.0 - wv) * u[i_s + 1, i_v]
        + (1.0 - ws) * wv * u[i_s, i_v + 1]
        + ws * wv * u[i_s + 1, i_v + 1]
    )
    ref = heston_cf_call(s0, k, t_mat, r, p)
    return HestonADIResult(
        s_grid=s,
        v_grid=v,
        surface=u,
        price_s0_v0=price,
        cf_reference=ref,
        abs_error=abs(price - ref),
    )
