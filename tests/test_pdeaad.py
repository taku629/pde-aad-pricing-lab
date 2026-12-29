"""Unit tests for pde-aad-pricing-lab (Crank-Nicolson, PSOR, 2D Heston ADI, Reverse-Mode AAD)."""

from __future__ import annotations

from pdeaad.aad import benchmark_aad_vs_bump
from pdeaad.heston_adi import HestonParams, heston_adi_call
from pdeaad.pde1d import (
    bs_price,
    crank_nicolson_european,
    psor_american_put,
    verify_cn_convergence_order,
)


def test_crank_nicolson_and_american_psor() -> None:
    cn = crank_nicolson_european(100.0, 100.0, 1.0, 0.05, 0.20, is_call=True)
    exact = bs_price(100.0, 100.0, 1.0, 0.05, 0.20, is_call=True)
    assert abs(cn.price_s0 - exact) < 5e-3
    assert 0.60 < cn.delta_s0 < 0.66
    assert cn.gamma_s0 > 0.01

    am = psor_american_put(100.0, 100.0, 1.0, 0.05, 0.20)
    # Standard benchmark value for 1Y ATM American put (r=5%, sigma=20%) is ~6.09
    assert 6.00 < am.price_s0 < 6.18
    assert am.early_exercise_premium > 0.45
    assert 70.0 < am.free_boundary[-1] < 92.0


def test_heston_2d_adi_matches_fourier_cf() -> None:
    hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.65)
    adi = heston_adi_call(100.0, 100.0, 1.0, 0.03, hp, n_s=70, n_v=35, n_t=60)
    assert adi.abs_error < 0.15


def test_reverse_mode_aad_exactness_and_speedup() -> None:
    rows = benchmark_aad_vs_bump(dims=(10, 100), n_repeats=5)
    for row in rows:
        assert row.max_abs_error < 1e-6
    # At N=100 Greeks, O(1) Reverse-Mode AAD must be dramatically faster than O(N) bumping
    assert rows[-1].speedup > 5.0


def test_crank_nicolson_second_order_convergence_and_put_call_parity() -> None:
    import math

    errors, order = verify_cn_convergence_order()
    # Monotonic error reduction and empirical 2nd-order convergence O(h^2)
    assert errors[0] > errors[1] > errors[2]
    assert 1.85 < order < 2.25

    c = crank_nicolson_european(100.0, 100.0, 1.0, 0.05, 0.20, is_call=True).price_s0
    p = crank_nicolson_european(100.0, 100.0, 1.0, 0.05, 0.20, is_call=False).price_s0
    parity_rhs = 100.0 - 100.0 * math.exp(-0.05 * 1.0)
    assert abs((c - p) - parity_rhs) < 1e-3
