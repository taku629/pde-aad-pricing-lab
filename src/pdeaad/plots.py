"""Publication-quality SVG figures for pde-aad-pricing-lab."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pdeaad.aad import AADBenchmarkRow
from pdeaad.heston_adi import HestonADIResult
from pdeaad.pde1d import AmericanPSORResult


def plot_american_free_boundary(res: AmericanPSORResult, k: float, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    mask = (res.s_grid >= 50.0) & (res.s_grid <= 150.0)
    ax1.plot(res.s_grid[mask], np.maximum(k - res.s_grid[mask], 0.0), "k--", lw=1.2, label="Intrinsic Payoff (K-S)+")
    ax1.plot(res.s_grid[mask], res.values[mask], color="#1f77b4", lw=2.0, label=f"American Put PSOR (V={res.price_s0:.3f})")
    ax1.set_title("American Put Value via Crank-Nicolson + PSOR")
    ax1.set_xlabel("Spot Price S")
    ax1.set_ylabel("Option Value")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.plot(res.tau_grid, res.free_boundary, color="#d62728", lw=2.0, label="Early-Exercise Boundary S*(tau)")
    ax2.axhline(k, color="#333333", ls=":", lw=1.1, label=f"Strike K = {k:.0f}")
    ax2.fill_between(res.tau_grid, 0.0, res.free_boundary, color="#d62728", alpha=0.12, label="Exercise Region")
    ax2.set_title(f"American Put Free Boundary (Early-Ex Premium = +{res.early_exercise_premium:.3f})")
    ax2.set_xlabel("Time to Maturity tau (Years)")
    ax2.set_ylabel("Critical Spot S*(tau)")
    ax2.set_ylim(min(res.free_boundary) * 0.92, k * 1.04)
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def plot_heston_adi_surface(res: HestonADIResult, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    s_mask = (res.s_grid >= 50.0) & (res.s_grid <= 160.0)
    v_mask = res.v_grid <= 0.30
    sub = res.surface[np.ix_(s_mask, v_mask)].T
    cs = ax.contourf(res.s_grid[s_mask], res.v_grid[v_mask], sub, levels=20, cmap="viridis")
    fig.colorbar(cs, ax=ax, label="Heston Call Price V(S, v)")
    ax.set_title(
        f"2D Heston ADI PDE Surface (ADI={res.price_s0_v0:.4f} vs Fourier CF={res.cf_reference:.4f}, err={res.abs_error:.4f})"
    )
    ax.set_xlabel("Spot Price S")
    ax.set_ylabel("Instantaneous Variance v")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)


def plot_aad_speedup(rows: list[AADBenchmarkRow], out_path: Path) -> None:
    dims = [r.n_params for r in rows]
    aad_ms = [r.aad_ms for r in rows]
    bump_ms = [r.bump_ms for r in rows]
    speedups = [r.speedup for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    ax1.plot(dims, bump_ms, "o-", color="#d62728", lw=2.0, label="Central Finite Diff O(N)")
    ax1.plot(dims, aad_ms, "s-", color="#1f77b4", lw=2.0, label="Reverse-Mode AAD O(1)")
    ax1.set_title("Compute Time for Full Portfolio Greeks Vector")
    ax1.set_xlabel("Number of Greeks (Delta + Vega Parameters N)")
    ax1.set_ylabel("Wall-Clock Time (ms)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)

    bars = ax2.bar([str(d) for d in dims], speedups, color="#2ca02c", width=0.52)
    for b, sp in zip(bars, speedups, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, sp + 0.4, f"{sp:.1f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_title("Reverse-Mode AAD Speedup vs Finite-Difference Bumping")
    ax2.set_xlabel("Number of Greeks N")
    ax2.set_ylabel("Speedup Factor (x)")
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="svg")
    plt.close(fig)
