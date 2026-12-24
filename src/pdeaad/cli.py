"""CLI entrypoint for pde-aad-pricing-lab."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pdeaad.aad import benchmark_aad_vs_bump
from pdeaad.heston_adi import HestonParams, heston_adi_call
from pdeaad.pde1d import bs_price, crank_nicolson_european, psor_american_put
from pdeaad.plots import plot_aad_speedup, plot_american_free_boundary, plot_heston_adi_surface


def run_all(figures_dir: Path, out_dir: Path) -> None:
    # 1. 1D Crank-Nicolson European Call vs exact Black-Scholes
    cn = crank_nicolson_european(s0=100.0, k=100.0, t_mat=1.0, r=0.05, sigma=0.20, is_call=True)
    bs_ref = bs_price(100.0, 100.0, 1.0, 0.05, 0.20, is_call=True)

    # 2. 1D American Put PSOR Free-Boundary Solver
    am = psor_american_put(s0=100.0, k=100.0, t_mat=1.0, r=0.05, sigma=0.20)

    # 3. 2D Heston ADI PDE vs Exact Semi-Analytical Characteristic Function
    hp = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.35, rho=-0.65)
    adi = heston_adi_call(s0=100.0, k=100.0, t_mat=1.0, r=0.03, p=hp)

    # 4. Scratch Reverse-Mode AAD vs Finite-Difference Bumping Benchmark
    aad_rows = benchmark_aad_vs_bump(dims=(10, 26, 50, 100), n_repeats=10)

    plot_american_free_boundary(am, k=100.0, out_path=figures_dir / "american_psor_boundary.svg")
    plot_heston_adi_surface(adi, out_path=figures_dir / "heston_adi_surface.svg")
    plot_aad_speedup(aad_rows, out_path=figures_dir / "aad_speedup_benchmark.svg")

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "cn_european_call": {
            "pde_price": cn.price_s0,
            "bs_exact": bs_ref,
            "abs_error": abs(cn.price_s0 - bs_ref),
            "delta": cn.delta_s0,
            "gamma": cn.gamma_s0,
        },
        "american_put_psor": {
            "american_price": am.price_s0,
            "european_price": am.european_s0,
            "early_exercise_premium": am.early_exercise_premium,
            "boundary_t1": float(am.free_boundary[-1]),
        },
        "heston_2d_adi": {
            "adi_price": adi.price_s0_v0,
            "cf_reference": adi.cf_reference,
            "abs_error": adi.abs_error,
        },
        "aad_benchmark": [
            {
                "n_params": r.n_params,
                "aad_ms": r.aad_ms,
                "bump_ms": r.bump_ms,
                "speedup": r.speedup,
                "max_abs_error": r.max_abs_error,
            }
            for r in aad_rows
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== pde-aad-pricing-lab Summary ===")
    print(
        f"1D Crank-Nicolson Call : PDE={cn.price_s0:.5f} vs BS={bs_ref:.5f} "
        f"(err={abs(cn.price_s0 - bs_ref):.2e}, Delta={cn.delta_s0:.4f}, Gamma={cn.gamma_s0:.5f})"
    )
    print(
        f"1D American Put (PSOR) : Am={am.price_s0:.4f} vs Eu={am.european_s0:.4f} "
        f"(EarlyEx Prem=+{am.early_exercise_premium:.4f}, S*(1Y)={am.free_boundary[-1]:.2f})"
    )
    print(
        f"2D Heston ADI PDE      : ADI={adi.price_s0_v0:.4f} vs Fourier CF={adi.cf_reference:.4f} "
        f"(abs err={adi.abs_error:.4f})"
    )
    print("Reverse-Mode AAD vs Central Finite-Difference Bumping:")
    for r in aad_rows:
        print(
            f"  - N={r.n_params:3d} Greeks : AAD={r.aad_ms:6.3f}ms | Bump={r.bump_ms:6.3f}ms | "
            f"Speedup={r.speedup:5.1f}x | MaxErr={r.max_abs_error:.2e}"
        )
    print(f"Saved 3 SVG figures to {figures_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="pdeaad")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Run 1D/2D PDE & Reverse-Mode AAD pricing suite")
    p_run.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    p_run.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.cmd == "run":
        run_all(args.figures_dir, args.out)


if __name__ == "__main__":
    main()
