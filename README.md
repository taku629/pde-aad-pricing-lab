# pde-aad-pricing-lab

**Numerical PDE & Reverse-Mode Adjoint Algorithmic Differentiation (AAD) derivatives pricing engine: 1D Crank-Nicolson with Rannacher smoothing, American Put PSOR free-boundary solver, 2D Heston ADI PDE (Douglas-Rachford), and scratch tape-based Reverse-Mode AAD achieving `14.4x` speedup for 100-dimensional portfolio Greeks.**

## Modules

| Module | What it implements |
|---|---|
| `pdeaad.pde1d` | **1D Black-Scholes Crank-Nicolson PDE** (Rannacher 4-half-step startup smoothing, banded tridiagonal solver, spot-ladder Delta/Gamma) and **American Put PSOR** Linear Complementarity Problem solver extracting the early-exercise free boundary $S^*(\tau)$. |
| `pdeaad.heston_adi` | **2D Heston Stochastic Volatility PDE** solved via **Douglas-Rachford Alternating Direction Implicit (ADI)** splitting ($A_0$ mixed cross-derivative + implicit $S$-sweep + implicit $v$-sweep), benchmarked against exact **Fourier Characteristic Function** pricing. |
| `pdeaad.aad` | From-scratch Wengert-tape **Reverse-Mode AAD** engine (`Tape` + `Var`) computing all $N$ portfolio sensitivities (Delta + Vega) in a single $O(1)$ backward pass vs $O(N)$ central finite-difference bumping. |

## Verified Results

Reproduce all numerical benchmarks and SVG figures:

```bash
pdeaad run --figures-dir docs/figures --out results
```

### 1. 1D Crank-Nicolson & American Put PSOR Free Boundary ($S_0=K=100, T=1\text{Y}, r=5\%, \sigma=20\%$)

- **European Call (Crank-Nicolson + Rannacher)**: PDE `10.44809` vs Exact Black-Scholes `10.45058` (`abs err = 2.49e-03`, $\Delta = 0.6368$, $\Gamma = 0.01876$).
- **American Put (PSOR LCP)**: American `6.0874` vs European `5.5735` (**Early-Exercise Premium `+0.5139`**, Free Boundary $S^*(1\text{Y}) = 81.00$).

![American Put PSOR Free Boundary](docs/figures/american_psor_boundary.svg)

### 2. 2D Heston ADI PDE vs Exact Fourier Characteristic Function

- Parameters: $v_0=\theta=0.04, \kappa=2.0, \xi=0.35, \rho=-0.65, r=3\%, T=1\text{Y}$.
- **Douglas-Rachford ADI**: `9.1666` vs **Fourier CF Reference**: `9.1773` (**`abs err = 0.0107`**).

![2D Heston ADI Surface](docs/figures/heston_adi_surface.svg)

### 3. Reverse-Mode AAD vs Finite-Difference Bumping (Multi-Asset Option Book)

| Portfolio Greeks ($N = \Delta + \mathcal{V}$) | Reverse-Mode AAD (ms) | Central Bump-and-Reval (ms) | Speedup | Max Abs Error |
|---:|---:|---:|---:|---:|
| 10 | 0.098 | 0.139 | 1.4x | `1.48e-08` |
| 26 | 0.227 | 0.850 | 3.7x | `2.17e-08` |
| 50 | 0.426 | 3.012 | 7.1x | `4.61e-08` |
| **100** | **0.810** | **11.624** | **14.4x** | **`4.43e-08`** |

![AAD Speedup Benchmark](docs/figures/aad_speedup_benchmark.svg)

## Quick Start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests && pytest -v
pdeaad run --figures-dir docs/figures --out results
```
