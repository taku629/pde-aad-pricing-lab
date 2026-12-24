"""Scratch Tape-Based Reverse-Mode Adjoint Algorithmic Differentiation (AAD) Engine."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


class Tape:
    """Linear Wengert tape recording elementary operations for O(1) reverse-mode adjoints."""

    __slots__ = ("parents", "weights", "size")

    def __init__(self) -> None:
        self.parents: list[tuple[int, ...]] = []
        self.weights: list[tuple[float, ...]] = []
        self.size: int = 0

    def push(self, parents: tuple[int, ...], weights: tuple[float, ...]) -> int:
        idx = self.size
        self.parents.append(parents)
        self.weights.append(weights)
        self.size += 1
        return idx

    def var(self, value: float) -> Var:
        idx = self.push((), ())
        return Var(float(value), idx, self)

    def backward(self, output: Var) -> list[float]:
        adjoints = [0.0] * self.size
        adjoints[output.idx] = 1.0
        parents = self.parents
        weights = self.weights
        for i in range(output.idx, -1, -1):
            adj = adjoints[i]
            if adj == 0.0:
                continue
            ps = parents[i]
            ws = weights[i]
            if len(ps) == 1:
                adjoints[ps[0]] += adj * ws[0]
            elif len(ps) == 2:
                adjoints[ps[0]] += adj * ws[0]
                adjoints[ps[1]] += adj * ws[1]
        return adjoints


class Var:
    """Scalar active variable on a reverse-mode AAD tape."""

    __slots__ = ("val", "idx", "tape")

    def __init__(self, val: float, idx: int, tape: Tape) -> None:
        self.val = val
        self.idx = idx
        self.tape = tape

    def __add__(self, other: Var | float) -> Var:
        if isinstance(other, Var):
            idx = self.tape.push((self.idx, other.idx), (1.0, 1.0))
            return Var(self.val + other.val, idx, self.tape)
        idx = self.tape.push((self.idx,), (1.0,))
        return Var(self.val + float(other), idx, self.tape)

    def __radd__(self, other: float) -> Var:
        return self.__add__(other)

    def __sub__(self, other: Var | float) -> Var:
        if isinstance(other, Var):
            idx = self.tape.push((self.idx, other.idx), (1.0, -1.0))
            return Var(self.val - other.val, idx, self.tape)
        idx = self.tape.push((self.idx,), (1.0,))
        return Var(self.val - float(other), idx, self.tape)

    def __rsub__(self, other: float) -> Var:
        idx = self.tape.push((self.idx,), (-1.0,))
        return Var(float(other) - self.val, idx, self.tape)

    def __neg__(self) -> Var:
        idx = self.tape.push((self.idx,), (-1.0,))
        return Var(-self.val, idx, self.tape)

    def __mul__(self, other: Var | float) -> Var:
        if isinstance(other, Var):
            idx = self.tape.push((self.idx, other.idx), (other.val, self.val))
            return Var(self.val * other.val, idx, self.tape)
        c = float(other)
        idx = self.tape.push((self.idx,), (c,))
        return Var(self.val * c, idx, self.tape)

    def __rmul__(self, other: float) -> Var:
        return self.__mul__(other)

    def __truediv__(self, other: Var | float) -> Var:
        if isinstance(other, Var):
            inv = 1.0 / other.val
            idx = self.tape.push((self.idx, other.idx), (inv, -self.val * inv * inv))
            return Var(self.val * inv, idx, self.tape)
        inv = 1.0 / float(other)
        idx = self.tape.push((self.idx,), (inv,))
        return Var(self.val * inv, idx, self.tape)


def aad_exp(x: Var) -> Var:
    e = math.exp(x.val)
    idx = x.tape.push((x.idx,), (e,))
    return Var(e, idx, x.tape)


def aad_log(x: Var) -> Var:
    idx = x.tape.push((x.idx,), (1.0 / x.val,))
    return Var(math.log(x.val), idx, x.tape)


def aad_sqrt(x: Var) -> Var:
    s = math.sqrt(x.val)
    idx = x.tape.push((x.idx,), (0.5 / s,))
    return Var(s, idx, x.tape)


def aad_norm_cdf(x: Var) -> Var:
    val = 0.5 * (1.0 + math.erf(x.val / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * x.val * x.val) / math.sqrt(2.0 * math.pi)
    idx = x.tape.push((x.idx,), (pdf,))
    return Var(val, idx, x.tape)


def aad_bs_call(s: Var, k: float, t: float, r: float, sigma: Var) -> Var:
    sqrt_t = math.sqrt(t)
    vol_t = sigma * sqrt_t
    d1 = (aad_log(s / k) + (r + 0.5 * sigma * sigma) * t) / vol_t
    d2 = d1 - vol_t
    disc = math.exp(-r * t)
    return s * aad_norm_cdf(d1) - k * disc * aad_norm_cdf(d2)


def _scalar_bs_call(s: float, k: float, t: float, r: float, sigma: float) -> float:
    sqrt_t = math.sqrt(t)
    vol_t = sigma * sqrt_t
    d1 = (math.log(s / k) + (r + 0.5 * sigma * sigma) * t) / vol_t
    d2 = d1 - vol_t
    n1 = 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
    n2 = 0.5 * (1.0 + math.erf(d2 / math.sqrt(2.0)))
    return s * n1 - k * math.exp(-r * t) * n2


@dataclass(frozen=True)
class AADBenchmarkRow:
    n_params: int
    aad_ms: float
    bump_ms: float
    speedup: float
    max_abs_error: float


def _eval_aad_book(
    spots: np.ndarray,
    strikes: np.ndarray,
    vols: np.ndarray,
    mats: np.ndarray,
    weights: np.ndarray,
    r: float,
) -> np.ndarray:
    n_assets = len(spots)
    tape = Tape()
    s_vars = [tape.var(float(s)) for s in spots]
    v_vars = [tape.var(float(v)) for v in vols]
    total = aad_bs_call(s_vars[0], float(strikes[0]), float(mats[0]), r, v_vars[0]) * float(weights[0])
    for i in range(1, n_assets):
        total = total + aad_bs_call(s_vars[i], float(strikes[i]), float(mats[i]), r, v_vars[i]) * float(weights[i])
    adj = tape.backward(total)
    return np.array([adj[sv.idx] for sv in s_vars] + [adj[vv.idx] for vv in v_vars], dtype=float)


def _eval_scalar_book(
    spots: np.ndarray,
    strikes: np.ndarray,
    vols: np.ndarray,
    mats: np.ndarray,
    weights: np.ndarray,
    r: float,
) -> float:
    acc = 0.0
    for i in range(len(spots)):
        acc += float(weights[i]) * _scalar_bs_call(
            float(spots[i]), float(strikes[i]), float(mats[i]), r, float(vols[i])
        )
    return acc


def _eval_bump_book(
    spots: np.ndarray,
    strikes: np.ndarray,
    vols: np.ndarray,
    mats: np.ndarray,
    weights: np.ndarray,
    r: float,
) -> np.ndarray:
    n_assets = len(spots)
    grads = np.zeros(2 * n_assets, dtype=float)
    eps_s = 1e-4
    eps_v = 1e-5
    sp = spots.copy()
    vl = vols.copy()
    for i in range(n_assets):
        sp[i] = spots[i] + eps_s
        up = _eval_scalar_book(sp, strikes, vl, mats, weights, r)
        sp[i] = spots[i] - eps_s
        dn = _eval_scalar_book(sp, strikes, vl, mats, weights, r)
        sp[i] = spots[i]
        grads[i] = (up - dn) / (2.0 * eps_s)
    for i in range(n_assets):
        vl[i] = vols[i] + eps_v
        up = _eval_scalar_book(sp, strikes, vl, mats, weights, r)
        vl[i] = vols[i] - eps_v
        dn = _eval_scalar_book(sp, strikes, vl, mats, weights, r)
        vl[i] = vols[i]
        grads[n_assets + i] = (up - dn) / (2.0 * eps_v)
    return grads


def benchmark_aad_vs_bump(
    dims: tuple[int, ...] = (10, 25, 50, 100),
    n_repeats: int = 8,
    seed: int = 42,
) -> list[AADBenchmarkRow]:
    """Compare Reverse-Mode AAD vs Central Finite-Difference Bumping on an N-asset option book.

    Each asset contributes 2 Greeks (Delta + Vega), so total sensitivities = 2 * n_assets = n_params.
    """
    rng = np.random.default_rng(seed)
    rows: list[AADBenchmarkRow] = []

    for n_params in dims:
        n_assets = n_params // 2
        spots = rng.uniform(80.0, 120.0, size=n_assets)
        strikes = rng.uniform(85.0, 115.0, size=n_assets)
        vols = rng.uniform(0.15, 0.35, size=n_assets)
        mats = rng.uniform(0.25, 2.0, size=n_assets)
        weights = rng.uniform(0.5, 2.0, size=n_assets)
        r = 0.04

        g_aad = _eval_aad_book(spots, strikes, vols, mats, weights, r)
        g_bump = _eval_bump_book(spots, strikes, vols, mats, weights, r)
        max_err = float(np.max(np.abs(g_aad - g_bump)))

        t0 = time.perf_counter()
        for _ in range(n_repeats):
            _eval_aad_book(spots, strikes, vols, mats, weights, r)
        aad_ms = (time.perf_counter() - t0) * 1000.0 / n_repeats

        t1 = time.perf_counter()
        for _ in range(n_repeats):
            _eval_bump_book(spots, strikes, vols, mats, weights, r)
        bump_ms = (time.perf_counter() - t1) * 1000.0 / n_repeats

        rows.append(
            AADBenchmarkRow(
                n_params=n_params,
                aad_ms=aad_ms,
                bump_ms=bump_ms,
                speedup=bump_ms / max(aad_ms, 1e-9),
                max_abs_error=max_err,
            )
        )
    return rows
