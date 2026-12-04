"""Rough Stein-Stein simulation engines as per-path sufficient statistics.

All three engines use the repository's exact joint (dW, Y) grid generator and scrambled Sobol normals
(src.bridge_rqmc). Every integral they need is a quadratic form in (sigma0, nu) of a few path statistics, so a
statistics bank built once per (grid, seed) prices any (sigma0, nu, rho). The bank formulas reproduce
calibration/core.py::states('rss', ...) exactly (that function hard-codes sigma0 = 0.2, nu = 0.25).

Engines (Romano-Touzi conditional Black prices, fixed bounded delta control with known mean):
  leftpoint   I = A = B = left-point integrated variance, J = left-point Ito sum
  ce_i_only   I = B = exact conditional expectation of integrated variance given the grid (RoughCert-CE),
              A = left-point variance, J = left-point Ito sum (energy-conserving leverage channel)
  ce_adapted  I as ce_i_only; J uses the adapted conditional mean of sigma over each cell (Jensen-J ablation),
              A = its compensator, B = min(I, A)
"""
from functools import lru_cache

import numpy as np
from scipy.special import ndtr

from src import bridge_rqmc as engine

METHODS = ("leftpoint", "ce_i_only", "ce_adapted")


@lru_cache(maxsize=8)
def grid_cache(H, T, n):
    return engine.build_volterra_grid_cache(H, T, n)


def path_stats(n, seed, half, H=0.10, T=1.0):
    cache = grid_cache(H, T, n)
    dw, y = engine.generate_exact_paths(cache, engine.sample_rqmc_normals(2 * n, half, seed))
    dt = cache.dt
    left_y = np.column_stack([np.zeros(len(y)), y[:, :-1]])
    yf = np.hstack([dw, y]) @ cache.A_ce_full.T
    cond_var = np.maximum(cache.s_quad ** (2 * H) - cache.var_ce_full, 0.0)
    ybar = np.zeros_like(dw)
    for i in range(1, n):
        yc = dw[:, :i] @ cache.causal_weights_dw[i].T + y[:, :i] @ cache.causal_weights_y[i].T
        ybar[:, i] = yc.mean(axis=1)
    return dict(
        T=T, n=n, seed=seed, paths=len(dw),
        WT=dw.sum(axis=1),
        a1=dt * left_y.sum(axis=1), a2=dt * (left_y ** 2).sum(axis=1), j1=(dw * left_y).sum(axis=1),
        s1=yf @ cache.w_quad, s2=(yf ** 2) @ cache.w_quad, c2=float(cond_var @ cache.w_quad),
        b1=dt * ybar.sum(axis=1), b2=dt * (ybar ** 2).sum(axis=1), k1=(dw * ybar).sum(axis=1),
    )


def pool(stats_list):
    out = dict(stats_list[0])
    for key in ("WT", "a1", "a2", "j1", "s1", "s2", "b1", "b2", "k1"):
        out[key] = np.concatenate([s[key] for s in stats_list])
    out["paths"] = sum(s["paths"] for s in stats_list)
    out["seed"] = tuple(s["seed"] for s in stats_list)
    return out


def bank(st, method, s0, nu):
    """(I, A, J, B) for parameters on the statistics' own maturity st['T']."""
    T = st["T"]
    sq = s0 * s0 * T
    left_i = sq + 2 * s0 * nu * st["a1"] + nu * nu * st["a2"]
    left_j = s0 * st["WT"] + nu * st["j1"]
    if method == "leftpoint":
        return left_i, left_i, left_j, left_i
    smooth_i = sq + 2 * s0 * nu * st["s1"] + nu * nu * (st["s2"] + st["c2"])
    if method == "ce_i_only":
        return smooth_i, left_i, left_j, smooth_i
    ad_i = sq + 2 * s0 * nu * st["b1"] + nu * nu * st["b2"]
    ad_j = s0 * st["WT"] + nu * st["k1"]
    return smooth_i, ad_i, ad_j, np.minimum(smooth_i, ad_i)


def price_bank(bk, rho, K, control=True):
    """Identical arithmetic to calibration/core.py::price with scale = 1."""
    i, a, j, b = bk
    log_f = rho * j - 0.5 * rho * rho * a
    f = np.exp(log_f)
    vol = np.sqrt(np.maximum(i - rho * rho * b, 1e-30))
    d1 = (log_f[:, None] - np.log(K)[None, :]) / vol[:, None] + 0.5 * vol[:, None]
    call = (f[:, None] * ndtr(d1) - K * ndtr(d1 - vol[:, None])).mean(axis=0)
    if control:
        call -= 0.5 * np.expm1(log_f).mean()
    return call


def calls(st, method, K, T, s0, nu, rho, H=0.10):
    """Forward-normalised calls at maturity T from unit-maturity statistics (exact Brownian scaling)."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    if st["T"] == 1.0:
        s0p, nup = s0 * np.sqrt(T), nu * T ** (H + 0.5)
    else:
        if abs(st["T"] - T) > 1e-14:
            raise ValueError("statistics maturity differs from requested maturity")
        s0p, nup = s0, nu
    return price_bank(bank(st, method, s0p, nup), rho, K)
