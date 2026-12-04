"""Rough Bergomi engines with eta as a free parameter (lead study ER2).

v_t = xi0 exp(eta Y_t - eta^2 t^(2H) / 2), Y_t = int_0^t sqrt(2H)(t-s)^(H-1/2) dW_s, flat forward variance xi0.
Brownian scaling: on [0, T] the law equals the unit-maturity model with eta' = eta T^H, and I_T, J_T scale with
xi0 T and sqrt(xi0 T). Each bank stores the eta-independent Gaussian path quantities once; every eta is then a
closed-form evaluation. Formulas follow src.bridge_rqmc.evaluate_{leftpoint,ce_i_only,ce_adapted}_paths and
src.competitors.price_mp2018_hybrid term by term (checked in verify_rb.py).

Banks return (I, A, J, B) per path at xi0 = 1 on the unit interval, priced by
log F = rho s J - (rho s)^2 A / 2, Black variance s^2 (I - rho^2 B), s = sqrt(xi0 T), with the fixed bounded delta
control 0.5 * mean(F - 1) used for every engine (E F = 1 exactly for all four estimators).
"""
import math
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky
from scipy.special import ndtr

from src import bridge_rqmc as engine
from src.competitors import _blp_near_cov_matrix

H_RB = 0.10
METHODS = ("leftpoint", "ce_i_only", "ce_adapted", "hybrid")


@lru_cache(maxsize=8)
def grid_cache(n, H=H_RB, T=1.0):
    return engine.build_volterra_grid_cache(H, T, n)


def exact_grid_bank(n, seed, half, need_causal=True, H=H_RB, dtype=np.float64, T=1.0):
    """Gaussian quantities on the exact (dW, Y) grid for left-point, RoughCert-CE and Jensen-J.
    T differs from 1 only for verification against calibration/core.py."""
    c = grid_cache(n, H, T)
    dW, Y = engine.generate_exact_paths(c, engine.sample_rqmc_normals(2 * n, half, seed))
    P = len(dW)
    y_left = np.zeros((P, n))
    y_left[:, 1:] = Y[:, :-1]
    yhat = np.hstack([dW, Y]) @ c.A_ce_full.T
    bank = dict(kind="grid", n=n, H=H, dt=c.dt, P=P,
                dW=dW.astype(dtype), y_left=y_left.astype(dtype), yhat=yhat.astype(dtype),
                t2h_left=np.linspace(0.0, T - c.dt, n) ** (2 * H), var_full=c.var_ce_full.copy(),
                w_quad=c.w_quad.copy(), s2h=c.s_quad ** (2 * H), var_causal=c.var_ce_causal.copy())
    if need_causal:
        yc = np.zeros((P, 2 * n))
        for i in range(1, n):
            yc[:, 2 * i:2 * i + 2] = dW[:, :i] @ c.causal_weights_dw[i].T + Y[:, :i] @ c.causal_weights_y[i].T
        bank["yc"] = yc.astype(dtype)
    return bank


@lru_cache(maxsize=8)
def hybrid_setup(n, kappa=2, H=H_RB):
    dt = 1.0 / n
    p = H + 0.5
    cov = _blp_near_cov_matrix(H, dt, kappa)
    L = cholesky(cov + 1e-15 * np.eye(kappa + 1), lower=True)
    c_far = np.zeros(n)
    if n > kappa:
        ks = np.arange(kappa + 1, n + 1, dtype=float)
        c_far[kappa:] = (math.sqrt(2 * H) / p) * dt ** (H - 0.5) * (ks ** p - (ks - 1.0) ** p)
    var_hyb = np.zeros(n)
    for j in range(1, n):
        v_near = sum(cov[k, k] for k in range(1, min(j, kappa) + 1))
        v_far = dt * float(np.sum(c_far[kappa:j] ** 2)) if j > kappa else 0.0
        var_hyb[j] = v_near + v_far
    n_fft = 1 << int(math.ceil(math.log2(2 * n)))
    return L, c_far, var_hyb, n_fft, np.fft.rfft(c_far, n=n_fft)


def hybrid_bank(n, seed, half, kappa=2, H=H_RB):
    """McCrickerd-Pakkanen / BLP hybrid paths (exact near field for kappa lags, L2-optimal far field), RQMC."""
    L, c_far, var_hyb, n_fft, fft_c = hybrid_setup(n, kappa, H)
    Z = engine.sample_rqmc_normals(n * (kappa + 1), half, seed).reshape(2 * half, n, kappa + 1)
    W = Z @ L.T
    dW = W[:, :, 0]
    y_left = np.zeros_like(dW)
    for k in range(1, min(kappa + 1, n)):
        y_left[:, k:] += W[:, : n - k, k]
    if n > kappa:
        conv = np.fft.irfft(np.fft.rfft(dW, n=n_fft, axis=1) * fft_c[None, :], n=n_fft, axis=1)[:, : n - 1]
        y_left[:, 1:] += conv
    return dict(kind="hybrid", n=n, H=H, dt=1.0 / n, P=len(dW), dW=dW, y_left=y_left, var_hyb=var_hyb)


def pool(banks):
    out = dict(banks[0])
    for key in ("dW", "y_left", "yhat", "yc"):
        if key in out:
            out[key] = np.concatenate([b[key] for b in banks])
    out["P"] = sum(b["P"] for b in banks)
    return out


def _chunks(P, size=4096):
    for a in range(0, P, size):
        yield slice(a, min(P, a + size))


def bank_at(b, method, eta):
    """(I, A, J, B) per path at xi0 = 1 on the unit interval for unit-maturity vol-of-vol eta."""
    e2 = eta * eta
    I = np.empty(b["P"]); A = np.empty(b["P"]); J = np.empty(b["P"]); B = np.empty(b["P"])
    for s in _chunks(b["P"]):
        dW = b["dW"][s].astype(np.float64)
        if b["kind"] == "hybrid" or method in ("leftpoint", "ce_i_only"):
            shift = b["var_hyb"] if b["kind"] == "hybrid" else b["t2h_left"]
            v = np.exp(eta * b["y_left"][s].astype(np.float64) - 0.5 * e2 * shift[None, :])
            i_left = b["dt"] * v.sum(axis=1)
            j_left = (np.sqrt(v) * dW).sum(axis=1)
        if b["kind"] == "hybrid" or method == "leftpoint":
            I[s], A[s], J[s], B[s] = i_left, i_left, j_left, i_left
            continue
        i_ce = np.exp(eta * b["yhat"][s].astype(np.float64) - 0.5 * e2 * b["var_full"][None, :]) @ b["w_quad"]
        if method == "ce_i_only":
            I[s], A[s], J[s], B[s] = i_ce, i_left, j_left, i_ce
            continue
        n = b["n"]
        shift = -0.125 * e2 * (b["s2h"] + b["var_causal"].reshape(-1))
        sig_q = np.exp(0.5 * eta * b["yc"][s].astype(np.float64) + shift[None, :])
        sig = 0.5 * (sig_q[:, 0::2] + sig_q[:, 1::2])
        i_ad = b["dt"] * (sig * sig).sum(axis=1)
        I[s], A[s], J[s], B[s] = i_ce, i_ad, (sig * dW).sum(axis=1), np.minimum(i_ce, i_ad)
    return I, A, J, B


def price(bk, rho, K, scale, control=True):
    """Arithmetic of calibration/core.py::price with vol scale s = sqrt(xi0 T)."""
    i, a, j, b = bk
    z = rho * scale
    log_f = z * j - 0.5 * z * z * a
    f = np.exp(log_f)
    vol = scale * np.sqrt(np.maximum(i - rho * rho * b, 1e-30))
    d1 = (log_f[:, None] - np.log(K)[None, :]) / vol[:, None] + 0.5 * vol[:, None]
    call = (f[:, None] * ndtr(d1) - K * ndtr(d1 - vol[:, None])).mean(axis=0)
    if control:
        call -= 0.5 * np.expm1(log_f).mean()
    return call


class Pricer:
    """Calls at maturity T for theta = (xi0, eta, rho); caches the per-path bank for the last eta used."""

    def __init__(self, bank, method, T, H=H_RB):
        self.b, self.m, self.T, self.H = bank, method, T, H
        self._eta, self._bk = None, None

    def __call__(self, theta, K):
        xi0, eta, rho = theta
        eta_u = eta * self.T ** self.H
        if self._eta != eta_u:
            self._bk, self._eta = bank_at(self.b, self.m, eta_u), eta_u
        return price(self._bk, rho, np.atleast_1d(np.asarray(K, float)), math.sqrt(xi0 * self.T))
