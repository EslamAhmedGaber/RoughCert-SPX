"""Exact rough Stein-Stein call prices for the lead study (vectorised Fourier-Galerkin evaluator).

Model: sigma_t = sigma0 + nu * int_0^t sqrt(2H) (t-s)^(H-1/2) dW_s, d log S = sigma dB - sigma^2/2 dt,
d<B,W> = rho dt, no mean reversion. The law of log(S_T/S_0) depends on (sigma0*sqrt(T), nu*T^(H+1/2), rho),
so one unit-maturity Legendre-Galerkin operator serves every maturity.

The characteristic function follows src.exact_laws.rough_stein_stein_cf term by term (Carleman-Fredholm det_2
with the exact Hilbert-Schmidt trace correction); this file evaluates all Fourier nodes in one batched LAPACK
call. The Galerkin error decays like M^-(1-2H); prices are Richardson-extrapolated in the operator order with
that rate. Calls are Lewis (2001) inversions on the line Im z = -1/2, in units of one forward.
"""
import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

from src.exact_laws import build_volterra_legendre_operator

H_DEFAULT = 0.10
EDGES = (0.0, 1.0, 4.0, 12.0, 35.0, 85.0, 200.0)
ORDER = 10                      # 60 nodes; 4e-11 from the 96-node rule at market parameters
RICHARDSON = (64, 128)          # operator orders combined with rate p = 1 - 2H


@lru_cache(maxsize=16)
def unit_operator(H: float, M: int):
    K_mat, e_const = build_volterra_legendre_operator(H, 1.0, M)
    S = 0.5 * (K_mat + K_mat.T)
    G = K_mat.T @ K_mat
    g = K_mat.T @ e_const
    tr_exact = 1.0 / (2.0 * H + 1.0)               # int int 2H (t-s)^(2H-1) on the unit square
    tr_gap = 0.5 * tr_exact - float(np.trace(S @ S))
    return S, G, e_const, g, tr_exact, tr_gap


@lru_cache(maxsize=4)
def nodes(edges=EDGES, order=ORDER):
    x, w = leggauss(order)
    U, W = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        U.append((hi + lo) / 2 + x * (hi - lo) / 2)
        W.append(w * (hi - lo) / 2)
    return np.concatenate(U), np.concatenate(W)


def char_fn(u, s0p, nup, rho, H=H_DEFAULT, M=96):
    """E[exp(i z log(S_1/S_0))] at z = u - i/2 for unit-maturity parameters (vectorised over u)."""
    S, G, e, g, tr_exact, tr_gap = unit_operator(H, M)
    z = np.asarray(u, dtype=float) - 0.5j
    w = 1j * z
    q = w * w * (1.0 - rho * rho) - w
    alpha = w * rho * nup
    A = alpha[:, None, None] * S[None] + (0.5 * q * nup * nup)[:, None, None] * G[None]
    lam = np.linalg.eigvals(2.0 * A)
    log_det2 = np.sum(np.log(1.0 - lam) + lam, axis=1) - 2.0 * alpha * alpha * tr_gap
    b = (w * rho * s0p)[:, None] * e[None] + (q * s0p * nup)[:, None] * g[None]
    eye = np.eye(S.shape[0])
    sol = np.linalg.solve(eye[None] - 2.0 * A, b[..., None])[..., 0]
    quad = 0.5 * np.einsum('ij,ij->i', b, sol)
    log_phi = -0.5 * log_det2 + 0.5 * q * nup * nup * tr_exact + 0.5 * q * s0p * s0p + quad
    return np.exp(log_phi)


def calls_order(K, T, s0, nu, rho, M, H=H_DEFAULT):
    """Forward-normalised call prices at a single operator order M."""
    u, wts = nodes()
    phi = char_fn(u, s0 * math.sqrt(T), nu * T ** (H + 0.5), rho, H, M)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    phase = np.exp(-1j * u[:, None] * np.log(K)[None, :])
    integral = ((wts / (u * u + 0.25))[:, None] * (phase * phi[:, None]).real).sum(axis=0)
    return 1.0 - np.sqrt(K) / np.pi * integral


def calls(K, T, s0, nu, rho, H=H_DEFAULT, orders=RICHARDSON):
    """Richardson-extrapolated exact call prices (rate 1-2H in the operator order)."""
    Ma, Mb = orders
    pa = calls_order(K, T, s0, nu, rho, Ma, H)
    pb = calls_order(K, T, s0, nu, rho, Mb, H)
    r = (Mb / Ma) ** (1.0 - 2.0 * H)
    return pb + (pb - pa) / (r - 1.0)
