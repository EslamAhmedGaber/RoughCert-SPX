"""Operator-order convergence of the rough Stein-Stein Fourier reference (Appendix B).

Call prices at nine strikes exp(linspace(-0.07, 0.07, 9)), T = 0.0811, (sigma0, nu, rho) = (0.22, 0.6, -0.8), for
Volterra-Legendre operator orders M = 48, 64, 96, 128, 192, 256, 384, 512; writes outputs/conv_study.npy (8 x 9).
Usage: python -B audit/run_conv_study.py
"""
import os
import sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs"

import numpy as np
from numpy.polynomial.legendre import leggauss

from src.exact_laws import build_volterra_legendre_operator, rough_stein_stein_cf

H = 0.1
EDGES_REF = [0, 1, 4, 12, 35, 85, 200]
_ops = {}


def unit_op(M):
    if M not in _ops:
        _ops[M] = build_volterra_legendre_operator(H, 1.0, M)
    return _ops[M]


def make_nodes(edges, order):
    x, w = leggauss(order)
    U, W = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        U.append((hi + lo) / 2 + x * (hi - lo) / 2); W.append(w * (hi - lo) / 2)
    return np.concatenate(U), np.concatenate(W)


def fourier_smile(K, T, s0, nu, rho, M=96, edges=EDGES_REF, order=16):
    """Unit-maturity Fourier prices of calls (forward 1) by self-similar scaling of (sigma0, nu)."""
    op, e = unit_op(M)
    s0p, nup = s0 * np.sqrt(T), nu * T ** (H + .5)
    u, w = make_nodes(edges, order)
    phi = np.array([rough_stein_stein_cf(x - .5j, H, 1.0, s0p, nup, rho, op, e) for x in u])
    K = np.atleast_1d(np.asarray(K, float))
    phase = np.exp(-1j * u[:, None] * np.log(K)[None, :])
    integ = ((w / (u * u + .25))[:, None] * (phase * phi[:, None]).real).sum(axis=0)
    return 1 - np.sqrt(K) / np.pi * integ, phi, u


if __name__ == "__main__":
    Kmk = np.exp(np.linspace(-.07, .07, 9))
    Ms = [48, 64, 96, 128, 192, 256, 384, 512]
    P = np.array([fourier_smile(Kmk, 0.0811, .22, .6, -.8, M=M)[0] for M in Ms])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "conv_study.npy", P)
    print("max |P_M - P_512| by M:", {M: f"{np.abs(P[i] - P[-1]).max():.2e}" for i, M in enumerate(Ms[:-1])})
