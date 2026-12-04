"""Independent checks of ER1 (run after run_er1.py).

--part ref    : exact-reference refinement at every session's exact fit. Richardson (64,128) versus (96,192) prices
                on all 16 strikes, and the Gauss-Newton parameter change this implies for the exact fit.
--part refit  : eight sessions refitted at n = 16 and 64 with fresh seeds and a different optimiser (bounded
                Nelder-Mead, best of the four generic starts); also each engine's own spread-based rho yardstick.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import calib as CB
import rss_exact as RX
import rss_mc as MC

OUT = HERE / "outputs" / "er1_verify"
REFIT_SESSIONS = (8, 24, 40, 56, 72, 88, 104, 120)


def load(name):
    return pd.concat([pd.read_csv(p) for p in sorted((HERE / "outputs" / "er1").glob(f"shard*/{name}.csv"))],
                     ignore_index=True)


def part_ref(shard, nshards):
    panel = CB.load_panel()
    exact = load("exact").set_index("idx")
    rows = []
    for idx in sorted(exact.index):
        if idx % nshards != shard:
            continue
        d, e = panel[idx], exact.loc[idx]
        th = e[["sigma0", "nu", "rho"]].to_numpy(float)
        T, DF = d["T"], d["D"] * d["F"]
        kk = np.r_[d["k"], d["kt"]]
        p1 = RX.calls(kk, T, *th, orders=(64, 128))
        p2 = RX.calls(kk, T, *th, orders=(96, 192))
        # Gauss-Newton parameter change if the training prices moved from p1 to p2 (central differences).
        steps = np.array([1e-4, 1e-4, 1e-4])
        J = np.empty((len(d["k"]), 3))
        for j in range(3):
            up, dn = th.copy(), th.copy()
            up[j] += steps[j]; dn[j] -= steps[j]
            J[:, j] = (RX.calls(d["k"], T, *up) - RX.calls(d["k"], T, *dn)) / (2 * steps[j]) * d["weight"]
        r = (p2[:8] - p1[:8]) * d["weight"]
        # Refit under p2: min ||(p1(theta') + delta - target) w||; at the p1 optimum J'r0 = 0, so
        # theta' - theta = -(J'J)^-1 J' (delta w).
        dtheta = -np.linalg.lstsq(J, r, rcond=None)[0]
        rows.append(dict(idx=idx, date=e["date"], max_price_diff_pts=float(np.abs(p2 - p1).max() * DF),
                         max_price_diff_halfspreads=float(np.abs(r).max()),
                         d_sigma0=dtheta[0], d_nu=dtheta[1], d_rho=dtheta[2], se_rho=e["se_rho"],
                         jac_se_rho=float(np.sqrt(np.linalg.inv(J.T @ J)[2, 2] / 3))))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"ref_shard{shard}.csv", index=False)


def part_refit(shard, nshards):
    panel = CB.load_panel()
    fits = load("fits")
    exact = load("exact").set_index("idx")
    rows = []
    for idx in REFIT_SESSIONS:
        if idx % nshards != shard:
            continue
        d = panel[idx]
        T = d["T"]
        for n in (16, 64):
            banks = [MC.path_stats(n, 70_000_000 + 100_000 * idx + 100 * n + r, 2048) for r in range(8)]
            pooled = MC.pool(banks)
            for m in MC.METHODS:
                def loss(x):
                    if np.any(x < CB.LOWER) or np.any(x > CB.UPPER):
                        return 1e12
                    r = (MC.calls(pooled, m, d["k"], T, *x) - d["target"]) * d["weight"]
                    return float(np.mean(r * r))
                best = None
                v = d["vol"]
                for x0 in [(v, .3, -.7), (v, .8, -.5), (.9 * v, .5, -.9), (v, .15, -.8)]:
                    opt = minimize(loss, np.clip(x0, CB.LOWER + 1e-6, CB.UPPER - 1e-6), method="Nelder-Mead",
                                   options=dict(xatol=1e-6, fatol=1e-10, maxfev=2500, adaptive=True))
                    if best is None or opt.fun < best.fun:
                        best = opt
                x = best.x
                # Engine's own spread-based yardstick at its fit (central differences on common paths).
                J = np.empty((len(d["k"]), 3))
                for j in range(3):
                    h = 1e-4
                    up, dn = x.copy(), x.copy()
                    up[j] += h; dn[j] -= h
                    J[:, j] = (MC.calls(pooled, m, d["k"], T, *up) - MC.calls(pooled, m, d["k"], T, *dn)) / (2 * h) * d["weight"]
                own_se = float(np.sqrt(np.linalg.inv(J.T @ J)[2, 2] / 3))
                main = fits[(fits.idx == idx) & (fits.population == "market") & (fits.n == n) & (fits.method == m)].iloc[0]
                rows.append(dict(idx=idx, date=d["date"], n=n, method=m, rho_indep=x[2], sigma0_indep=x[0], nu_indep=x[1],
                                 loss_indep=best.fun, rho_main=main.rho, mc_se_main=main.rep_sd_rho / np.sqrt(8),
                                 d_rho_indep=x[2] - exact.loc[idx, "rho"], d_rho_main=main.d_rho,
                                 own_se_rho=own_se, exact_se_rho=exact.loc[idx, "se_rho"]))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"refit_shard{shard}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("ref", "refit"), required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    (part_ref if a.part == "ref" else part_refit)(a.shard, a.nshards)
