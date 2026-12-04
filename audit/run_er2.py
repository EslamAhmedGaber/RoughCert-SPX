"""ER2 driver: rough Bergomi calibration audit against a fine-grid RoughCert-CE reference (PROTOCOL_ER2.md)."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import argparse
import gc
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import calib as CB
import rb_engines as RB

GRIDS = (16, 32, 64)
LOWER = np.array([0.004, 0.2, -0.99])
UPPER = np.array([0.36, 5.0, 0.0])
OUT = HERE / "outputs" / "er2"
SESSIONS = tuple(range(1, 128, 2)) + (0,)


def seed(idx, n, purpose, rep):
    return 60_000_000 + 100_000 * idx + 100 * n + 10 * purpose + rep


def starts(v):
    return [(v * v, 1.5, -.7), (v * v, 2.5, -.5), (.8 * v * v, 1.0, -.9), (v * v, 0.8, -.8)]


def fit(pricer, k, target, weight, x0s, tol=1e-10):
    best = None
    for x0 in x0s:
        x0 = np.clip(np.asarray(x0, float), LOWER + 1e-9, UPPER - 1e-9)
        o = least_squares(lambda x: (pricer(x, k) - target) * weight, x0, bounds=(LOWER, UPPER), method="trf",
                          x_scale=np.array([.01, .3, .2]), ftol=tol, xtol=tol, gtol=tol, max_nfev=400)
        if best is None or np.mean(o.fun ** 2) < np.mean(best.fun ** 2):
            best = o
    return best


def se_spread(jac):
    try:
        return np.sqrt(np.maximum(np.diag(np.linalg.inv(jac.T @ jac)) / 3.0, 0.0))
    except np.linalg.LinAlgError:
        return np.full(3, np.nan)


def bounds_of(x, tol=1e-6):
    names = ("xi0", "eta", "rho")
    return "/".join(names[i] for i in range(3) if x[i] - LOWER[i] < tol or UPPER[i] - x[i] < tol)


def banks_for(idx, n, purpose_grid, purpose_hyb):
    g = [RB.exact_grid_bank(n, seed(idx, n, purpose_grid, r), 2048) for r in range(4)]
    h = [RB.hybrid_bank(n, seed(idx, n, purpose_hyb, r), 2048) for r in range(4)]
    return {"grid": (g, RB.pool(g)), "hybrid": (h, RB.pool(h))}


def engine_fits(banks, T, k, target, weight, v):
    res = {}
    for m in RB.METHODS:
        reps, pooled = banks["hybrid" if m == "hybrid" else "grid"]
        f0 = fit(RB.Pricer(reps[0], m, T), k, target, weight, starts(v))
        fp = fit(RB.Pricer(pooled, m, T), k, target, weight, [f0.x])
        rx = np.array([fit(RB.Pricer(r, m, T), k, target, weight, [fp.x]).x for r in reps])
        res[m] = (fp, f0, rx)
    return res


def session_job(idx, d):
    clock = time.perf_counter()
    T, DF, k, kt = d["T"], d["D"] * d["F"], d["k"], d["kt"]

    def mscore(pred):
        pts = (pred - d["offset_t"]) * DF
        return float(np.mean(np.abs(pts - d["mid_t"]))), int(np.sum((pts >= d["bid_t"]) & (pts <= d["ask_t"])))

    market = {}
    for n in GRIDS:
        banks = banks_for(idx, n, 0, 1)
        market[n] = engine_fits(banks, T, k, d["target"], d["weight"], d["vol"])
        del banks; gc.collect()

    refb = RB.pool([RB.exact_grid_bank(256, 80_000_000 + 1_000 * idx + r, 2048, need_causal=False, dtype=np.float32)
                    for r in range(8)])
    ref = RB.Pricer(refb, "ce_i_only", T)
    xa, xb = market[64]["ce_i_only"][0].x, market[16]["leftpoint"][0].x
    ra, rb_ = fit(ref, k, d["target"], d["weight"], [xa]), fit(ref, k, d["target"], d["weight"], [xb])
    agree = float(np.max(np.abs(ra.x - rb_.x)))
    rf = ra if np.mean(ra.fun ** 2) <= np.mean(rb_.fun ** 2) else rb_
    generic = agree > 1e-4
    if generic:
        rg = fit(ref, k, d["target"], d["weight"], starts(d["vol"]))
        if np.mean(rg.fun ** 2) < np.mean(rf.fun ** 2):
            rf = rg
    th = rf.x.copy()
    se_ref = se_spread(rf.jac)
    p_tr, p_te = ref(th, k), ref(th, kt)
    ref_mae, ref_in = mscore(p_te)

    chk = RB.pool([RB.exact_grid_bank(128, 81_000_000 + 1_000 * idx + r, 2048, need_causal=False, dtype=np.float32)
                   for r in range(8)])
    rc = fit(RB.Pricer(chk, "ce_i_only", T), k, d["target"], d["weight"], [th])
    del chk; gc.collect()

    twin, rows, reps = {}, [], []
    for n in GRIDS:
        banks = banks_for(idx, n, 0, 1)
        twin[n] = engine_fits(banks, T, k, p_tr, d["weight"], d["vol"])
        del banks; gc.collect()
        score = banks_for(idx, n, 2, 3)
        for pop, fits in (("market", market[n]), ("twin", twin[n])):
            for m, (fp, f0, rx) in fits.items():
                x = fp.x
                own = RB.Pricer(score["hybrid" if m == "hybrid" else "grid"][1], m, T)(x, kt)
                rep_ref = ref(x, kt)
                if pop == "market":
                    own_mae, own_in = mscore(own)
                    rr_mae, rr_in = mscore(rep_ref)
                else:
                    own_mae, own_in = float(np.mean(np.abs(own - p_te)) * DF), -1
                    rr_mae, rr_in = float(np.mean(np.abs(rep_ref - p_te)) * DF), -1
                delta = x - th
                se_own = se_spread(fp.jac)
                rows.append(dict(source=d["source"], date=d["date"], idx=idx, population=pop, n=n, method=m,
                                 xi0=x[0], eta=x[1], rho=x[2], loss=float(np.mean(fp.fun ** 2)),
                                 loss_stage1=float(np.mean(f0.fun ** 2)),
                                 d_xi0=delta[0], d_eta=delta[1], d_rho=delta[2], z_rho=delta[2] / se_ref[2],
                                 rep_sd_rho=rx[:, 2].std(ddof=1), rep_sd_eta=rx[:, 1].std(ddof=1),
                                 se_own_rho=se_own[2], own_mae=own_mae, own_inside=own_in,
                                 ref_mae=rr_mae, ref_inside=rr_in, bounds=bounds_of(x)))
                for r, xr in enumerate(rx):
                    reps.append(dict(idx=idx, population=pop, n=n, method=m, rep=r, xi0=xr[0], eta=xr[1], rho=xr[2]))
        del score; gc.collect()
    exact_row = dict(source=d["source"], date=d["date"], idx=idx, T=T, DF=DF, xi0=th[0], eta=th[1], rho=th[2],
                     loss=float(np.mean(rf.fun ** 2)), se_xi0=se_ref[0], se_eta=se_ref[1], se_rho=se_ref[2],
                     start_agreement=agree, generic_starts_used=generic, bounds=bounds_of(th),
                     heldout_mae=ref_mae, heldout_inside=ref_in, rho_128=rc.x[2], eta_128=rc.x[1], xi0_128=rc.x[0],
                     loss_128=float(np.mean(rc.fun ** 2)), seconds=time.perf_counter() - clock)
    del refb; gc.collect()
    return exact_row, rows, reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    a = ap.parse_args()
    out = OUT / f"shard{a.shard}"
    out.mkdir(parents=True, exist_ok=True)
    panel = CB.load_panel()
    done = set(pd.read_csv(out / "reference.csv").idx) if (out / "reference.csv").exists() else set()
    todo = [i for j, i in enumerate(SESSIONS) if j % a.nshards == a.shard and i not in done
            and (a.only is None or i in a.only)]
    print(f"shard {a.shard}/{a.nshards}: {len(todo)} sessions to run, {len(done)} done", flush=True)
    t0 = time.perf_counter()
    for c, idx in enumerate(todo, 1):
        exact_row, rows, reps = session_job(idx, panel[idx])
        for name, data in (("reference", [exact_row]), ("fits", rows), ("replicates", reps)):
            path = out / f"{name}.csv"
            pd.DataFrame(data).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"[{c}/{len(todo)}] session {idx} {exact_row['date']} {exact_row['seconds']:.0f}s "
              f"rho_ref={exact_row['rho']:.4f} rho_128={exact_row['rho_128']:.4f} elapsed={time.perf_counter()-t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()
