"""ER1 driver: exact-reference calibration audit of three RSS engines on the frozen SPXW panel (PROTOCOL_ER1.md)."""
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
import json
import time
import numpy as np
import pandas as pd

import calib as CB
import rss_exact as RX
import rss_mc as MC

GRIDS = (16, 32, 64, 128)
REPS, HALF = 8, 2048
OUT = HERE / "outputs" / "er1"


def seed(idx, n, purpose, rep):
    return 50_000_000 + 100_000 * idx + 100 * n + 50 * purpose + rep


def generic_starts(v):
    return [(v, .3, -.7), (v, .8, -.5), (.9 * v, .5, -.9), (v, .15, -.8)]


def engine_fit(fit_reps, pooled, method, T, k, target, weight, v):
    f0 = CB.fit(lambda x, kk: MC.calls(fit_reps[0], method, kk, T, *x), k, target, weight, generic_starts(v))
    fp = CB.fit(lambda x, kk: MC.calls(pooled, method, kk, T, *x), k, target, weight, [f0["x"]])
    reps = []
    for s in fit_reps:
        reps.append(CB.fit(lambda x, kk, s=s: MC.calls(s, method, kk, T, *x), k, target, weight, [fp["x"]])["x"])
    return fp, f0, np.array(reps)


def session_job(job):
    idx, d = job
    clock = time.perf_counter()
    T, DF = d["T"], d["D"] * d["F"]
    banks = {}
    for n in GRIDS:
        fit_reps = [MC.path_stats(n, seed(idx, n, 0, r), HALF) for r in range(REPS)]
        score_reps = [MC.path_stats(n, seed(idx, n, 1, r), HALF) for r in range(REPS)]
        banks[n] = (fit_reps, MC.pool(fit_reps), MC.pool(score_reps))
    t_banks = time.perf_counter() - clock

    market = {(n, m): engine_fit(banks[n][0], banks[n][1], m, T, d["k"], d["target"], d["weight"], d["vol"])
              for n in GRIDS for m in MC.METHODS}

    exact_price = lambda x, kk: RX.calls(kk, T, *x)
    xa, xb = market[(128, "ce_i_only")][0]["x"], market[(16, "leftpoint")][0]["x"]
    ex_a = CB.fit(exact_price, d["k"], d["target"], d["weight"], [xa])
    ex_b = CB.fit(exact_price, d["k"], d["target"], d["weight"], [xb])
    agree = float(np.max(np.abs(ex_a["x"] - ex_b["x"])))
    ex = ex_a if ex_a["loss"] <= ex_b["loss"] else ex_b
    generic_used = False
    if agree > 1e-4:
        generic_used = True
        ex_g = CB.fit(exact_price, d["k"], d["target"], d["weight"], generic_starts(d["vol"]))
        if ex_g["loss"] < ex["loss"]:
            ex = ex_g
    theta = ex["x"]
    se_s, se_r = CB.identification_se(ex["jac"], ex["fun"])
    p_train_true = RX.calls(d["k"], T, *theta)
    p_test_true = RX.calls(d["kt"], T, *theta)

    twin = {(n, m): engine_fit(banks[n][0], banks[n][1], m, T, d["k"], p_train_true, d["weight"], d["vol"])
            for n in GRIDS for m in MC.METHODS}

    def market_score(pred_uf):
        pts = (pred_uf - d["offset_t"]) * DF
        return float(np.mean(np.abs(pts - d["mid_t"]))), int(np.sum((pts >= d["bid_t"]) & (pts <= d["ask_t"])))

    ex_mae, ex_inside = market_score(p_test_true)
    base = dict(source=d["source"], date=d["date"], idx=idx, T=T, DF=DF)
    exact_row = dict(**base, sigma0=theta[0], nu=theta[1], rho=theta[2], loss=ex["loss"],
                     se_sigma0=se_s[0], se_nu=se_s[1], se_rho=se_s[2],
                     se_resid_sigma0=se_r[0], se_resid_nu=se_r[1], se_resid_rho=se_r[2],
                     start_agreement=agree, generic_starts_used=generic_used,
                     bounds="/".join(CB.active_bounds(theta)), heldout_mae=ex_mae, heldout_inside=ex_inside,
                     loss_start_a=ex_a["loss"], loss_start_b=ex_b["loss"], nfev=ex_a["nfev"] + ex_b["nfev"])
    rows, reps = [], []
    for population, fits in (("market", market), ("twin", twin)):
        for (n, m), (fp, f0, rx) in fits.items():
            x = fp["x"]
            own = MC.calls(banks[n][2], m, d["kt"], T, *x)
            exact_repriced = RX.calls(d["kt"], T, *x)
            if population == "market":
                own_mae, own_in = market_score(own)
                ex_mae_e, ex_in_e = market_score(exact_repriced)
            else:
                own_mae, own_in = float(np.mean(np.abs(own - p_test_true)) * DF), -1
                ex_mae_e, ex_in_e = float(np.mean(np.abs(exact_repriced - p_test_true)) * DF), -1
            delta = x - theta
            rep_mean, rep_sd = rx.mean(axis=0), rx.std(axis=0, ddof=1)
            rows.append(dict(**base, population=population, n=n, method=m,
                             sigma0=x[0], nu=x[1], rho=x[2], loss=fp["loss"], loss_stage1=f0["loss"],
                             d_sigma0=delta[0], d_nu=delta[1], d_rho=delta[2],
                             z_sigma0=delta[0] / se_s[0], z_nu=delta[1] / se_s[1], z_rho=delta[2] / se_s[2],
                             rep_mean_rho=rep_mean[2], rep_sd_rho=rep_sd[2], rep_sd_sigma0=rep_sd[0], rep_sd_nu=rep_sd[1],
                             own_mae=own_mae, own_inside=own_in, exact_mae=ex_mae_e, exact_inside=ex_in_e,
                             bounds="/".join(CB.active_bounds(x)), nfev=fp["nfev"] + f0["nfev"]))
            for r, xr in enumerate(rx):
                reps.append(dict(**base, population=population, n=n, method=m, rep=r,
                                 sigma0=xr[0], nu=xr[1], rho=xr[2]))
    exact_row["seconds"] = time.perf_counter() - clock
    exact_row["seconds_banks"] = t_banks
    return idx, exact_row, rows, reps


def main():
    # Parallelism uses independent shard processes, each writing its own files; aggregate_er1.py concatenates them.
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    args = ap.parse_args()
    out = OUT / f"shard{args.shard}"
    out.mkdir(parents=True, exist_ok=True)
    panel = CB.load_panel()
    done = set(pd.read_csv(out / "exact.csv").idx) if (out / "exact.csv").exists() else set()
    jobs = [(i, d) for i, d in enumerate(panel)
            if i % args.nshards == args.shard and i not in done and (args.only is None or i in args.only)]
    print(f"shard {args.shard}/{args.nshards}: {len(jobs)} sessions to run, {len(done)} done", flush=True)
    t0 = time.perf_counter()
    for k, job in enumerate(jobs, 1):
        idx, exact_row, rows, reps = session_job(job)
        for name, data in (("exact", [exact_row]), ("fits", rows), ("replicates", reps)):
            path = out / f"{name}.csv"
            pd.DataFrame(data).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"[{k}/{len(jobs)}] session {idx} {exact_row['date']} {exact_row['seconds']:.0f}s "
              f"rho_exact={exact_row['rho']:.4f} elapsed={time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
