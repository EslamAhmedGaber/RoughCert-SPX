"""Weak convergence of the simulation engines to the exact Fourier prices on one market session (Appendix B).

Session 64 (30 September 2022) at its exact-model fit (outputs/er1_test_session64/exact.csv): 16 independent
replicates of 2,048 paths for n = 16, ..., 512 steps; writes outputs/v4_engine_convergence_s64.csv.
Requires round04/market_inputs/prepared/selected_quotes.csv (regenerate it from the supplier archives, see README).
Usage: python -B audit/run_engine_convergence.py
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
import pandas as pd

import calib as CB
import rss_exact as RX
import rss_mc as MC

if __name__ == "__main__":
    panel = CB.load_panel()
    ex_t = pd.read_csv(OUT / "er1_test_session64" / "exact.csv")
    d64 = panel[64]; T64 = d64["T"]; DF64 = d64["D"] * d64["F"]
    theta64 = ex_t[["sigma0", "nu", "rho"]].to_numpy()[0]
    K16 = np.sort(np.r_[d64["k"], d64["kt"]])
    p_four = RX.calls(K16, T64, *theta64)
    conv_rows = []
    for n in (16, 32, 64, 128, 256, 512):
        reps = 16
        vals = {m: [] for m in MC.METHODS}
        for r in range(reps):
            st = MC.path_stats(n, 90_000_000 + 1000 * n + r, 2048)
            for m in MC.METHODS:
                vals[m].append(MC.calls(st, m, K16, T64, *theta64))
            del st
        for m in MC.METHODS:
            v = np.array(vals[m]); err = (v.mean(0) - p_four) * DF64; se = v.std(0, ddof=1) / np.sqrt(reps) * DF64
            conv_rows.append(dict(n=n, method=m, max_abs_err_pts=np.abs(err).max(), mean_err_pts=err.mean(),
                                  max_se_pts=se.max(), max_abs_z=np.max(np.abs(err) / se)))
    conv_df = pd.DataFrame(conv_rows)
    conv_df.to_csv(OUT / "v4_engine_convergence_s64.csv", index=False)
    print(conv_df.pivot(index="n", columns="method", values="max_abs_err_pts").round(4).to_string())
