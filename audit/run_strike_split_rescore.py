"""Rescoring of the round-04 strike-split study with the exact rough Stein-Stein reference.

Reads round04/calibration/outputs/rss_split_fits.csv (fits on training strikes) and the archived E1 prices
(results/e1_exact_laws.json), prices the test strikes with the exact Fourier reference (PCHIP in rho over a 0.01 grid)
and writes outputs/strike_splits_rescored.csv and outputs/strike_splits_rescored_summary.csv.
Usage: python -B audit/run_strike_split_rescore.py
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
import json

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import t as student_t

import rss_exact as RX

if __name__ == "__main__":
    archived = json.loads((ROOT / "results" / "e1_exact_laws.json").read_text())["rough_stein_stein_H010_exact"]
    ssf = pd.read_csv(HERE / "round04" / "calibration" / "outputs" / "rss_split_fits.csv")
    K7 = np.array([.85, .9, .95, 1., 1.05, 1.1, 1.15])
    rho_lo = min(-0.97, ssf.rho.min() - 0.005); rho_hi = max(-0.55, ssf.rho.max() + 0.005)
    grid_r = np.round(np.arange(rho_lo, rho_hi + 1e-9, 0.01), 4)
    surf = np.array([RX.calls(K7, .5, .2, .25, r) for r in grid_r])
    ex_curve = PchipInterpolator(grid_r, surf, axis=0)
    mid = (grid_r[:-1] + grid_r[1:]) / 2
    chk_idx = np.linspace(0, len(mid) - 1, 6).astype(int)
    interp_err = max(np.abs(ex_curve(mid[i]) - RX.calls(K7, .5, .2, .25, mid[i])).max() for i in chk_idx)
    truth_ex = RX.calls(K7, .5, .2, .25, -.70)
    print(f"surface {len(grid_r)} nodes; max PCHIP error at 6 midpoints {interp_err:.1e}")
    arch_t = np.array(archived["prices"])
    S2 = ssf.copy()
    tests = S2.test.str.split("-").map(lambda s: np.array([int(x) for x in s]))
    S2["fourier_mae_exact"] = [np.abs(ex_curve(r)[t] - truth_ex[t]).mean() for r, t in zip(S2.rho, tests)]
    S2["fourier_mae_exact_vs_archived"] = [np.abs(ex_curve(r)[t] - arch_t[t]).mean() for r, t in zip(S2.rho, tests)]
    rows = []
    for steps in (16, 128):
        g = S2[S2.steps == steps]
        pv = g.pivot_table(index=["replicate", "train", "test", "both_wings"], columns="method",
                           values=["own_mae", "fourier_mae", "fourier_mae_exact", "rho_abs_error"])
        split = pv.groupby(level=["train", "test", "both_wings"]).mean()
        for pop, sel in (("all", split), ("both_wings", split[split.index.get_level_values("both_wings")])):
            own_d = sel[("own_mae", "ce_adapted")] - sel[("own_mae", "ce_i_only")]
            for scoring in ("fourier_mae", "fourier_mae_exact"):
                f_d = sel[(scoring, "ce_adapted")] - sel[(scoring, "ce_i_only")]
                rev = int(((own_d < 0) & (f_d > 0)).sum())
                rep = pv.copy()
                if pop == "both_wings":
                    rep = rep[rep.index.get_level_values("both_wings")]
                rd = (rep[(scoring, "ce_adapted")] - rep[(scoring, "ce_i_only")]).groupby(level="replicate").mean()
                half = student_t.ppf(.975, len(rd) - 1) * rd.std(ddof=1) / np.sqrt(len(rd))
                pr = int(((rep[("own_mae", "ce_adapted")] - rep[("own_mae", "ce_i_only")] < 0)
                          & (rep[(scoring, "ce_adapted")] - rep[(scoring, "ce_i_only")] > 0)).sum())
                rows.append(dict(steps=steps, population=pop, scoring=scoring, splits=len(sel), reversal=rev,
                                 pair_reversals=pr, pairs=len(rep), mean_diff=rd.mean(), half95=half))
    RS = pd.DataFrame(rows)
    S2.to_csv(OUT / "strike_splits_rescored.csv", index=False)
    RS.to_csv(OUT / "strike_splits_rescored_summary.csv", index=False)
    print(RS.to_string(index=False))
