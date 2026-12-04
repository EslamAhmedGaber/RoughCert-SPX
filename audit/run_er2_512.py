"""ER2 reference verification: refit RoughCert-CE at n = 512 on the eight pre-registered sessions."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import gc
import time

import numpy as np
import pandas as pd

import calib as CB
import rb_engines as RB
from run_er2 import fit, se_spread

CHECK = (9, 25, 41, 57, 73, 89, 105, 121)


def main(sessions=CHECK, name="reference_512_check.csv"):
    """Default: all eight pre-registered sessions. Seeds depend only on the session index, so a subset run
    (python run_er2_512.py 9 25 41) reproduces the same rows; parts are merged by merge_parts()."""
    out = HERE / "outputs" / "er2"
    ref = pd.concat([pd.read_csv(p) for p in sorted(out.glob("shard*/reference.csv"))]).set_index("idx")
    panel = CB.load_panel()
    rows = []
    for idx in sessions:
        assert idx in CHECK, idx
        t0 = time.perf_counter()
        d, r = panel[idx], ref.loc[idx]
        bank = RB.pool([RB.exact_grid_bank(512, 82_000_000 + 1_000 * idx + k, 2048, need_causal=False,
                                           dtype=np.float32) for k in range(4)])
        th = r[["xi0", "eta", "rho"]].to_numpy(float)
        o = fit(RB.Pricer(bank, "ce_i_only", d["T"]), d["k"], d["target"], d["weight"], [th])
        rows.append(dict(idx=idx, date=d["date"], rho_256=th[2], rho_128=r.rho_128, rho_512=o.x[2],
                         eta_256=th[1], eta_512=o.x[1], xi0_256=th[0], xi0_512=o.x[0], se_ref=r.se_rho,
                         loss_256=r.loss, loss_512=float(np.mean(o.fun ** 2)), seconds=time.perf_counter() - t0))
        print(rows[-1], flush=True)
        del bank; gc.collect()
    pd.DataFrame(rows).to_csv(out / name, index=False)


def merge_parts():
    out = HERE / "outputs" / "er2"
    parts = pd.concat([pd.read_csv(p) for p in sorted(out.glob("reference_512_part_*.csv"))], ignore_index=True)
    assert sorted(parts.idx) == sorted(CHECK), sorted(parts.idx)
    parts.sort_values("idx").to_csv(out / "reference_512_check.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge_parts()
    elif len(sys.argv) > 1:
        ids = tuple(int(a) for a in sys.argv[1:])
        main(ids, "reference_512_part_" + "_".join(map(str, ids)) + ".csv")
    else:
        main()
