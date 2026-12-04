"""ER1-X: parameter extrapolation across grids and refinement-trigger diagnostic (PROTOCOL_ER1_ADDENDUM_X.md)."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "er1"
METHODS = ("leftpoint", "ce_i_only", "ce_adapted")
PAIRS = ((16, 32), (32, 64), (64, 128))
PARAMS = ("sigma0", "nu", "rho")


def load(name):
    return pd.concat([pd.read_csv(p) for p in sorted(OUT.glob(f"shard*/{name}.csv"))], ignore_index=True)


def main():
    exact = load("exact")
    exact["bounds"] = exact["bounds"].fillna("")
    fits = load("fits")
    interior = exact[(exact.source == "HistoricalData") & (exact.bounds == "")]
    ref = interior.set_index("idx")
    rows, trig = [], []
    for pop in ("market", "twin"):
        for m in METHODS:
            g = fits[(fits.population == pop) & (fits.method == m) & fits.idx.isin(ref.index)]
            wide = {p: g.pivot(index="idx", columns="n", values=p) for p in PARAMS}
            se = ref.loc[wide["rho"].index, "se_rho"]
            truth = {p: ref.loc[wide[p].index, p] for p in PARAMS}
            candidates = {f"raw{n}": {p: wide[p][n] for p in PARAMS} for n in (16, 32, 64, 128)}
            for a in (1.0, 0.8):
                for lo, hi in PAIRS:
                    candidates[f"RE{lo}_{hi}_a{a:g}"] = {
                        p: wide[p][hi] + (wide[p][hi] - wide[p][lo]) / (2 ** a - 1) for p in PARAMS}
            cost = {"raw16": 16, "raw32": 32, "raw64": 64, "raw128": 128}
            for name, est in candidates.items():
                err = est["rho"] - truth["rho"]
                c = cost[name] if name in cost else sum(int(x) for x in name[2:].split("_a")[0].split("_"))
                rows.append(dict(population=pop, method=m, estimator=name, cost_steps=c, sessions=len(err),
                                 mean_err_rho=err.mean(), mae_rho=err.abs().mean(),
                                 material=int((err.abs() > 1.96 * se).sum()),
                                 mae_sigma0=(est["sigma0"] - truth["sigma0"]).abs().mean(),
                                 mae_nu=(est["nu"] - truth["nu"]).abs().mean()))
            for lo, hi in PAIRS:
                flag = (wide["rho"][lo] - wide["rho"][hi]).abs() > 1.96 * se
                material = (wide["rho"][lo] - truth["rho"]).abs() > 1.96 * se
                trig.append(dict(population=pop, method=m, n=lo, sessions=len(se),
                                 true_pos=int((flag & material).sum()), false_neg=int((~flag & material).sum()),
                                 false_pos=int((flag & ~material).sum()), true_neg=int((~flag & ~material).sum())))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "extrapolation.csv", index=False)
    tr = pd.DataFrame(trig)
    tr["sensitivity"] = tr.true_pos / (tr.true_pos + tr.false_neg)
    tr["specificity"] = tr.true_neg / (tr.true_neg + tr.false_pos)
    tr.to_csv(OUT / "refinement_trigger.csv", index=False)
    verdict = {}
    for pop in ("market", "twin"):
        for m in ("leftpoint", "ce_i_only"):
            r = res[(res.population == pop) & (res.method == m)].set_index("estimator")
            verdict[f"{pop}/{m}"] = dict(
                RE16_32_material=int(r.loc["RE16_32_a1", "material"]), raw128_material=int(r.loc["raw128", "material"]),
                RE16_32_mae=float(r.loc["RE16_32_a1", "mae_rho"]), raw128_mae=float(r.loc["raw128", "mae_rho"]),
                success=bool(r.loc["RE16_32_a1", "material"] <= r.loc["raw128", "material"]
                             and r.loc["RE16_32_a1", "mae_rho"] < r.loc["raw128", "mae_rho"]))
    verdict["overall_success"] = all(v["success"] for v in verdict.values() if isinstance(v, dict))
    (OUT / "extrapolation_verdict.json").write_text(json.dumps(verdict, indent=2))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
