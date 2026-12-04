"""Aggregate ER2 (rough Bergomi) and evaluate the pre-registered ER3 diagnostic (PROTOCOL_ER2.md, _ER3_)."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "er2"
GRIDS, METHODS = (16, 32, 64), ("leftpoint", "ce_i_only", "ce_adapted", "hybrid")
ER1_EXPLOITED = {13, 15, 20, 28, 30, 31, 32, 47, 48, 49, 50, 86, 125}


def load(name):
    return pd.concat([pd.read_csv(p) for p in sorted(OUT.glob(f"shard*/{name}.csv"))], ignore_index=True)


def block_ci(x, block=5, draws=5000, seed=20261204):
    x = np.asarray(x, float); n = len(x)
    if n < block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed); st = np.arange(n - block + 1); k = int(np.ceil(n / block))
    m = [x[(rng.choice(st, size=k)[:, None] + np.arange(block)[None, :]).ravel()[:n]].mean() for _ in range(draws)]
    return tuple(np.percentile(m, [2.5, 97.5]))


def main():
    ref, fits = load("reference"), load("fits")
    ref["bounds"] = ref["bounds"].fillna(""); fits["bounds"] = fits["bounds"].fillna("")
    hist = ref[ref.source == "HistoricalData"].sort_values("date")
    inter = hist[hist.bounds == ""].set_index("idx")
    fits = fits.merge(ref[["idx", "se_rho", "heldout_mae", "heldout_inside"]].rename(
        columns={"se_rho": "se_ref", "heldout_mae": "ref_fit_mae", "heldout_inside": "ref_fit_inside"}), on="idx")
    fits["mc_se_rho"] = fits.rep_sd_rho / 2.0          # four replicates
    F = fits[fits.idx.isin(inter.index)]
    checks = dict(sessions=int(ref.idx.nunique()), historical=len(hist), interior=len(inter),
                  bound_stratum=int((hist.bounds != "").sum()), fit_rows=len(fits),
                  generic_starts_used=int(ref.generic_starts_used.sum()))
    d128 = (inter.rho - inter.rho_128).abs()
    checks["reference_median_abs_rho256_minus_rho128"] = float(d128.median())
    checks["reference_max_abs_rho256_minus_rho128"] = float(d128.max())
    checks["median_1p96_se_ref"] = float(1.96 * inter.se_rho.median())
    checks["reference_adequate"] = bool(d128.median() <= 0.25 * 1.96 * inter.se_rho.median())

    rows = []
    for pop in ("market", "twin"):
        for n in GRIDS:
            for m in METHODS:
                g = F[(F.population == pop) & (F.n == n) & (F.method == m)].sort_values("date")
                lo, hi = block_ci(g.d_rho)
                mat = g.d_rho.abs() > 1.96 * g.se_ref
                rows.append(dict(population=pop, n=n, method=m, sessions=len(g), mean_d_rho=g.d_rho.mean(), lo95=lo, hi95=hi,
                                 median_d_rho=g.d_rho.median(), negative=int((g.d_rho < 0).sum()), material=int(mat.sum()),
                                 material_beyond_mc=int(((g.d_rho.abs() - 1.96 * g.mc_se_rho) > 1.96 * g.se_ref).sum()),
                                 mean_d_eta=g.d_eta.mean(), mean_d_xi0=g.d_xi0.mean(), median_mc_se=g.mc_se_rho.median(),
                                 own_mae=g.own_mae.mean(), ref_repriced_mae=g.ref_mae.mean(), ref_fit_mae=g.ref_fit_mae.mean(),
                                 own_below_and_material=int(((g.own_mae < g.ref_mae) & mat).sum()),
                                 own_inside=int(g.own_inside.clip(lower=0).sum()) if pop == "market" else -1,
                                 ref_inside=int(g.ref_inside.clip(lower=0).sum()) if pop == "market" else -1,
                                 engine_bound=int((g.bounds != "").sum())))
    S = pd.DataFrame(rows); S.to_csv(OUT / "summary.csv", index=False)

    w = F.pivot_table(index=["idx", "n", "method"], columns="population", values="d_rho")
    w["diff"] = w.market - w.twin
    exploited = set(w[w["diff"].abs() > 0.03].index.get_level_values(0))
    N, K, nn = len(inter), len(ER1_EXPLOITED & set(inter.index)), len(exploited)
    overlap = len(exploited & ER1_EXPLOITED)
    p_hyp = float(hypergeom.sf(overlap - 1, N, K, nn)) if nn and K else float("nan")
    rest = w[~w.index.get_level_values(0).isin(exploited)]
    agree = rest.groupby(level=[1, 2])["diff"].agg(["mean", "std"]).reset_index()
    agree.to_csv(OUT / "twin_market_agreement_rest.csv", index=False)

    s = S.set_index(["population", "n", "method"])
    hyp = dict(
        R1_material_share_n16={m: float(s.loc[("market", 16, m), "material"] / s.loc[("market", 16, m), "sessions"])
                               for m in METHODS},
        R2_twin_mean_d_rho={m: [float(s.loc[("twin", n, m), "mean_d_rho"]) for n in GRIDS] for m in METHODS},
        R3_share_own_below_and_material_n16={m: float(s.loc[("market", 16, m), "own_below_and_material"]
                                                       / s.loc[("market", 16, m), "sessions"]) for m in METHODS},
        R4=dict(exploited_er2=sorted(int(i) for i in exploited), er1_in_subsample=K, overlap=overlap,
                interior=N, hypergeom_p=p_hyp,
                rest_max_abs_mean_diff=float(agree["mean"].abs().max()) if len(agree) else float("nan")))
    hyp["R1_pass"] = bool(hyp["R1_material_share_n16"]["leftpoint"] >= .10 and hyp["R1_material_share_n16"]["hybrid"] >= .10)
    hyp["R2_pass"] = bool(all(hyp["R2_twin_mean_d_rho"][m][0] < 0 and abs(hyp["R2_twin_mean_d_rho"][m][2]) < abs(hyp["R2_twin_mean_d_rho"][m][0])
                              for m in ("leftpoint", "ce_i_only")))
    hyp["R3_pass"] = bool(max(hyp["R3_share_own_below_and_material_n16"].values()) > .5)
    hyp["R4_pass"] = bool(p_hyp < .05)

    # ER3: no-reference diagnostic on market quotes, interior sessions
    Mk = F[F.population == "market"]
    wide = Mk.pivot_table(index=["idx", "method"], columns="n", values="rho")
    seown = Mk.pivot_table(index=["idx", "method"], columns="n", values="se_own_rho")
    dref = Mk.pivot_table(index=["idx", "method"], columns="n", values="d_rho")
    seref = inter.se_rho.reindex(wide.index.get_level_values(0)).to_numpy()
    diag = []
    for a, factor in ((1.0, 2.0), (0.8, 1.0 / (1 - 2 ** -0.8))):
        for n0, n1 in ((16, 32), (32, 64)):
            flag = factor * (wide[n0] - wide[n1]).abs().to_numpy() > 1.96 * seown[n1].to_numpy()
            mat = dref[n0].abs().to_numpy() > 1.96 * seref
            for m in METHODS:
                k = wide.index.get_level_values(1) == m
                tp, fn = int((flag & mat)[k].sum()), int((~flag & mat)[k].sum())
                fp, tn = int((flag & ~mat)[k].sum()), int((~flag & ~mat)[k].sum())
                diag.append(dict(rate=a, n=n0, method=m, tp=tp, fn=fn, fp=fp, tn=tn,
                                 sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                                 specificity=tn / (tn + fp) if tn + fp else np.nan))
    D = pd.DataFrame(diag); D.to_csv(OUT / "diagnostic.csv", index=False)
    prim = D[(D.rate == 1.0) & (D.n == 16)].set_index("method")
    er3 = dict(primary={m: dict(sensitivity=float(prim.loc[m, "sensitivity"]), specificity=float(prim.loc[m, "specificity"]),
                                tp=int(prim.loc[m, "tp"]), fn=int(prim.loc[m, "fn"]), fp=int(prim.loc[m, "fp"]), tn=int(prim.loc[m, "tn"]))
                        for m in METHODS})
    er3["success"] = bool(all(prim.loc[m, "sensitivity"] >= .8 and prim.loc[m, "specificity"] >= .8
                              for m in ("leftpoint", "ce_i_only", "hybrid")))
    ratio = (seown[32].to_numpy() / seref)
    er3["se_own_over_se_ref_n32_quantiles"] = [float(x) for x in np.nanpercentile(ratio, [5, 25, 50, 75, 95])]
    re_rows = []
    for m in METHODS:
        k = wide.index.get_level_values(1) == m
        sub = wide[k]; tr = inter.rho.reindex(sub.index.get_level_values(0)).to_numpy()
        for name, est in (("raw32", sub[32].to_numpy()), ("raw64", sub[64].to_numpy()),
                          ("RE16_32", 2 * sub[32].to_numpy() - sub[16].to_numpy())):
            e = est - tr
            re_rows.append(dict(method=m, estimator=name, mean_err=float(e.mean()), mae=float(np.abs(e).mean()),
                                material=int((np.abs(e) > 1.96 * inter.se_rho.reindex(sub.index.get_level_values(0)).to_numpy()).sum())))
    pd.DataFrame(re_rows).to_csv(OUT / "extrapolation.csv", index=False)
    (OUT / "hypotheses.json").write_text(json.dumps(dict(checks=checks, hypotheses=hyp, er3=er3), indent=2))
    print(json.dumps(dict(checks=checks, hypotheses=hyp, er3=er3), indent=2))


if __name__ == "__main__":
    main()
