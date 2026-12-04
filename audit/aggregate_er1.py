"""Aggregate ER1 shards into the pre-specified summaries (PROTOCOL_ER1.md)."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "er1"
ROUND = HERE / "round04"
GRIDS, METHODS = (16, 32, 64, 128), ("leftpoint", "ce_i_only", "ce_adapted")
LABEL = {"leftpoint": "Left-point", "ce_i_only": "RoughCert-CE", "ce_adapted": "Jensen-J"}


def load(name):
    frames = [pd.read_csv(p) for p in sorted(OUT.glob(f"shard*/{name}.csv"))]
    return pd.concat(frames, ignore_index=True)


def block_ci(values, block=5, draws=5000, seed=20261203):
    """Moving-block bootstrap percentile interval for the mean of a date-ordered series."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    means = np.empty(draws)
    for b in range(draws):
        idx = (rng.choice(starts, size=k)[:, None] + np.arange(block)[None, :]).ravel()[:n]
        means[b] = x[idx].mean()
    return tuple(np.percentile(means, [2.5, 97.5]))


def main():
    exact, fits, reps = load("exact"), load("fits"), load("replicates")
    exact["bounds"] = exact["bounds"].fillna("")
    fits["bounds"] = fits["bounds"].fillna("")
    checks = {
        "sessions": int(exact.idx.nunique()), "duplicate_sessions": int(exact.idx.duplicated().sum()),
        "fit_rows": len(fits), "replicate_rows": len(reps),
        "fit_rows_expected": int(exact.idx.nunique() * 2 * len(GRIDS) * len(METHODS)),
    }
    hist = exact[exact.source == "HistoricalData"].sort_values("date")
    interior = hist[hist.bounds == ""]
    strata = {"interior": set(interior.idx), "all_historical": set(hist.idx),
              "bound": set(hist[hist.bounds != ""].idx)}
    checks.update({"historical": len(hist), "interior": len(interior), "bound_stratum": len(strata["bound"]),
                   "generic_starts_used": int(exact.generic_starts_used.sum()),
                   "max_start_disagreement_after_selection": float(exact.start_agreement.max())})
    fits = fits.merge(exact[["idx", "heldout_mae", "heldout_inside", "se_rho", "se_resid_rho", "loss"]]
                      .rename(columns={"heldout_mae": "exactfit_mae", "heldout_inside": "exactfit_inside",
                                       "se_rho": "se_rho_ex", "loss": "loss_exact"}), on="idx")
    fits["hidden"] = fits.exact_mae - fits.own_mae
    fits["mc_se_rho"] = fits.rep_sd_rho / np.sqrt(8)
    fits["z_resid_rho"] = fits.d_rho / fits.se_resid_rho

    rows = []
    for stratum, ids in strata.items():
        for pop in ("market", "twin"):
            for n in GRIDS:
                for m in METHODS:
                    g = fits[(fits.population == pop) & (fits.n == n) & (fits.method == m) & fits.idx.isin(ids)]
                    g = g.sort_values("date")
                    if g.empty:
                        continue
                    lo, hi = block_ci(g.d_rho.to_numpy())
                    rows.append(dict(
                        stratum=stratum, population=pop, n=n, method=m, sessions=len(g),
                        mean_d_rho=g.d_rho.mean(), lo95=lo, hi95=hi, median_d_rho=g.d_rho.median(),
                        negative=int((g.d_rho < 0).sum()),
                        material=int((g.z_rho.abs() > 1.96).sum()),
                        material_resid=int((g.z_resid_rho.abs() > 1.96).sum()),
                        material_beyond_mc=int(((g.d_rho.abs() - 1.96 * g.mc_se_rho) > 1.96 * g.se_rho_ex).sum()),
                        mean_abs_z=g.z_rho.abs().mean(), median_mc_se=g.mc_se_rho.median(),
                        mean_d_sigma0=g.d_sigma0.mean(), mean_d_nu=g.d_nu.mean(),
                        material_sigma0=int((g.z_sigma0.abs() > 1.96).sum()), material_nu=int((g.z_nu.abs() > 1.96).sum()),
                        own_mae=g.own_mae.mean(), exact_repriced_mae=g.exact_mae.mean(), exact_fit_mae=g.exactfit_mae.mean(),
                        hidden_mean=g.hidden.mean(), hidden_positive=int((g.hidden > 0).sum()),
                        own_below_repriced_and_material=int(((g.own_mae < g.exact_mae) & (g.z_rho.abs() > 1.96)).sum()),
                        own_inside=int(g.own_inside.clip(lower=0).sum()) if pop == "market" else np.nan,
                        repriced_inside=int(g.exact_inside.clip(lower=0).sum()) if pop == "market" else np.nan,
                        exactfit_inside=int(g.exactfit_inside.sum()) if pop == "market" else np.nan,
                        engine_bound_hits=int((g.bounds != "").sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    # Twin versus market agreement (H2), interior sessions.
    piv = fits[fits.idx.isin(strata["interior"])].pivot_table(index=["idx", "n", "method"], columns="population",
                                                               values="d_rho")
    piv["diff"] = piv["market"] - piv["twin"]
    agree = piv.groupby(["n", "method"])["diff"].agg(["mean", "std", lambda s: s.abs().max()]).rename(
        columns={"<lambda_0>": "max_abs"}).reset_index()
    agree.to_csv(OUT / "twin_market_agreement.csv", index=False)

    s = summary.query("stratum == 'interior'").set_index(["population", "n", "method"])
    hyp = {}
    tw = s.loc["twin"]
    hyp["H1_jensen_negative_at_16"] = bool(tw.loc[(16, "ce_adapted"), "mean_d_rho"] < 0)
    hyp["H1_jensen_magnitude_decreases_16_to_128"] = bool(abs(tw.loc[(128, "ce_adapted"), "mean_d_rho"]) <
                                                         abs(tw.loc[(16, "ce_adapted"), "mean_d_rho"]))
    hyp["H2_max_abs_mean_market_minus_twin"] = float(agree["mean"].abs().max())
    hyp["H2_pass_within_0.005"] = bool(agree["mean"].abs().max() <= 0.005)
    mk = s.loc["market"]
    freq = {f"{m}@{n}": float(mk.loc[(n, m), "material"] / mk.loc[(n, m), "sessions"])
            for n in (16, 32) for m in ("leftpoint", "ce_i_only")}
    hyp["H3_material_frequency_practical_engines_n_le_32"] = freq
    hyp["H3_pass_ge_10pct"] = bool(max(freq.values()) >= 0.10)
    h4 = {f"{m}@{n}": float(mk.loc[(n, m), "own_below_repriced_and_material"] / mk.loc[(n, m), "sessions"])
          for n in GRIDS for m in METHODS}
    hyp["H4_share_own_below_repriced_and_material"] = h4
    hyp["H4_pass_majority_somewhere"] = bool(max(h4.values()) > 0.5)
    (OUT / "hypotheses.json").write_text(json.dumps(dict(checks=checks, hypotheses=hyp), indent=2))
    print(json.dumps(dict(checks=checks, hypotheses=hyp), indent=2))


if __name__ == "__main__":
    main()
