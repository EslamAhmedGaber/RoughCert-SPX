"""Generate every new number and table of the manuscript from archived ER1/ER2 outputs.

Writes manuscript/tables/lead_numbers.tex (macros), manuscript/tables/tab_er*.tex and outputs/numbers_ledger.csv.
Point estimates round to nearest; counts are exact. Nothing in the manuscript's new sections is typed by hand.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import json

import numpy as np
import pandas as pd

OUT = HERE / "outputs"
TAB = HERE.parent / "manuscript" / "tables"
LEDGER = []
MACROS = []
ENG = {"leftpoint": "Left-point Euler", "ce_i_only": "\\RCCE{}", "ce_adapted": "Jensen-J ablation",
       "hybrid": "Hybrid ($\\kappa=2$)"}


def mac(name, value, source):
    MACROS.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    LEDGER.append(dict(macro=name, value=value, source=source))


def f(x, d, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else (s.replace("+", "$+$") if sign else s)


def num(x, d):
    """Plain math-mode number with proper minus sign."""
    s = f"{x:.{d}f}"
    return ("$-$" + s[1:]) if s.startswith("-") else s


def load(folder, name):
    return pd.concat([pd.read_csv(p) for p in sorted((OUT / folder).glob(f"shard*/{name}.csv"))], ignore_index=True)


def er1():
    ex, fi = load("er1", "exact"), load("er1", "fits")
    ex["bounds"] = ex.bounds.fillna(""); fi["bounds"] = fi.bounds.fillna("")
    hist = ex[ex.source == "HistoricalData"]
    inter = hist[hist.bounds == ""].set_index("idx")
    S = pd.read_csv(OUT / "er1" / "summary.csv").query("stratum == 'interior'").set_index(["population", "n", "method"])
    src = "outputs/er1/summary.csv"
    mac("ErOneHist", len(hist), "outputs/er1/shard*/exact.csv")
    mac("ErOneInterior", len(inter), "exact.csv: interior")
    mac("ErOneBound", int((hist.bounds != "").sum()), "exact.csv: bound stratum")
    mac("ErOneHeldout", f"{8 * len(inter):,}", "8 held-out quotes per interior session")
    mac("ErOneBand", num(1.96 * inter.se_rho.median(), 4), "1.96 x median se_spread(rho), exact.csv")
    names = {"leftpoint": "LP", "ce_i_only": "CE", "ce_adapted": "JJ"}
    words = {16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 128: "OneTwentyEight"}
    for m, a in names.items():
        for n, w in words.items():
            mac(f"ErOneTwin{a}{w}", f(S.loc[("twin", n, m), "mean_d_rho"], 4, sign=True), src)
            mac(f"ErOneMkt{a}{w}", f(S.loc[("market", n, m), "mean_d_rho"], 4, sign=True), src)
            share = S.loc[("market", n, m), "material"] / S.loc[("market", n, m), "sessions"] * 100
            mac(f"ErOneMat{a}{w}", f"{share:.1f}", src)
    for m, a in names.items():
        r = S.loc[("market", 16, m)]
        mac(f"ErOneOwnMAE{a}", f"{r.own_mae:.3f}", src); mac(f"ErOneRepMAE{a}", f"{r.exact_repriced_mae:.3f}", src)
        mac(f"ErOneOwnIn{a}", int(r.own_inside), src); mac(f"ErOneRepIn{a}", int(r.repriced_inside), src)
        r = S.loc[("market", 128, m)]
        mac(f"ErOneOwnMAE{a}Fine", f"{r.own_mae:.3f}", src); mac(f"ErOneRepMAE{a}Fine", f"{r.exact_repriced_mae:.3f}", src)
    mac("ErOneExactMAE", f"{inter.heldout_mae.mean():.3f}", "exact.csv heldout_mae, interior")
    mac("ErOneExactIn", int(inter.heldout_inside.sum()), "exact.csv heldout_inside, interior")
    # twin-market agreement and exploited sessions (ER1 definition)
    F = fi[fi.idx.isin(inter.index)]
    w = F.pivot_table(index=["idx", "n", "method"], columns="population", values="d_rho")
    w["diff"] = w.market - w.twin
    expl = sorted(set(w[w["diff"].abs() > 0.03].index.get_level_values(0)))
    rest = w[~w.index.get_level_values(0).isin(expl)].groupby(level=[1, 2])["diff"].agg(["mean", "std"])
    mac("ErOneExploited", len(expl), "fits.csv: |market-twin|>0.03 in any cell")
    mac("ErOneWell", len(inter) - len(expl), "interior minus exploited")
    mac("ErOneAgreeMean", f"{rest['mean'].abs().max():.4f}", "max |mean market-twin|, well-identified")
    mac("ErOneAgreeSD", f"{rest['std'].max():.3f}", "max sd market-twin, well-identified")
    mac("ErOneMaxShift", f"{F[F.population == 'market'].d_rho.abs().max():.2f}", "max |d_rho| market interior")
    lt = F[(F.population == "market") & (F.n == 16) & (F.method == "ce_i_only")].merge(
        inter[["loss"]].rename(columns={"loss": "exact_loss"}), left_on="idx", right_index=True)
    mac("ErOneLossShare", f"{100 * (lt.loss < lt.exact_loss).mean():.1f}", "share CE n16 own loss < exact min")
    summer = sum(1 for i in expl if str(inter.loc[i, "date"])[5:7] in ("07", "08", "09"))
    mac("ErOneExploitedSummer", summer, "exploited sessions dated July-September 2022")
    red = [100 * (1 - S.loc[("twin", n, "ce_i_only"), "mean_d_rho"] / S.loc[("twin", n, "leftpoint"), "mean_d_rho"])
           for n in (16, 32, 64, 128)]
    mac("ErOneCERedMin", f"{min(red):.0f}", "twin: % of left-point shift removed by CE, min over grids")
    mac("ErOneCERedMax", f"{max(red):.0f}", "twin: % of left-point shift removed by CE, max over grids")
    r4 = pd.read_csv(HERE / "round04" / "calibration" / "outputs" / "rss_fits.csv")
    r4 = r4[(r4.n == 16)].groupby("method").rho.mean()
    mac("ErOneRhoOnlyJJ", num(r4["ce_adapted"], 3), "round 04 rss_fits.csv, n=16 mean (rho-only)")
    mac("ErOneRhoOnlyEC", num(r4["ce_i_only"], 3), "round 04 rss_fits.csv, n=16 mean (rho-only)")
    ex20 = inter.loc[20]
    c16 = F[(F.idx == 20) & (F.population == "market") & (F.n == 16) & (F.method == "ce_i_only")].iloc[0]
    c128 = F[(F.idx == 20) & (F.population == "market") & (F.n == 128) & (F.method == "ce_i_only")].iloc[0]
    mac("ErOneExDate", "29~July 2022", "session 20")
    mac("ErOneExOwnLoss", f"{c16.loss:.4f}", "fits.csv idx 20 n16 CE loss")
    mac("ErOneExExactLoss", f"{ex20.loss:.2f}", "exact.csv idx 20 loss")
    mac("ErOneExFineLoss", f"{c128.loss:.2f}", "fits.csv idx 20 n128 CE loss")
    mac("ErOneExRho", num(ex20.rho, 2), "exact.csv idx 20 rho")
    mac("ErOneExRhoFine", num(c128.rho, 2), "fits.csv idx 20 n128 CE rho")
    # pre-registered extrapolation and trigger
    X = pd.read_csv(OUT / "er1" / "extrapolation.csv").set_index(["population", "method", "estimator"])
    for m, a in (("leftpoint", "LP"), ("ce_i_only", "CE")):
        mac(f"ErOneRE{a}Bias", f(X.loc[("twin", m, "RE16_32_a1"), "mean_err_rho"], 4, sign=True), "extrapolation.csv")
        mac(f"ErOneRE{a}Mat", int(X.loc[("twin", m, "RE16_32_a1"), "material"]), "extrapolation.csv")
        mac(f"ErOneRaw{a}Mat", int(X.loc[("twin", m, "raw128"), "material"]), "extrapolation.csv")
        mac(f"ErOneRE{a}MAE", f"{X.loc[('twin', m, 'RE16_32_a1'), 'mae_rho']:.4f}", "extrapolation.csv")
        mac(f"ErOneRaw{a}MAE", f"{X.loc[('twin', m, 'raw128'), 'mae_rho']:.4f}", "extrapolation.csv")
    TR = pd.read_csv(OUT / "er1" / "refinement_trigger.csv").set_index(["population", "method", "n"])
    for m, a in (("leftpoint", "LP"), ("ce_i_only", "CE")):
        mac(f"ErOneTrigSens{a}", f"{TR.loc[('market', m, 16), 'sensitivity']:.2f}", "refinement_trigger.csv")
    # verification of the exact reference
    RF = pd.concat([pd.read_csv(p) for p in sorted((OUT / "er1_verify").glob("ref_shard*.csv"))])
    mac("ErOneRefDiffPts", f"{RF.max_price_diff_pts.max():.4f}", "er1_verify/ref_shard*.csv")
    RFi = RF[RF.idx.isin(inter.index)]
    mac("ErOneRefRhoMax", f"{RFi.d_rho.abs().max() * 1e5:.1f}", "er1_verify ref: max |d_rho| x 1e5")
    br = json.loads((OUT / "er1" / "branch_check.json").read_text())
    mac("ErOneBranchN", f"{br['parameter_vectors']:,}", "branch_check.json")
    mac("ErOneBranchMin", f"{br['min_eigenvalue']:.5f}", "branch_check.json")
    # table: shifts by engine and grid
    rows = []
    for m in ("leftpoint", "ce_i_only", "ce_adapted"):
        cells = []
        for n in (16, 32, 64, 128):
            t, k = S.loc[("twin", n, m)], S.loc[("market", n, m)]
            cells.append(f"{num(t.mean_d_rho, 4)} & {num(k.mean_d_rho, 4)} & {100 * k.material / k.sessions:.0f}")
        rows.append(ENG[m] + " & " + " & ".join(cells) + r" \\")
    tex = [r"\begin{tabular}{@{}l" + "rrr" * 4 + r"@{}}", r"\toprule",
           r" & \multicolumn{3}{c}{16 steps} & \multicolumn{3}{c}{32 steps} & \multicolumn{3}{c}{64 steps} & \multicolumn{3}{c}{128 steps} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(l){11-13}",
           r"Engine" + r" & Twin & Market & \%" * 4 + r" \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_er1_shifts.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")


def reference_numerics():
    """Operator-order convergence (stored study) and the archived E1 targets, recomputed."""
    import rss_exact as RX
    from scipy.optimize import minimize_scalar
    Ms = [48, 64, 96, 128, 192, 256, 384, 512]
    P = np.load(OUT / "conv_study.npy")            # prices at T=0.0811, (0.22, 0.6, -0.8), 9 strikes
    conv = dict(zip(Ms, P))
    p = 1 - 2 * 0.10
    rich = lambda a, b: conv[b] + (conv[b] - conv[a]) / ((b / a) ** p - 1)
    best = rich(256, 512)
    rate = np.log2(np.abs(conv[128] - conv[256]) / np.abs(conv[256] - conv[512]))
    mac("RefRateMedian", f"{np.median(rate):.2f}", "conv_study.npy: local rate (128,256,512), median over strikes")
    mac("RefRichAgree", f"{np.abs(rich(64, 128) - best).max() * 1e7:.1f}", "|R(64,128)-R(256,512)| x 1e7")
    mac("RefRawFiveTwelve", f"{np.abs(conv[512] - best).max() * 1e6:.1f}", "|P_512 - R(256,512)| x 1e6")
    mac("RefRawNinetySix", f"{np.abs(conv[96] - best).max() * 1e5:.1f}", "|P_96 - R(256,512)| x 1e5")
    arch = json.loads((HERE.parent
                       / "results/e1_exact_laws.json").read_text())["rough_stein_stein_H010_exact"]
    K7 = np.array(arch["strikes"]); a = np.array(arch["prices"])
    ex = RX.calls(K7, .5, .2, .25, -.7)
    mac("RefArchErr", f"{np.abs(a - ex).max() * 1e5:.2f}", "|archived M192 - R(64,128)| x 1e5, E1 cell")
    tr = np.array([0, 2, 4, 6])
    r = minimize_scalar(lambda x: float(np.sum((RX.calls(K7[tr], .5, .2, .25, x) - a[tr]) ** 2)),
                        bounds=(-.75, -.65), method="bounded", options={"xatol": 1e-6}).x
    mac("RefArchRho", num(r, 5), "rho fitted by exact pricer to archived training targets")
    sc = max(np.abs(RX.calls_order(K7[[1, 3, 5]], .5, .2, .25, x, 96) - RX.calls(K7[[1, 3, 5]], .5, .2, .25, x)).max()
             for x in (-.766, -.696, -.665))
    mac("RefScoreErr", f"{sc * 1e5:.1f}", "order-96 scoring surface minus exact x 1e5")
    V4 = pd.read_csv(OUT / "v4_engine_convergence_s64.csv").set_index(["n", "method"])
    mac("VFourLPFine", f"{V4.loc[(512, 'leftpoint'), 'max_abs_err_pts']:.3f}", "v4_engine_convergence_s64.csv")
    mac("VFourCEFine", f"{V4.loc[(512, 'ce_i_only'), 'max_abs_err_pts']:.3f}", "v4_engine_convergence_s64.csv")
    mac("VFourJJFine", f"{V4.loc[(512, 'ce_adapted'), 'max_abs_err_pts']:.3f}", "v4_engine_convergence_s64.csv")
    mac("VFourZMax", f"{max(V4.loc[(512, 'leftpoint'), 'max_abs_z'], V4.loc[(512, 'ce_i_only'), 'max_abs_z']):.1f}",
        "v4: max |z| left-point and CE at n=512")
    mac("VFourJJZ", f"{V4.loc[(512, 'ce_adapted'), 'max_abs_z']:.1f}", "v4: Jensen-J |z| at n=512")
    SS = pd.read_csv(OUT / "strike_splits_rescored_summary.csv").set_index(["steps", "population", "scoring"])
    for st, w in ((16, "Sixteen"), (128, "OneTwentyEight")):
        rr = SS.loc[(st, "all", "fourier_mae_exact")]
        mac(f"SplitRev{w}", f"{int(rr.reversal)}/{int(rr.splits)}", "strike_splits_rescored_summary.csv")
        mac(f"SplitPairs{w}", f"{int(rr.pair_reversals)}/{int(rr.pairs)}", "strike_splits_rescored_summary.csv")
        mac(f"SplitDiff{w}", f"{rr.mean_diff:.6f}", "strike_splits_rescored_summary.csv")
        mac(f"SplitHalf{w}", f"{rr.half95:.6f}", "strike_splits_rescored_summary.csv")


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    er1()
    reference_numerics()
    if (OUT / "er2" / "hypotheses.json").exists():
        import build_lead_numbers_er2 as B2
        B2.er2(mac, f, num, ENG, TAB, OUT)
    (TAB / "lead_numbers.tex").write_text("% Generated by build_lead_numbers.py; do not edit.\n" + "\n".join(MACROS) + "\n",
                                          encoding="utf-8")
    pd.DataFrame(LEDGER).to_csv(OUT / "numbers_ledger.csv", index=False)
    print(len(MACROS), "macros")


if __name__ == "__main__":
    main()
