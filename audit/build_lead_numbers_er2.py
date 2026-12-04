"""ER2 (rough Bergomi), ER3 (no-reference diagnostic) and supplementary ER1 strata: macros and tables.

Called by build_lead_numbers.py as er2(mac, f, num, ENG, TAB, OUT) once outputs/er2/hypotheses.json exists, so every
number of the manuscript is written to one macro file and one ledger. Point estimates round to nearest; counts are exact.
"""
import json

import numpy as np
import pandas as pd

NAMES = {"leftpoint": "LP", "ce_i_only": "CE", "ce_adapted": "JJ", "hybrid": "HY"}
WORDS = {16: "Sixteen", 32: "ThirtyTwo", 64: "SixtyFour", 128: "OneTwentyEight"}
GRIDS2 = (16, 32, 64)


def _load(OUT, folder, name):
    return pd.concat([pd.read_csv(p) for p in sorted((OUT / folder).glob(f"shard*/{name}.csv"))], ignore_index=True)


def _table(TAB, name, colspec, head, rows):
    tex = [r"\begin{tabular}{" + colspec + "}", r"\toprule"] + head + [r"\midrule"] + rows + [r"\bottomrule",
                                                                                         r"\end{tabular}"]
    (TAB / name).write_text("\n".join(tex) + "\n", encoding="utf-8")


def er2(mac, f, num, ENG, TAB, OUT):
    O = OUT / "er2"
    H = json.loads((O / "hypotheses.json").read_text())
    c, hy, e3 = H["checks"], H["hypotheses"], H["er3"]
    S = pd.read_csv(O / "summary.csv").set_index(["population", "n", "method"])
    ref = _load(OUT, "er2", "reference"); ref["bounds"] = ref.bounds.fillna("")
    fits = _load(OUT, "er2", "fits"); fits["bounds"] = fits.bounds.fillna("")
    hist = ref[ref.source == "HistoricalData"]
    inter = hist[hist.bounds == ""].set_index("idx")
    hs, ss = "outputs/er2/hypotheses.json", "outputs/er2/summary.csv"
    mac("ErTwoSessions", c["sessions"], hs)
    mac("ErTwoHist", c["historical"], hs)
    mac("ErTwoInterior", c["interior"], hs)
    mac("ErTwoBound", c["bound_stratum"], hs)
    mac("ErTwoHeldout", f"{8 * c['interior']:,}", "8 held-out quotes per interior session")
    mac("ErTwoBand", num(c["median_1p96_se_ref"], 4), hs)
    mac("ErTwoRefMed", num(c["reference_median_abs_rho256_minus_rho128"], 4), hs)
    mac("ErTwoRefMax", num(c["reference_max_abs_rho256_minus_rho128"], 4), hs)
    mac("ErTwoRefShare", f"{100 * c['reference_median_abs_rho256_minus_rho128'] / c['median_1p96_se_ref']:.0f}",
        "median |rho256-rho128| as % of median 1.96 se_ref")
    mac("ErTwoGenericStarts", c["generic_starts_used"], hs)
    p5 = O / "reference_512_check.csv"
    if p5.exists():
        R5 = pd.read_csv(p5)
        d5, d1 = (R5.rho_512 - R5.rho_256).abs(), (R5.rho_256 - R5.rho_128).abs()
        mac("ErTwoFiveTwelveN", len(R5), "reference_512_check.csv")
        mac("ErTwoFiveTwelveMax", num(d5.max(), 4), "max |rho512-rho256|")
        mac("ErTwoFiveTwelveMed", num(d5.median(), 4), "median |rho512-rho256|")
        mac("ErTwoFiveTwelveRatio", f"{(d5 / R5.se_ref).max():.2f}", "max |rho512-rho256| / se_ref")
        mac("ErTwoOneTwentyEightMedSub", num(d1.median(), 4), "median |rho256-rho128| on the 512 sessions")
        onb = (R5.rho_256 <= -0.99 + 1e-6) | (R5.rho_512 <= -0.99 + 1e-6)
        mac("ErTwoFiveTwelveBound", int(onb.sum()), "512-check sessions with a fit on the correlation bound")
        mac("ErTwoFiveTwelveMaxInt", num(d5[~onb].max(), 4), "max |rho512-rho256| on 512-check sessions off the bound")
    for m, a in NAMES.items():
        for n in GRIDS2:
            w = WORDS[n]
            mac(f"ErTwoTwin{a}{w}", f(S.loc[("twin", n, m), "mean_d_rho"], 4, sign=True), ss)
            mac(f"ErTwoMkt{a}{w}", f(S.loc[("market", n, m), "mean_d_rho"], 4, sign=True), ss)
            r = S.loc[("market", n, m)]
            mac(f"ErTwoMat{a}{w}", f"{100 * r.material / r.sessions:.1f}", ss)
        r = S.loc[("market", 16, m)]
        mac(f"ErTwoOwnMAE{a}", f"{r.own_mae:.3f}", ss); mac(f"ErTwoRepMAE{a}", f"{r.ref_repriced_mae:.3f}", ss)
        mac(f"ErTwoOwnIn{a}", int(r.own_inside), ss); mac(f"ErTwoRepIn{a}", int(r.ref_inside), ss)
        mac(f"ErTwoBlind{a}", f"{100 * r.own_below_and_material / r.sessions:.0f}", ss)
    for base, a in (("hybrid", "HY"), ("leftpoint", "LP")):
        red = [100 * (1 - abs(S.loc[("twin", n, "ce_i_only"), "mean_d_rho"]) / abs(S.loc[("twin", n, base), "mean_d_rho"]))
               for n in GRIDS2]
        mac(f"ErTwoCERed{a}Min", f"{min(red):.0f}", "summary.csv twin: 1 - |CE|/|base| over grids")
        mac(f"ErTwoCERed{a}Max", f"{max(red):.0f}", "summary.csv twin: 1 - |CE|/|base| over grids")
    bnd = hist[hist.bounds != ""].set_index("idx")
    gb = fits[fits.idx.isin(bnd.index) & (fits.population == "market") & (fits.n == 16) & (fits.method == "leftpoint")]
    mac("ErTwoBdN", len(bnd), "reference.csv: historical sessions with reference fit on a bound")
    mac("ErTwoBdOwnMAELP", f"{gb.own_mae.mean():.3f}", "fits.csv bound stratum, LP n=16 market own_mae")
    mac("ErTwoBdRepMAELP", f"{gb.ref_mae.mean():.3f}", "fits.csv bound stratum, LP n=16 market ref_mae")
    mac("ErTwoBdRefMAE", f"{bnd.heldout_mae.mean():.3f}", "reference.csv bound stratum heldout_mae")
    mac("ErTwoRefMAE", f"{inter.heldout_mae.mean():.3f}", "reference.csv heldout_mae, interior")
    mac("ErTwoRefIn", int(inter.heldout_inside.sum()), "reference.csv heldout_inside, interior")
    F = fits[fits.idx.isin(inter.index) & (fits.population == "market")]
    mac("ErTwoMaxShift", f"{F.d_rho.abs().max():.2f}", "fits.csv market interior: max |d_rho|")
    for m, a in (("ce_i_only", "CE"), ("hybrid", "HY"), ("leftpoint", "LP")):
        g = F[(F.n == 16) & (F.method == m)].set_index("idx")
        mac(f"ErTwoLossShare{a}", f"{100 * (g.loss < inter.loss.reindex(g.index)).mean():.0f}",
            "fits.csv: engine n=16 training loss below reference loss")
    r4 = hy["R4"]
    mac("ErTwoExploited", len(r4["exploited_er2"]), hs)
    mac("ErTwoOverlap", r4["overlap"], hs)
    mac("ErTwoEROneIn", r4["er1_in_subsample"], hs)
    p_h = r4["hypergeom_p"]
    mac("ErTwoHypP", "--" if not np.isfinite(p_h) else (f"{p_h:.3f}" if p_h >= 0.001 else r"<0.001"), hs)
    mac("ErTwoAgreeMax", f"{r4['rest_max_abs_mean_diff']:.4f}", hs)
    ex2 = [i for i in r4["exploited_er2"] if i in inter.index]
    mac("ErTwoExplRhoLo", num(inter.loc[ex2, "rho"].min(), 2), "reference rho on R4 exploited sessions (most negative)")
    mac("ErTwoExplRhoHi", num(inter.loc[ex2, "rho"].max(), 2), "reference rho on R4 exploited sessions (least negative)")
    mac("ErTwoOtherRhoMed", num(inter.drop(ex2).rho.median(), 2), "median reference rho on the other interior sessions")
    Dg = pd.read_csv(O / "diagnostic.csv")
    sec = Dg[(Dg.rate == 1.0) & (Dg.n == 32) & Dg.method.isin(["leftpoint", "ce_i_only", "hybrid"])]
    mac("ErThreeSecMin", f"{min(sec.sensitivity.min(), sec.specificity.min()):.2f}", "diagnostic.csv n=32: min sens/spec")
    alt = Dg[(Dg.rate == 0.8) & (Dg.n == 16)].set_index("method")
    mac("ErThreeAltSensCE", f"{alt.loc['ce_i_only', 'sensitivity']:.2f}", "diagnostic.csv a=0.8, n=16")
    mac("ErThreeAltSpecHY", f"{alt.loc['hybrid', 'specificity']:.2f}", "diagnostic.csv a=0.8, n=16")
    Mk = fits[(fits.population == "market") & fits.idx.isin(inter.index)]
    wq = Mk.pivot_table(index=["idx", "method"], columns="n", values="rho")
    sq = Mk.pivot_table(index=["idx", "method"], columns="n", values="se_own_rho")
    dq = Mk.pivot_table(index=["idx", "method"], columns="n", values="d_rho")
    flag = 2 * (wq[16] - wq[32]).abs() > 1.96 * sq[32]
    matq = dq[16].abs() > 1.96 * inter.se_rho.reindex(wq.index.get_level_values(0)).to_numpy()
    fp_hy = [i for (i, m) in wq.index[(flag & ~matq).to_numpy()] if m == "hybrid"]
    mac("ErThreeFPHYSteep", sum(i in ex2 for i in fp_hy), "hybrid false alarms (n=16) on R4 exploited sessions")
    for m, a in NAMES.items():
        p = e3["primary"][m]
        mac(f"ErThreeSens{a}", f"{p['sensitivity']:.2f}", hs); mac(f"ErThreeSpec{a}", f"{p['specificity']:.2f}", hs)
        mac(f"ErThreeTP{a}", p["tp"], hs); mac(f"ErThreeMatN{a}", p["tp"] + p["fn"], hs)
        mac(f"ErThreeFP{a}", p["fp"], hs); mac(f"ErThreeNonN{a}", p["fp"] + p["tn"], hs)
    q = e3["se_own_over_se_ref_n32_quantiles"]
    mac("ErThreeSeRatioLo", f"{q[0]:.2f}", hs); mac("ErThreeSeRatioMed", f"{q[2]:.2f}", hs)
    mac("ErThreeSeRatioHi", f"{q[4]:.2f}", hs)
    X = pd.read_csv(O / "extrapolation.csv").set_index(["method", "estimator"])
    for m, a in NAMES.items():
        for est, tag in (("raw32", "RawThirtyTwo"), ("raw64", "RawSixtyFour"), ("RE16_32", "RE")):
            mac(f"ErTwo{tag}{a}MAE", f"{X.loc[(m, est), 'mae']:.4f}", "outputs/er2/extrapolation.csv")
            mac(f"ErTwo{tag}{a}Bias", f(X.loc[(m, est), "mean_err"], 4, sign=True), "outputs/er2/extrapolation.csv")
            mac(f"ErTwo{tag}{a}Mat", int(X.loc[(m, est), "material"]), "outputs/er2/extrapolation.csv")
    # main table: shifts by engine and grid
    rows = []
    for m in NAMES:
        cells = []
        for n in GRIDS2:
            t, k = S.loc[("twin", n, m)], S.loc[("market", n, m)]
            cells.append(f"{num(t.mean_d_rho, 4)} & {num(k.mean_d_rho, 4)} & {100 * k.material / k.sessions:.0f}")
        rows.append(ENG[m] + " & " + " & ".join(cells) + r" \\")
    _table(TAB, "tab_er2_shifts.tex", "@{}l" + "rrr" * 3 + "@{}",
           [r" & \multicolumn{3}{c}{16 steps} & \multicolumn{3}{c}{32 steps} & \multicolumn{3}{c}{64 steps} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}",
            "Engine" + r" & Twin & Market & \%" * 3 + r" \\"], rows)
    # material counts with and without the fit's own simulation error (1.96 replicate standard errors discounted)
    S1 = pd.read_csv(OUT / "er1" / "summary.csv").query("stratum == 'interior'").set_index(["population", "n", "method"])
    for tag, Sx, ms in (("One", S1, ("leftpoint", "ce_i_only")), ("Two", S, ("leftpoint", "hybrid", "ce_i_only"))):
        for m in ms:
            r_ = Sx.loc[("market", 16, m)]
            mac(f"Er{tag}MatCount{NAMES[m]}", int(r_.material), "summary.csv market n=16 material count")
            mac(f"Er{tag}BeyondMC{NAMES[m]}", int(r_.material_beyond_mc), "summary.csv market n=16 material beyond MC")
    Fq = fits[(fits.population == "market") & fits.idx.isin(inter.index)].copy()
    Fq["below"] = Fq.loss.to_numpy() < inter.loss.reindex(Fq.idx).to_numpy()
    ex_q = Fq.idx.isin([i for i in r4["exploited_er2"] if i in inter.index])
    mac("ErTwoBelowSteep", f"{100 * Fq[ex_q].below.mean():.0f}", "fits.csv: engine fits with loss below reference, steep-smile")
    mac("ErTwoBelowOther", f"{100 * Fq[~ex_q].below.mean():.0f}", "fits.csv: engine fits with loss below reference, other sessions")
    reference_robustness(mac, f, num, inter, fits)
    _diag_table(mac, f, num, ENG, TAB, OUT)
    supp_er1(mac, f, num, ENG, TAB, OUT)
    supp_cboe(mac, f, num, ENG, TAB, OUT, ref, fits)
    er1_re_noise(mac, OUT)
    worked_example(mac, inter, fits)


def worked_example(mac, inter, fits):
    """Worked example of the refinement rule (Section 10): among the hybrid-scheme fits at 16 steps that the rule
    flags and the reference confirms as material (interior rough Bergomi sessions), the one with the median ratio of
    statistic to threshold. Correlations print to three decimals and standard errors to four, and every printed
    product or difference recomputes from the printed operands (asserted)."""
    Mk = fits[(fits.population == "market") & (fits.method == "hybrid") & fits.idx.isin(inter.index)]
    W = Mk.pivot_table(index="idx", columns="n", values="rho")
    Se = Mk.pivot_table(index="idx", columns="n", values="se_own_rho")
    T = pd.DataFrame({"r16": W[16], "r32": W[32], "se": Se[32]})
    T["stat"] = 2 * (T.r16 - T.r32).abs(); T["thr"] = 1.96 * T.se
    T["ref"] = inter.rho.reindex(T.index); T["se_ref"] = inter.se_rho.reindex(T.index)
    T["dev"] = (T.r16 - T.ref).abs(); T["mthr"] = 1.96 * T.se_ref
    tp = T[(T.stat > T.thr) & (T.dev > T.mthr)].assign(ratio=lambda d: d.stat / d.thr).sort_values("ratio")
    i = int(tp.index[len(tp) // 2]); e = tp.loc[i]
    p3, p4 = (lambda x: f"{x:.3f}"), (lambda x: f"{x:.4f}")
    r16, r32, ref, se, se_ref = (round(float(e.r16), 3), round(float(e.r32), 3), round(float(e.ref), 3),
                                 round(float(e.se), 4), round(float(e.se_ref), 4))
    assert p3(2 * abs(r16 - r32)) == p3(e.stat) and p4(1.96 * se) == p4(e.thr), "statistic not hand-checkable"
    assert p3(abs(r16 - ref)) == p3(e.dev) and p4(1.96 * se_ref) == p4(e.mthr), "shift not hand-checkable"
    d = pd.Timestamp(inter.loc[i, "date"])
    src = f"fits.csv/reference.csv session {i}, hybrid, median detected fit"
    mac("ErThreeExDate", f"{d.day}~{d.strftime('%B')} {d.year}", src)
    mac("ErThreeExRhoSixteen", p3(e.r16), src)
    mac("ErThreeExRhoThirtyTwo", p3(e.r32), src)
    mac("ErThreeExSeOwn", p4(e.se), src)
    mac("ErThreeExStat", p3(e.stat), src)
    mac("ErThreeExThr", p4(e.thr), src)
    mac("ErThreeExRhoRef", p3(e.ref), src)
    mac("ErThreeExSeRef", p4(e.se_ref), src)
    mac("ErThreeExShift", p3(e.dev), src)
    mac("ErThreeExMatThr", p4(e.mthr), src)


def er1_re_noise(mac, OUT):
    """Approved exploratory analysis: replicate noise of the raw 32-step fit and of 2 rho_32 - rho_16 (twins, interior),
    from the eight independent single-bank replicate fits per session."""
    ex, R = _load(OUT, "er1", "exact"), _load(OUT, "er1", "replicates")
    ex["bounds"] = ex.bounds.fillna("")
    inter = ex[(ex.source == "HistoricalData") & (ex.bounds == "")].idx
    R = R[R.idx.isin(inter) & (R.population == "twin")]
    for m, a in (("leftpoint", "LP"), ("ce_i_only", "CE")):
        w = R[R.method == m].pivot_table(index=["idx", "rep"], columns="n", values="rho")
        sd_raw = w[32].groupby(level=0).std(ddof=1).median()
        sd_re = (2 * w[32] - w[16]).groupby(level=0).std(ddof=1).median()
        src = "er1 replicates.csv (twin, interior): median per-session SD over 8 single-bank fits"
        mac(f"ErOneRepSDRaw{a}", f"{sd_raw:.4f}", src)
        mac(f"ErOneRepSDRE{a}", f"{sd_re:.4f}", src)
        mac(f"ErOneRepSDRatio{a}", f"{sd_re / sd_raw:.1f}", src)


def reference_robustness(mac, f, num, inter, fits):
    """Post-hoc (not pre-registered): residual grid error of the 256-step reference and market shifts re-referenced
    to the first-order extrapolation 2 rho_256 - rho_128. Twin shifts need no correction (their truth is the reference
    engine itself)."""
    # sessions whose 128-step refit sits on a parameter bound cannot be extrapolated in the grid; they are excluded
    # from the post-hoc statistics below (the pre-registered median in hypotheses.json uses every session)
    ok = (inter.rho_128 > -0.99 + 1e-6) & (inter.rho_128 < -1e-6)
    mac("ErTwoRefBoundExcl", int((~ok).sum()), "reference.csv: interior sessions whose n=128 refit is on a bound")
    mac("ErTwoRefUsed", int(ok.sum()), "reference.csv: interior sessions used post hoc")
    d = (inter.rho - inter.rho_128)[ok]
    src = "reference.csv: rho - rho_128 (interior, 128-step refit off the bounds), post-hoc"
    mac("ErTwoRefMeanDiff", f(d.mean(), 4, sign=True), src)
    mac("ErTwoRefT", f"{d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):.1f}", src)
    mac("ErTwoRefPos", int((d > 0).sum()), src)
    inter = inter[ok]
    g = fits[(fits.population == "market") & (fits.method == "ce_i_only") & (fits.n == 64) & fits.idx.isin(inter.index)]
    noise = 0.6745 * np.sqrt(2.0) * g.rep_sd_rho.median() / np.sqrt(8.0)
    mac("ErTwoRefNoise", num(noise, 4), "median |d| expected from two independent 32,768-path fits (normal)")
    rr = (2 * inter.rho - inter.rho_128)
    F = fits[(fits.population == "market") & fits.idx.isin(inter.index)].copy()
    F["d_rr"] = F.rho.to_numpy() - rr.reindex(F.idx).to_numpy()
    F["band"] = 1.96 * inter.se_rho.reindex(F.idx).to_numpy()
    for m, a in NAMES.items():
        for n in GRIDS2:
            k = F[(F.method == m) & (F.n == n)]
            mac(f"ErTwoMktRR{a}{WORDS[n]}", f(k.d_rr.mean(), 4, sign=True), "market shift vs 2 rho_256 - rho_128")
            mac(f"ErTwoMatRR{a}{WORDS[n]}", f"{100 * (k.d_rr.abs() > k.band).mean():.1f}",
                "material share vs 2 rho_256 - rho_128 (sessions with 128-step refit off the bounds)")
            mac(f"ErTwoMatOK{a}{WORDS[n]}", f"{100 * (k.d_rho.abs() > k.band).mean():.1f}",
                "material share vs rho_256 on the same sessions")


def _posthoc_rss(OUT):
    """Design-stage (post-hoc) rule on rough Stein--Stein: 2|rho_n - rho_2n| > 1.96 se_ref (exact-fit spread se)."""
    ex, fi = _load(OUT, "er1", "exact"), _load(OUT, "er1", "fits")
    ex["bounds"] = ex.bounds.fillna("")
    inter = ex[(ex.source == "HistoricalData") & (ex.bounds == "")].set_index("idx")
    Mk = fi[(fi.population == "market") & fi.idx.isin(inter.index)]
    wide = Mk.pivot_table(index=["idx", "method"], columns="n", values="rho")
    dref = Mk.pivot_table(index=["idx", "method"], columns="n", values="d_rho")
    se = inter.se_rho.reindex(wide.index.get_level_values(0)).to_numpy()
    out = {}
    for n0, n1 in ((16, 32), (32, 64)):
        flag = 2.0 * (wide[n0] - wide[n1]).abs().to_numpy() > 1.96 * se
        mat = dref[n0].abs().to_numpy() > 1.96 * se
        for m in ("leftpoint", "ce_i_only", "ce_adapted"):
            k = wide.index.get_level_values(1) == m
            tp, fn = int((flag & mat)[k].sum()), int((~flag & mat)[k].sum())
            fp, tn = int((flag & ~mat)[k].sum()), int((~flag & ~mat)[k].sum())
            out[(m, n0)] = (tp, fn, fp, tn)
    return out


def _diag_table(mac, f, num, ENG, TAB, OUT):
    D = pd.read_csv(OUT / "er2" / "diagnostic.csv")
    P = _posthoc_rss(OUT)
    for m, a in (("leftpoint", "LP"), ("ce_i_only", "CE")):
        tp, fn, fp, tn = P[(m, 16)]
        mac(f"ErOneTrigScaledSens{a}", f"{tp / (tp + fn):.2f}", "er1 fits: post-hoc scaled trigger (se_ref)")
        mac(f"ErOneTrigScaledSpec{a}", f"{tn / (tn + fp):.2f}", "er1 fits: post-hoc scaled trigger (se_ref)")
    rows = []
    for m in NAMES:
        cells = []
        for n0 in (16, 32):
            if m in ("leftpoint", "ce_i_only", "ce_adapted"):
                tp, fn, fp, tn = P[(m, n0)]
                cells.append(f"{tp}/{tp + fn} & {tn}/{tn + fp}")
            else:
                cells.append("-- & --")
            r = D[(D.rate == 1.0) & (D.n == n0) & (D.method == m)].iloc[0]
            cells.append(f"{int(r.tp)}/{int(r.tp + r.fn)} & {int(r.tn)}/{int(r.tn + r.fp)}")
        rows.append(ENG[m] + " & " + " & ".join(cells) + r" \\")
    _table(TAB, "tab_er3_diag.tex", "@{}l" + "rr" * 4 + "@{}",
           [r" & \multicolumn{4}{c}{$n=16$ against $2n=32$} & \multicolumn{4}{c}{$n=32$ against $2n=64$} \\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
            r" & \multicolumn{2}{c}{rSS (design)} & \multicolumn{2}{c}{rB (test)} & \multicolumn{2}{c}{rSS (design)}"
            r" & \multicolumn{2}{c}{rB (test)} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
            r"Engine & Sens. & Spec. & Sens. & Spec. & Sens. & Spec. & Sens. & Spec. \\"], rows)


def supp_er1(mac, f, num, ENG, TAB, OUT):
    """Bound stratum of ER1 (exact fit at rho = -0.99): parameters other than rho absorb the error."""
    S = pd.read_csv(OUT / "er1" / "summary.csv").query("stratum == 'bound'").set_index(["population", "n", "method"])
    src = "outputs/er1/summary.csv (bound)"
    r = S.loc[("market", 16, "leftpoint")]
    mac("ErOneBdN", int(r.sessions), src)
    mac("ErOneBdOwnMAE", f"{r.own_mae:.3f}", src); mac("ErOneBdRepMAE", f"{r.exact_repriced_mae:.3f}", src)
    mac("ErOneBdExactMAE", f"{r.exact_fit_mae:.3f}", src)
    mac("ErOneBdHits", int(S.loc[("market", 32, "leftpoint")].engine_bound_hits), src)
    rows = []
    for m in ("leftpoint", "ce_i_only", "ce_adapted"):
        for n in (16, 32, 64, 128):
            k = S.loc[("market", n, m)]
            rows.append(f"{ENG[m] if n == 16 else ''} & {n} & {num(k.mean_d_sigma0, 4)} & {num(k.mean_d_nu, 4)} & "
                        f"{int(k.material_sigma0)} & {int(k.material_nu)} & {int(k.engine_bound_hits)} & "
                        f"{k.own_mae:.3f} & {k.exact_repriced_mae:.3f}" + r" \\")
    _table(TAB, "tab_s_er1_bound.tex", "@{}lrrrrrrrr@{}",
           [r"Engine & $n$ & $\Delta\sigma_0$ & $\Delta\nu$ & \multicolumn{2}{c}{Material} & On bound & "
            r"\multicolumn{2}{c}{Held-out MAE} \\", r"\cmidrule(lr){5-6}\cmidrule(l){8-9}",
            r" & & & & $\sigma_0$ & $\nu$ & & Own & Exact \\"], rows)


def supp_cboe(mac, f, num, ENG, TAB, OUT, ref2, fits2):
    """The separate Cboe session (25 August 2023) in both models."""
    ex, fi = _load(OUT, "er1", "exact"), _load(OUT, "er1", "fits")
    e1 = ex[ex.source == "Cboe"].iloc[0]
    g1 = fi[(fi.source == "Cboe") & (fi.population == "market")].set_index(["n", "method"])
    e2 = ref2[ref2.source == "Cboe"].iloc[0]
    g2 = fits2[(fits2.source == "Cboe") & (fits2.population == "market")].set_index(["n", "method"])
    src = "er1/er2 Cboe rows"
    mac("ErOneCboeLoss", f"{e1.loss:.2f}", src); mac("ErOneCboeLPLoss", f"{g1.loc[(16, 'leftpoint'), 'loss']:.2f}", src)
    mac("ErOneCboeSigma", f"{e1.sigma0:.4f}", src); mac("ErOneCboeLPSigma", f"{g1.loc[(16, 'leftpoint'), 'sigma0']:.4f}", src)
    mac("ErOneCboeNu", f"{e1.nu:.4f}", src); mac("ErOneCboeLPNu", f"{g1.loc[(16, 'leftpoint'), 'nu']:.4f}", src)
    mac("ErOneCboeExactMAE", f"{e1.heldout_mae:.3f}", src)
    mac("ErOneCboeOwnMAE", f"{g1.loc[(16, 'leftpoint'), 'own_mae']:.3f}", src)
    mac("ErOneCboeRepMAE", f"{g1.loc[(16, 'leftpoint'), 'exact_mae']:.3f}", src)
    mac("ErTwoCboeRho", num(e2.rho, 3), src); mac("ErTwoCboeLoss", f"{e2.loss:.2f}", src)
    rows = [r"\multicolumn{8}{@{}l}{\emph{(a) Rough Stein--Stein}: $(\theta_1,\theta_2)=(\sigma_0,\nu)$} \\",
            f"Exact & -- & {e1.sigma0:.4f} & {e1.nu:.4f} & {num(e1.rho, 3)} & {e1.loss:.2f} & -- & {e1.heldout_mae:.3f}" + r" \\"]
    for m in ("leftpoint", "ce_i_only", "ce_adapted"):
        for n in (16, 128):
            k = g1.loc[(n, m)]
            rows.append(f"{ENG[m] if n == 16 else ''} & {n} & {k.sigma0:.4f} & {k.nu:.4f} & {num(k.rho, 3)} & "
                        f"{k.loss:.2f} & {k.own_mae:.3f} & {k.exact_mae:.3f}" + r" \\")
    rows += [r"\midrule", r"\multicolumn{8}{@{}l}{\emph{(b) Rough Bergomi}: $(\theta_1,\theta_2)=(\xi_0,\eta)$} \\",
             f"Reference & 256 & {e2.xi0:.4f} & {e2.eta:.3f} & {num(e2.rho, 3)} & {e2.loss:.2f} & -- & {e2.heldout_mae:.3f}" + r" \\"]
    for m in ("leftpoint", "ce_i_only", "ce_adapted", "hybrid"):
        for n in (16, 64):
            k = g2.loc[(n, m)]
            rows.append(f"{ENG[m] if n == 16 else ''} & {n} & {k.xi0:.4f} & {k.eta:.3f} & {num(k.rho, 3)} & "
                        f"{k.loss:.2f} & {k.own_mae:.3f} & {k.ref_mae:.3f}" + r" \\")
    _table(TAB, "tab_s_cboe.tex", "@{}lrrrrrrr@{}",
           [r"Engine & $n$ & $\theta_1$ & $\theta_2$ & $\rho$ & Loss & \multicolumn{2}{c}{Held-out MAE} \\",
            r"\cmidrule(l){7-8}", r" & & & & & & Own & Ref. \\"], rows)
