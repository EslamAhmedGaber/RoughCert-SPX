"""Figures for the rough Bergomi audit (ER2) and the no-reference diagnostic (ER3).

make(OUT, FIG) reads OUT/er1 and OUT/er2 and writes FIG/fig_er2_audit.{pdf,png} (Figure 9) and
FIG/fig_er3_diagnostic.{pdf,png} (Figure 10); plot settings in plot_style.py.
Usage: python -B audit/make_figures_audit.py
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_style

COL = {"leftpoint": "#D55E00", "ce_i_only": "#0072B2", "ce_adapted": "#CC79A7", "hybrid": "#009E73"}
LAB = {"leftpoint": "Left-point Euler", "ce_i_only": "RoughCert-CE", "ce_adapted": "Jensen-J ablation",
       "hybrid": "Hybrid scheme"}
NS = [16, 32, 64]
STEEP = "#E69F00"


def _style():
    plot_style.apply()


def _letter(ax, s):
    plot_style.panel_letter(ax, s)


def _load(OUT, folder, name):
    return pd.concat([pd.read_csv(p) for p in sorted((Path(OUT) / folder).glob(f"shard*/{name}.csv"))],
                     ignore_index=True)


def _grid_axis(ax):
    ax.set_xscale("log", base=2); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
    ax.set_xlim(NS[0] / 1.25, NS[-1] * 1.25); ax.set_xlabel("Time steps to expiry")


def fig_er2(OUT, FIG):
    O = Path(OUT) / "er2"
    S = pd.read_csv(O / "summary.csv")
    H = json.loads((O / "hypotheses.json").read_text())
    ref = _load(OUT, "er2", "reference"); ref["bounds"] = ref.bounds.fillna("")
    inter = ref[(ref.source == "HistoricalData") & (ref.bounds == "")].set_index("idx")
    fits = _load(OUT, "er2", "fits")
    band = H["checks"]["median_1p96_se_ref"]
    expl = set(H["hypotheses"]["R4"]["exploited_er2"])
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
    (a, b), (c, d) = axs
    a.axhspan(-band, band, color="0.9", lw=0, zorder=0); a.axhline(0, color="0.5", lw=0.6, zorder=1)
    for k, m in enumerate(COL):
        g = S[(S.population == "twin") & (S.method == m)].set_index("n").loc[NS]
        x = np.array(NS) * (1 + 0.035 * (k - 1.5))
        a.errorbar(x, g.mean_d_rho, yerr=[g.mean_d_rho - g.lo95, g.hi95 - g.mean_d_rho], color=COL[m], marker="o",
                   ms=3.5, lw=1.2, capsize=2, label=LAB[m])
    _grid_axis(a); a.set_ylabel("Fitted minus reference correlation")
    a.set_title("Known truth: coarse grids lower the correlation", loc="left")
    a.text(NS[-1] * 1.2, band * 0.55, "±1.96 bid–ask s.e.", ha="right", va="center", fontsize=6, color="0.35")
    a.legend(frameon=False, loc="lower right", fontsize=6, handlelength=1.5)
    for m in COL:
        g = S[(S.population == "market") & (S.method == m)].set_index("n").loc[NS]
        b.plot(NS, 100 * g.material / g.sessions, color=COL[m], marker="o", ms=3.5, lw=1.2)
    _grid_axis(b); b.set_ylim(0, 105); b.set_ylabel("Sessions with material shift (%)")
    b.set_title("Real SPXW quotes: shift beyond spread resolution", loc="left")
    ref_mae = inter.heldout_mae.mean()
    c.axhline(ref_mae, color="0.45", lw=0.9, ls=":")
    c.text(NS[0] / 1.2, ref_mae * 0.93, "reference fit", fontsize=6, color="0.35", va="top")
    for m in COL:
        g = S[(S.population == "market") & (S.method == m)].set_index("n").loc[NS]
        c.plot(NS, g.ref_repriced_mae, color=COL[m], marker="o", ms=3.5, lw=1.2)
        c.plot(NS, g.own_mae, color=COL[m], marker="o", ms=3.5, lw=1.0, ls="--", mfc="white")
    _grid_axis(c); c.set_ylabel("Held-out error (index points)"); c.set_ylim(bottom=0)
    c.set_title("Own-engine holdouts hide the error", loc="left")
    c.legend(handles=[Line2D([], [], color="0.2", marker="o", ms=3.5, lw=1.2, label="same parameters, reference pricer"),
                      Line2D([], [], color="0.2", marker="o", ms=3.5, lw=1.0, ls="--", mfc="white",
                             label="engine scores itself")], frameon=False, fontsize=6, loc="upper right")
    g = fits[(fits.n == 16) & (fits.method == "hybrid") & fits.idx.isin(inter.index)]
    w = g.pivot_table(index="idx", columns="population", values="d_rho")
    st = w.index.isin(expl)
    lo = min(w.twin.min(), w.market.min()) - 0.02; hi = max(w.twin.max(), w.market.max(), 0.0) + 0.02
    d.plot([lo, hi], [lo, hi], color="0.5", lw=0.7)
    d.axhspan(-band, band, color="0.9", lw=0, zorder=0); d.axvline(0, color="0.8", lw=0.5, zorder=0)
    nn, ne = int((~st).sum()), int(st.sum())
    d.scatter(w.twin[~st], w.market[~st], s=10, facecolors="none", edgecolors=COL["hybrid"], lw=0.7,
              label=f"{nn} session{'s' if nn != 1 else ''}")
    if ne:
        d.scatter(w.twin[st], w.market[st], s=14, color=STEEP, edgecolors="0.2", lw=0.4,
                  label=f"{ne} steep-smile session{'s' if ne != 1 else ''}")
    d.set_xlim(lo, hi); d.set_ylim(lo, hi)
    d.set_xlabel("Shift on the known-truth twin"); d.set_ylabel("Shift on market quotes")
    d.set_title("Hybrid at 16 steps: market shifts follow the twins", loc="left")
    d.legend(frameon=False, fontsize=6, loc="upper left")
    for ax, s in zip([a, b, c, d], "abcd"):
        _letter(ax, s)
    fig.tight_layout(w_pad=1.6, h_pad=1.4)
    for ext in ("pdf", "png"):
        fig.savefig(Path(FIG) / f"fig_er2_audit.{ext}", dpi=300)
    return fig


def _diag_points(wide, seflag, dref, seref, methods):
    out = {}
    for m in methods:
        k = wide.index.get_level_values(1) == m
        x = 2.0 * (wide[16] - wide[32]).abs().to_numpy()[k] / seflag[k]
        y = dref[16].abs().to_numpy()[k] / seref[k]
        out[m] = (x, y)
    return out


def fig_er3(OUT, FIG):
    ex, f1 = _load(OUT, "er1", "exact"), _load(OUT, "er1", "fits")
    ex["bounds"] = ex.bounds.fillna("")
    i1 = ex[(ex.source == "HistoricalData") & (ex.bounds == "")].set_index("idx")
    M1 = f1[(f1.population == "market") & f1.idx.isin(i1.index)]
    w1 = M1.pivot_table(index=["idx", "method"], columns="n", values="rho")
    d1 = M1.pivot_table(index=["idx", "method"], columns="n", values="d_rho")
    s1 = i1.se_rho.reindex(w1.index.get_level_values(0)).to_numpy()
    P1 = _diag_points(w1, s1, d1, s1, ("leftpoint", "ce_i_only"))
    ref = _load(OUT, "er2", "reference"); ref["bounds"] = ref.bounds.fillna("")
    i2 = ref[(ref.source == "HistoricalData") & (ref.bounds == "")].set_index("idx")
    f2 = _load(OUT, "er2", "fits")
    M2 = f2[(f2.population == "market") & f2.idx.isin(i2.index)]
    w2 = M2.pivot_table(index=["idx", "method"], columns="n", values="rho")
    so = M2.pivot_table(index=["idx", "method"], columns="n", values="se_own_rho")[32].to_numpy()
    d2 = M2.pivot_table(index=["idx", "method"], columns="n", values="d_rho")
    s2 = i2.se_rho.reindex(w2.index.get_level_values(0)).to_numpy()
    P2 = _diag_points(w2, so, d2, s2, ("leftpoint", "ce_i_only", "hybrid"))
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True)
    lo, hi = 0.05, 200
    xl = {0: "Refinement statistic $2|\\hat\\rho_{16}-\\hat\\rho_{32}|$ / reference s.e.",
          1: "Refinement statistic $2|\\hat\\rho_{16}-\\hat\\rho_{32}|$ / engine's own s.e."}
    for j, (ax, P, title) in enumerate(((axs[0], P1, "Rough Stein–Stein (design data)"),
                                        (axs[1], P2, "Rough Bergomi (pre-registered test)"))):
        ax.plot([lo, hi], [lo, hi], color="0.85", lw=0.8, zorder=0)
        ax.axvline(1.96, color="0.45", lw=0.8, ls=":"); ax.axhline(1.96, color="0.45", lw=0.8, ls=":")
        for m, (x, y) in P.items():
            ax.scatter(np.clip(x, lo, hi), np.clip(y, lo, hi), s=9, facecolors="none", edgecolors=COL[m], lw=0.7,
                       label=LAB[m])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(title, loc="left"); ax.set_xlabel(xl[j])
        ax.text(2.15, hi / 1.25, "flag threshold", rotation=90, ha="left", va="top", fontsize=6, color="0.35")
        ax.text(lo * 1.15, 2.2, "material", ha="left", va="bottom", fontsize=6, color="0.35")
        ax.legend(frameon=False, fontsize=6, loc="lower right")
    axs[0].set_ylabel("True shift $|\\hat\\rho_{16}-\\hat\\rho_{\\mathrm{ref}}|$ / bid–ask s.e.")
    for ax, s in zip(axs, "ab"):
        _letter(ax, s)
    fig.tight_layout(w_pad=1.2)
    for ext in ("pdf", "png"):
        fig.savefig(Path(FIG) / f"fig_er3_diagnostic.{ext}", dpi=300)
    return fig


def make(OUT, FIG):
    _style()
    Path(FIG).mkdir(parents=True, exist_ok=True)
    return fig_er2(OUT, FIG), fig_er3(OUT, FIG)


if __name__ == "__main__":
    make(HERE / "outputs", HERE.parent / "manuscript" / "figures")
    print("fig_er2_audit.{pdf,png} and fig_er3_diagnostic.{pdf,png} written")
