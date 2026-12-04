"""Figure 8 of the manuscript: exact-reference audit in rough Stein-Stein (ER1).

Derives the figure inputs from the archived ER1 outputs with the definitions of build_lead_numbers.py (interior
sessions, steep-smile sessions = |market - twin| > 0.03 in any engine-grid cell), writes them to
outputs/fig_summary_interior.csv, outputs/fig_losses.csv and outputs/fig_meta.json, and draws
manuscript/figures/fig_er1_audit.{pdf,png}.
Usage: python -B audit/make_figure_er1.py
"""
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "outputs"
FIG = HERE.parent / "manuscript" / "figures"

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_style

COL = {"leftpoint": "#D55E00", "ce_i_only": "#0072B2", "ce_adapted": "#CC79A7"}
LAB = {"leftpoint": "Left-point Euler", "ce_i_only": "RoughCert-CE", "ce_adapted": "Jensen-J ablation"}
NS = [16, 32, 64, 128]


def load(folder, name):
    return pd.concat([pd.read_csv(p) for p in sorted((OUT / folder).glob(f"shard*/{name}.csv"))], ignore_index=True)


def derive():
    ex, F = load("er1", "exact"), load("er1", "fits")
    ex["bounds"] = ex.bounds.fillna("")
    hist = ex[ex.source == "HistoricalData"]
    inter = hist[hist.bounds == ""].set_index("idx")
    S = pd.read_csv(OUT / "er1" / "summary.csv")
    S_int = S[S.stratum == "interior"].copy()
    S_int["material_share"] = S_int.material / S_int.sessions
    S_int["material_beyond_mc_share"] = S_int.material_beyond_mc / S_int.sessions
    Fi = F[F.idx.isin(inter.index)]
    w = Fi.pivot_table(index=["idx", "n", "method"], columns="population", values="d_rho")
    steep = sorted(set(w[(w.market - w.twin).abs() > 0.03].index.get_level_values(0)))
    loss_tab = F[F.population == "market"][["idx", "n", "method", "loss"]].merge(
        inter[["loss"]].rename(columns={"loss": "exact_loss"}), left_on="idx", right_index=True)
    loss_tab["exploited"] = loss_tab.idx.isin(steep)
    meta = dict(band_1p96_median_se_rho=float(1.96 * inter.se_rho.median()),
                exact_fit_mae_interior=float(inter.heldout_mae.mean()), interior_sessions=int(len(inter)),
                heldout_quotes=int(8 * len(inter)), exploited_sessions=[int(i) for i in steep],
                well_identified=int(len(inter) - len(steep)))
    S_int.to_csv(OUT / "fig_summary_interior.csv", index=False)
    loss_tab.to_csv(OUT / "fig_losses.csv", index=False)
    (OUT / "fig_meta.json").write_text(json.dumps(meta, indent=2))
    return S_int, loss_tab, meta


def draw(S, LT, meta, fig_dir=FIG):
    plot_style.apply()
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6))
    (a, b), (c, d) = axs
    band = meta["band_1p96_median_se_rho"]
    a.axhspan(-band, band, color="0.9", lw=0, zorder=0)
    a.axhline(0, color="0.5", lw=0.6, zorder=1)
    for k, m in enumerate(["leftpoint", "ce_i_only", "ce_adapted"]):
        g = S[(S.population == "twin") & (S.method == m)].set_index("n").loc[NS]
        x = np.array(NS) * (1 + 0.04 * (k - 1))
        a.errorbar(x, g.mean_d_rho, yerr=[g.mean_d_rho - g.lo95, g.hi95 - g.mean_d_rho], color=COL[m], marker="o",
                   ms=3.5, lw=1.2, capsize=2, label=LAB[m])
    a.set_xscale("log", base=2); a.set_xticks(NS); a.set_xticklabels([str(n) for n in NS]); a.minorticks_off()
    a.set_xlabel("Time steps to expiry"); a.set_ylabel("Fitted minus true correlation")
    a.set_title("Known truth: the grid biases fitted correlation", loc="left")
    a.text(128 * 1.08, band * 0.55, "\u00b11.96 bid\u2013ask s.e.", ha="right", va="center", fontsize=6, color="0.35")
    a.legend(frameon=False, loc="lower right", fontsize=6, handlelength=1.5)
    for m in ["leftpoint", "ce_i_only", "ce_adapted"]:
        g = S[(S.population == "market") & (S.method == m)].set_index("n").loc[NS]
        b.plot(NS, 100 * g.material_share, color=COL[m], marker="o", ms=3.5, lw=1.2)
    b.set_xscale("log", base=2); b.set_xticks(NS); b.set_xticklabels([str(n) for n in NS]); b.minorticks_off()
    b.set_ylim(0, 70); b.set_xlabel("Time steps to expiry"); b.set_ylabel("Sessions with material shift (%)")
    b.set_title("Real SPXW quotes: shift beyond spread resolution", loc="left")
    c.axhline(meta["exact_fit_mae_interior"], color="0.45", lw=0.9, ls=":")
    c.text(16 * 0.97, meta["exact_fit_mae_interior"] - 0.035, "exact-model fit", fontsize=6, color="0.35", va="top")
    for m in ["leftpoint", "ce_i_only", "ce_adapted"]:
        g = S[(S.population == "market") & (S.method == m)].set_index("n").loc[NS]
        c.plot(NS, g.exact_repriced_mae, color=COL[m], marker="o", ms=3.5, lw=1.2)
        c.plot(NS, g.own_mae, color=COL[m], marker="o", ms=3.5, lw=1.0, ls="--", mfc="white")
    c.set_xscale("log", base=2); c.set_xticks(NS); c.set_xticklabels([str(n) for n in NS]); c.minorticks_off()
    c.set_xlabel("Time steps to expiry"); c.set_ylabel("Held-out error (index points)")
    c.set_title("Own-engine holdouts hide the error", loc="left")
    c.legend(handles=[Line2D([], [], color="0.2", marker="o", ms=3.5, lw=1.2, label="same parameters, exact pricer"),
                      Line2D([], [], color="0.2", marker="o", ms=3.5, lw=1.0, ls="--", mfc="white",
                             label="engine scores itself")], frameon=False, fontsize=6, loc="upper right")
    c.set_ylim(0, 0.78)
    g = LT[(LT.n == 16) & (LT.method == "ce_i_only")]
    lo, hi = 3e-3, 60
    d.plot([lo, hi], [lo, hi], color="0.5", lw=0.7)
    gn = g[~g.exploited]; ge = g[g.exploited]
    d.scatter(gn.exact_loss, gn.loss.clip(lower=lo * 1.05), s=10, facecolors="none", edgecolors=COL["ce_i_only"], lw=0.7,
              label=f"{len(gn)} well-identified sessions")
    d.scatter(ge.exact_loss, ge.loss.clip(lower=lo * 1.05), s=14, color="#E69F00", edgecolors="0.2", lw=0.4,
              label=f"{len(ge)} steep-smile sessions")
    d.set_xscale("log"); d.set_yscale("log"); d.set_xlim(lo, hi); d.set_ylim(lo, hi)
    d.set_xlabel("Best training loss, exact model"); d.set_ylabel("Training loss, RoughCert-CE at 16 steps")
    d.set_title("Coarse engines out-fit the exact model", loc="left")
    d.text(0.5, 20, "equal fit", fontsize=6, color="0.4", rotation=38)
    d.legend(frameon=False, fontsize=6, loc="lower right")
    for ax, letter in zip([a, b, c, d], "abcd"):
        plot_style.panel_letter(ax, letter)
    fig.tight_layout(w_pad=1.6, h_pad=1.4)
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(fig_dir) / "fig_er1_audit.png", dpi=300)
    fig.savefig(Path(fig_dir) / "fig_er1_audit.pdf")
    plt.close(fig)


if __name__ == "__main__":
    S_int, loss_tab, meta = derive()
    draw(S_int, loss_tab, meta)
    print("ER1 figure inputs and fig_er1_audit.{pdf,png} written")
