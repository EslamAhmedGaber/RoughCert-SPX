"""Matplotlib settings of the audit figures (Figures 8-10 of the manuscript).

8/7/6-pt type ladder (titles and axis labels / legends and notes / tick labels), bottom and left spines only, outward
ticks, frameless legends, TrueType (Type 42) fonts in PDF output, 300-dpi tight saves.
"""
import matplotlib as mpl

RC = {
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": True, "axes.spines.bottom": True, "axes.grid": False, "legend.frameon": False,
    "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titleweight": "normal",
    "axes.titlelocation": "left", "axes.labelweight": "normal", "lines.linewidth": 1.2, "patch.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def apply():
    mpl.rcParams.update(RC)


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    """Bold lower-case panel letter outside the top-left corner of the axes."""
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=mpl.rcParams.get("font.size", 8) + 1, va="bottom", ha="left")
