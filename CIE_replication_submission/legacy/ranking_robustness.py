"""
Comparative-statics robustness check for the three-party evolutionary
game model (lead enterprise / core supplier / supporting service
provider).

Rather than asking "does the trajectory from (0.5, 0.5, 0.5) end up at
the same corner equilibrium under different cost-ratio assumptions"
(which is sensitive to bistability / threshold effects near a boundary,
by the nature of the dynamical system), this script asks the question
that the paper's substantive comparative-statics claims actually depend
on:

    Does the RANKING of the initial evolutionary "pull" toward
    cooperation across incentive scenarios (baseline < reputation-driven
    < high policy-incentive) stay the same regardless of the assumed
    cooperation-cost-to-digitalization-investment ratio (5% / 10% / 15%)?

Output:
  - a console table of dalpha/dt, dbeta/dt, dgamma/dt at (0.5,0.5,0.5)
    for every (scenario x cost ratio) combination
  - a grouped bar chart (fig_ranking_robustness.png/.pdf/...) with one
    panel per cost ratio, showing the three scenarios side by side for
    each of the three growth-rate dimensions

Requires: numpy, matplotlib
    pip install numpy matplotlib
"""

from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager


# ============================================================
# Font (same convention as the main simulation / robustness scripts)
# ============================================================
def set_publication_font() -> str:
    candidates = ["Times New Roman", "Times", "Nimbus Roman",
                  "Liberation Serif", "DejaVu Serif"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    selected = next((n for n in candidates if n in installed), candidates[-1])
    mpl.rcParams["font.family"] = "serif"
    mpl.rcParams["font.serif"] = [selected] + candidates
    mpl.rcParams["mathtext.fontset"] = "custom"
    mpl.rcParams["mathtext.rm"] = selected
    mpl.rcParams["mathtext.it"] = selected + ":italic"
    mpl.rcParams["mathtext.bf"] = selected + ":bold"
    mpl.rcParams["axes.unicode_minus"] = False
    return selected


_FONT = set_publication_font()

mpl.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 600,
    "axes.linewidth": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.labelsize": 11, "axes.titlesize": 11,
    "legend.fontsize": 8,
    "grid.alpha": 0.30, "grid.linewidth": 0.5,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


# ============================================================
# Replicator dynamics right-hand side (identical to the paper's Eq. 4)
# ============================================================
def rhs(y, p):
    al = np.clip(y[0], 1e-9, 1 - 1e-9)
    be = np.clip(y[1], 1e-9, 1 - 1e-9)
    ga = np.clip(y[2], 1e-9, 1 - 1e-9)

    Gal = (-p["DCl"] + ga*p["Sl"] + p["Pl"] + p["Ep"]
           + be*ga*p["dl"]*(p["R1"]+p["Vb"])
           + (be+ga-3*be*ga)*p["dl"]*p["R2"]
           + (be+ga-be*ga)*p["Cs"])

    Gbe = (-p["Cm"] + ga*p["Sm"] + al*p["fm"]
           + al*ga*p["dm"]*(p["R1"]+p["Vb"])
           + (al+ga-3*al*ga)*p["dm"]*p["R2"]
           + (al+ga-al*ga)*p["Cs"])

    Gga = (-p["Cb"] + al*p["DCb"]
           + (al+be-al*be)*p["Sb"] + al*be*p["DSb"]
           + al*p["fb"]
           + al*be*p["db"]*(p["R1"]+p["Vb"])
           + (al+be-3*al*be)*p["db"]*p["R2"]
           + (al+be-al*be)*p["Cs"])

    return np.array([al*(1-al)*Gal, be*(1-be)*Gbe, ga*(1-ga)*Gga])


# ============================================================
# Baseline parameters (Section 4.1) + cost-ratio scaling
# ============================================================
p0 = dict(
    DCl=900, Cm=30, Cb=10, DCb=2, Cs=15,
    R1=600, R2=350,
    dl=0.92, dm=0.06, db=0.02,
    Sl=0, Sm=0, Sb=0, DSb=0, Ep=200,
    Pl=150, fm=10, fb=3, Vb=80,
)


def cost_scaled(base_p, ratio_pct):
    """Rescale Cl/DCl/Cm/Cb/DCb proportionally to the assumed
    cooperation-cost-to-digitalization-investment ratio (baseline ~10%)."""
    scale = ratio_pct / 10.0
    p = dict(base_p)
    p["DCl"] = 900 * scale
    p["Cm"] = 30 * scale
    p["Cb"] = 10 * scale
    p["DCb"] = 2 * scale
    return p


SCEN_A = dict(p0)                                        # baseline, low incentives
SCEN_B = dict(p0, Pl=350, fm=35, fb=6, Vb=200)            # reputation-driven, medium
SCEN_C = dict(p0, Sl=900, Sm=60, Sb=20, DSb=8, Ep=600)    # high policy incentive

SCENARIOS = [
    ("Baseline (low incentives)", SCEN_A),
    ("Reputation-driven (medium)", SCEN_B),
    ("High policy incentive", SCEN_C),
]

RATIOS = [5, 10, 15]
Y0 = np.array([0.5, 0.5, 0.5])
DIM_LABELS = [r"$\dot{\alpha}$", r"$\dot{\beta}$",
              r"$\dot{\gamma}$"]


# ============================================================
# 1. Console table
# ============================================================
def print_table():
    print(f"{'Cost ratio':>10s} | {'Scenario':28s} | {'dalpha/dt':>10s} | "
          f"{'dbeta/dt':>10s} | {'dgamma/dt':>10s}")
    print("-" * 82)
    for ratio in RATIOS:
        for sname, sp in SCENARIOS:
            p = cost_scaled(sp, ratio)
            d = rhs(Y0, p)
            print(f"{ratio:>9d}% | {sname:28s} | {d[0]:>10.3f} | "
                  f"{d[1]:>10.3f} | {d[2]:>10.3f}")
        # check ranking is preserved: baseline < reputation-driven < high-incentive
        vals = [rhs(Y0, cost_scaled(sp, ratio)) for _, sp in SCENARIOS]
        ranked = all(vals[i][k] < vals[i+1][k] for i in range(2) for k in range(3))
        print(f"{'':>10s} | ranking (low<medium<high) preserved on all 3 dims: {ranked}")
        print()


# ============================================================
# 2. Grouped bar chart: one panel per cost ratio
# ============================================================
def plot_ranking(outdir):
    shades = ["#1565C0", "#C62828", "#2E7D32"]  # deep blue / deep red / deep green
    hatches = ["", "", ""]
    n_dim = 3
    n_scen = len(SCENARIOS)
    x = np.arange(n_dim)
    width = 0.8 / n_scen

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, sharey=False)

    for col, ratio in enumerate(RATIOS):
        ax = axes[col]
        for j, (sname, sp) in enumerate(SCENARIOS):
            p = cost_scaled(sp, ratio)
            d = rhs(Y0, p)
            ax.bar(x + (j - (n_scen-1)/2) * width, d, width=width,
                   color=shades[j], edgecolor="black", hatch=hatches[j],
                   label=sname)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(DIM_LABELS, fontsize=8)
        ax.set_title(f"Cost ratio = {ratio}%" + ("  (baseline)" if ratio == 10 else ""))
        ax.grid(True, axis="y")
        if col == 0:
            ax.set_ylabel("Initial growth rate at " + r"$(\alpha,\beta,\gamma)=(0.5,0.5,0.5)$",
                           fontsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.08), frameon=True, framealpha=0.88,
               edgecolor="0.75")


    d = Path(outdir); d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "tiff", "pdf", "eps", "svg"):
        fig.savefig(d / f"fig_ranking_robustness.{ext}",
                    dpi=600 if ext in ("png", "tiff") else None,
                    bbox_inches="tight")
    print(f"Saved -> {d/'fig_ranking_robustness.png'}  (+tiff/pdf/eps/svg)")
    return fig


# ============================================================
# Main
# ============================================================
def main():
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "NEV_figures_publication")
    print_table()
    plot_ranking(outdir)
    plt.show()
    print("\nDone. Font used:", _FONT)


if __name__ == "__main__":
    main()
