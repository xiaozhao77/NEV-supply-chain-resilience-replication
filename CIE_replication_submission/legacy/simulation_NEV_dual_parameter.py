"""
Dual-parameter sensitivity analysis for the NEV supply-chain cross-domain
data governance replicator-dynamics model.

This script is a direct extension of `1783562656303_simulation_NEV_fixed.py`
(same font settings, same rhs()/solve_sys(), same p0/pA baseline, same
ax_fmt()/pub_legend()/save_fig() utilities) so that fig10/fig11 produced here
are visually identical in style to fig4-fig9 (Times New Roman, black lines
only, distinguished by linestyle rather than color, in/out ticks, boxed
legend, multi-format export at 600 dpi).

Group 1 (fig10): E_p (double-credit / carbon-trading benefit) x C_s
                  (standard conversion cost) -- tests whether the "double
                  credit" policy lever and the "standard friction" penalty
                  can substitute for each other in driving system convergence.

Group 2 (fig11): V_b (data-asset lifecycle value) x d_b (supporting service
                  provider's revenue share) -- tests whether a higher expected
                  data-asset value can substitute for a larger direct revenue
                  share in activating the supporting service provider.

If you already keep everything in one file, you can instead paste the
"NEW CODE" section below directly into your existing script (after fig9 and
before `def main()`), and add `plot_fig10(outdir)` / `plot_fig11(outdir)`
calls inside `main()`.
"""

from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager


# ============================================================
# Font  (identical to the single-parameter script)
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
# Replicator dynamics (Eq. 4) -- identical to the single-parameter script
# ============================================================
def rhs(t, y, p):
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

    return [al*(1-al)*Gal, be*(1-be)*Gbe, ga*(1-ga)*Gga]


def solve_sys(p, y0, T, n=1200):
    sol = solve_ivp(rhs, [0, T], y0, args=(p,), method="RK45",
                    max_step=0.002, rtol=1e-8, atol=1e-10,
                    dense_output=True)
    t = np.linspace(0, T, n)
    return t, sol.sol(t)


# ============================================================
# Parameters (Section 3.1) -- identical baseline to the single-parameter script
# ============================================================
p0 = dict(
    DCl=900, Cm=30,  Cb=10, DCb=2,  Cs=15,
    R1=600,  R2=350,
    dl=0.92, dm=0.06, db=0.02,
    Sl=0,    Sm=0,   Sb=0,  DSb=0,  Ep=200,
    Pl=150,  fm=10,  fb=3,  Vb=80,
)

# (a) Initial stage -> E1(0,0,0); used as the base scenario for dual-parameter groups
pA = dict(p0)

Y0 = [0.5, 0.5, 0.5]

AGENT = [r"$\alpha$ (Lead firm)",
         r"$\beta$ (Core supplier)",
         r"$\gamma$ (Supporting service provider)"]


# ============================================================
# Utilities (identical to the single-parameter script)
# ============================================================
def ax_fmt(ax, T, title=""):
    ax.set_xlim(0, T); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(np.linspace(0, T, 6))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"Time $t$"); ax.grid(True)
    if title: ax.set_title(title, pad=4)


def pub_legend(ax, loc="center right", title=None):
    leg = ax.legend(loc=loc, title=title, frameon=True, framealpha=0.88,
                     edgecolor="0.75", handlelength=2.6, borderpad=0.5,
                     labelspacing=0.35)
    if title:
        leg.get_title().set_fontsize(8)
    return leg


def save_fig(fig, stem, outdir):
    d = Path(outdir); d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "tiff", "pdf", "eps", "svg"):
        fig.savefig(d / f"{stem}.{ext}",
                    dpi=600 if ext in ("png","tiff") else None,
                    bbox_inches="tight")
    print(f"Saved -> {d/stem}.png  (+tiff/pdf/eps/svg)")


# ============================================================
# Dual-parameter sensitivity (1x3 layout, 5 combinations per figure)
# Reuses the exact 5-line black/white style already established in fig5
# of the single-parameter script (ls5 / lw5), so all figures in the paper
# share one consistent line-style vocabulary.
# ============================================================
LS5 = ["-", "--", "-.", ":", "-."]
LW5 = [1.3, 1.3, 1.3, 1.5, 0.9]

# 5-line color palette (matches fig5 of simulation_NEV_color.py)
CLR5 = ["#1565C0", "#6A1B9A", "#2E7D32", "#E65100", "#C62828"]
# deep blue / purple / deep green / orange / deep red


def dual_sens_plot(grps, leg, stem, outdir, T, legend_title=None):
    """grps: list of 5 parameter dicts; leg: list of 5 legend strings."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for ag, ax in enumerate(axes):
        for j, pg in enumerate(grps):
            t, y = solve_sys(pg, Y0, T)
            ax.plot(t, y[ag], ls=LS5[j], lw=LW5[j], color=CLR5[j], label=leg[j])
        ax_fmt(ax, T)
        ax.set_ylabel(AGENT[ag])
        pub_legend(ax, title=legend_title)
    save_fig(fig, stem, outdir)
    return fig


# ============================================================
# Figure 10  (double-credit benefit E_p  x  standard conversion cost C_s)
# ============================================================
def plot_fig10(outdir):
    configs = [
        (200, 15),   # baseline: low incentive, low friction
        (500, 15),   # E_p alone raised, crosses its solo threshold
        (200, 60),   # C_s alone raised
        (300, 100),  # both moderate, not yet at joint threshold
        (300, 150),  # combination reaches the joint threshold
    ]
    grps = [dict(pA, Ep=Ep, Cs=Cs) for Ep, Cs in configs]
    leg = [r"$E_p$=200, $C_s$=15  (baseline)",
           r"$E_p$=500, $C_s$=15  ($E_p$ alone)",
           r"$E_p$=200, $C_s$=60  ($C_s$ alone)",
           r"$E_p$=300, $C_s$=100 (moderate both)",
           r"$E_p$=300, $C_s$=150 (joint threshold)"]
    return dual_sens_plot(grps, leg, "fig10", outdir, T=1)


# ============================================================
# Figure 11  (data-asset value V_b  x  supporting-provider revenue share d_b)
#             d_m fixed at baseline 0.06; d_l = 0.98 - d_b so that
#             d_l + d_m + d_b = 1 is preserved as d_b rises
#             (represents the lead firm ceding margin to the provider).
# ============================================================
def plot_fig11(outdir):
    configs = [
        (80,  0.02, 0.92),  # baseline: low asset value, low revenue share
        (400, 0.02, 0.92),  # V_b alone raised
        (80,  0.08, 0.86),  # d_b alone raised, below its solo threshold
        (400, 0.08, 0.86),  # both raised: amplification effect
        (80,  0.12, 0.82),  # d_b alone raised past its solo threshold
    ]
    grps = [dict(pA, Vb=Vb, db=db, dl=dl) for Vb, db, dl in configs]
    leg = [r"$V_b$=80,  $d_b$=0.02 (baseline)",
           r"$V_b$=400, $d_b$=0.02 ($V_b$ alone)",
           r"$V_b$=80,  $d_b$=0.08 ($d_b$ alone, below threshold)",
           r"$V_b$=400, $d_b$=0.08 (amplified)",
           r"$V_b$=80,  $d_b$=0.12 ($d_b$ alone, above threshold)"]
    return dual_sens_plot(grps, leg, "fig11", outdir, T=2)


# ============================================================
# Main
# ============================================================
def main():
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "NEV_figures_publication")
    plot_fig10(outdir)
    plot_fig11(outdir)
    plt.show()
    print("\nDone. Font used:", _FONT)


if __name__ == "__main__":
    main()
