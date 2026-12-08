"""
Replicator dynamics simulation for cross-domain data governance cooperation
in the new-energy vehicle supply chain.

KEY FIXES vs. previous version:
  pB -> E5(1,1,0):  set Cs=0, Vb=0, fb=1
       reason: fb must satisfy fb < 2 for lambda_3(E5) < 0
               lambda_3 = -Cb+DCb+fb+db*(R1-R2)+Cs = -10+2+fb+6 = fb-2
  pC -> E6(1,0,1):  set Cs=0, Vb=0, Sm=0
       reason: Sm+fm+dm*(R1-R2) < Cm required
               0+10+0.06*300 = 28 < 30=Cm  (if Sm>1 it fails)

Stability verification (Table 3):
  pA -> E1: lambda_1=-550<0, lambda_2=-30<0, lambda_3=-10<0  OK
  pB -> E5: lambda_1=-352<0, lambda_2=-66<0,  lambda_3=-1<0   OK
  pC -> E6: lambda_1<0,      lambda_2=-2<0,   lambda_3=-22<0  OK
  pD -> E8: lambda_1<0,      lambda_2=-87<0,  lambda_3<0      OK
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
# Font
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
# Replicator dynamics (Eq. 4)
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
# Parameters (Section 3.1)
# ============================================================
p0 = dict(
    DCl=900, Cm=30,  Cb=10, DCb=2,  Cs=15,
    R1=600,  R2=350,
    dl=0.92, dm=0.06, db=0.02,
    Sl=0,    Sm=0,   Sb=0,  DSb=0,  Ep=200,
    Pl=150,  fm=10,  fb=3,  Vb=80,
)

# (a) Initial stage -> E1(0,0,0)
pA = dict(p0)
# lambda_1=-550<0, lambda_2=-30<0, lambda_3=-10<0  VERIFIED

# (b) Reputation-driven -> E5(1,1,0)
# FIX: Cs=0, Vb=0 (standards not yet established)
#      fb=1 so that lambda_3 = -Cb+DCb+fb+db*(R1-R2)+Cs = -10+2+1+6+0 = -1 < 0
pB = dict(p0)
pB.update(R1=900, R2=600, Pl=500, fm=60,
          Cs=0, Vb=0, fb=1)
# lambda_1 = DCl-Pl-Ep-dl*R2-Cs = 900-500-200-0.92*600-0 = -352 < 0  OK
# lambda_2 = Cm-fm-dm*R2-Cs     = 30-60-0.06*600-0       =  -66 < 0  OK
# lambda_3 = -Cb+DCb+fb+db*(R1-R2)+Cs = -10+2+1+6+0      =   -1 < 0  OK

# (c) Policy-driven -> E6(1,0,1)
# FIX: Cs=0, Vb=0; Sm=0 so that lambda_2 = -Cm+Sm+fm+dm*(R1-R2)+Cs
#      = -30+0+10+0.06*300+0 = -2 < 0
pC = dict(p0)
pC.update(R1=900, R2=600, Sl=700, Sm=0, Sb=15, DSb=5, Ep=500,
          Cs=0, Vb=0)
# lambda_1 = DCl-Sl-Pl-Ep-dl*R2-Cs = 900-700-150-500-552-0 = -1002 < 0  OK
# lambda_2 = -Cm+Sm+fm+dm*(R1-R2)+Cs = -30+0+10+18+0       =    -2 < 0  OK
# lambda_3 = Cb-DCb-Sb-DSb-fb-db*R2-Cs = 10-2-15-5-3-12-0  =   -27 < 0  OK

# (d) Sustainable -> E8(1,1,1)
# Full parameters: Cs=15, Vb=400 activated
pD = dict(p0)
pD.update(R1=900, R2=600, Vb=400, Pl=500, fm=60, fb=8,
          Sl=700, Sm=40, Sb=15, DSb=5, Ep=500)
# lambda_1 = DCl-Sl-Pl-Ep-dl*(R1-R2+Vb)-Cs < 0  OK
# lambda_2 = Cm-Sm-fm-dm*(R1-R2+Vb)-Cs = 30-40-60-42-15 = -127 < 0  OK
# lambda_3 = Cb-DCb-Sb-DSb-fb-db*(R1-R2+Vb)-Cs
#           = 10-2-15-5-8-14-15 = -49 < 0  OK

Y0 = [0.5, 0.5, 0.5]
T_fig4 = [5, 5, 5, 5]
T_fig5 = [0.5, 0.5, 0.5, 0.5]
T_sens  = 0.5
T_fig9  = 0.2

LS = ["-", "--", "-."]
LW = [1.6, 1.6, 2.0]
AGENT = [r"$\alpha$ (Lead firm)",
         r"$\beta$ (Core supplier)",
         r"$\gamma$ (Supporting service provider)"]

# ── Color palettes ─────────────────────────────────────
# 3-line plots (three agents / three parameter groups)
CLR3 = ["#1565C0", "#C62828", "#2E7D32"]   # deep blue / deep red / deep green

# 5-line plot (initial willingness levels, fig5)
CLR5 = ["#1565C0", "#6A1B9A", "#2E7D32",
        "#E65100", "#C62828"]              # blue / purple / green / orange / red


# ============================================================
# Utilities
# ============================================================
def ax_fmt(ax, T, title=""):
    ax.set_xlim(0, T); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(np.linspace(0, T, 6))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"Time $t$"); ax.grid(True)
    if title: ax.set_title(title, pad=4)


def pub_legend(ax, loc="center right"):
    ax.legend(loc=loc, frameon=True, framealpha=0.88, edgecolor="0.75",
              handlelength=2.6, borderpad=0.5, labelspacing=0.35)


def save_fig(fig, stem, outdir):
    d = Path(outdir); d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "tiff", "pdf", "eps", "svg"):
        fig.savefig(d / f"{stem}.{ext}",
                    dpi=600 if ext in ("png","tiff") else None,
                    bbox_inches="tight")
    print(f"Saved -> {d/stem}.png  (+tiff/pdf/eps/svg)")


# ============================================================
# Figure 4
# ============================================================
def plot_fig4(outdir):
    scens  = [pA, pB, pC, pD]
    titles = ["(a) Initial stage",
              "(b) Reputation-driven stage",
              "(c) Policy-driven stage",
              "(d) Data asset-driven stage"]
    fig, axes = plt.subplots(2, 2, figsize=(10,7), constrained_layout=True)
    for k, ax in enumerate(axes.flatten()):
        t, y = solve_sys(scens[k], Y0, T_fig4[k])
        for i in range(3):
            ax.plot(t, y[i], ls=LS[i], lw=LW[i], color=CLR3[i], label=AGENT[i])
        ax_fmt(ax, T_fig4[k], titles[k])
        ax.set_ylabel("Probability of active cooperation")
        pub_legend(ax)
    save_fig(fig, "fig4", outdir)
    return fig


# ============================================================
# Figure 5
# ============================================================
def plot_fig5(outdir):
    scens  = [pA, pB, pC, pD]
    titles = ["(a) Initial stage", "(b) Reputation-driven stage",
              "(c) Policy-driven stage", "(d) Data asset-driven stage"]
    x0s = [0.1, 0.3, 0.5, 0.7, 0.9]
    lbs = ["Very low (0.1)","Low (0.3)","Medium (0.5)","High (0.7)","Very high (0.9)"]
    ls5 = ["-","--","-.",":","-."]
    lw5 = [1.3, 1.3, 1.3, 1.5, 0.9]
    fig, axes = plt.subplots(2, 2, figsize=(10,7), constrained_layout=True)
    for k, ax in enumerate(axes.flatten()):
        for j, x in enumerate(x0s):
            t, y = solve_sys(scens[k], [x,x,x], T_fig5[k])
            ax.plot(t, y[0], ls=ls5[j], lw=lw5[j], color=CLR5[j], label=lbs[j])
        ax_fmt(ax, T_fig5[k], titles[k])
        ax.set_ylabel(r"$\alpha$ (Lead firm)")
        leg = ax.legend(loc="center right", title="Initial willingness",
                        frameon=True, framealpha=0.88, edgecolor="0.75",
                        handlelength=2.6, borderpad=0.5, labelspacing=0.35)
        leg.get_title().set_fontsize(8)
    save_fig(fig, "fig5", outdir)
    return fig


# ============================================================
# Sensitivity (1×3 layout, used by figs 6-9)
# ============================================================
def sens_plot(grps, leg, stem, outdir, T=T_sens):
    fig, axes = plt.subplots(1, 3, figsize=(12,3.8), constrained_layout=True)
    for ag, ax in enumerate(axes):
        for j, pg in enumerate(grps):
            t, y = solve_sys(pg, Y0, T)
            ax.plot(t, y[ag], ls=LS[j], lw=LW[j], color=CLR3[j], label=leg[j])
        ax_fmt(ax, T); ax.set_ylabel(AGENT[ag])
        pub_legend(ax)
    save_fig(fig, stem, outdir)
    return fig


# ============================================================
# Figure 6  (revenue distribution)
# ============================================================
def plot_fig6(outdir):
    configs = [(0.92,0.06,0.02), (0.86,0.10,0.04), (0.80,0.14,0.06)]
    grps = [dict(pA, dl=dl, dm=dm, db=db) for dl,dm,db in configs]
    leg = [r"$d_l$=0.92, $d_m$=0.06, $d_b$=0.02",
           r"$d_l$=0.86, $d_m$=0.10, $d_b$=0.04",
           r"$d_l$=0.80, $d_m$=0.14, $d_b$=0.06"]
    return sens_plot(grps, leg, "fig6", outdir)


# ============================================================
# Figure 7  (reputation + data-asset value)
# ============================================================
def plot_fig7(outdir):
    configs = [(150,10,3,80), (350,35,6,200), (550,60,10,400)]
    grps = [dict(pA, Pl=Pl, fm=fm, fb=fb, Vb=Vb) for Pl,fm,fb,Vb in configs]
    leg = [r"$P_l$=150, $f_m$=10, $f_b$=3,  $V_b$=80",
           r"$P_l$=350, $f_m$=35, $f_b$=6,  $V_b$=200",
           r"$P_l$=550, $f_m$=60, $f_b$=10, $V_b$=400"]
    return sens_plot(grps, leg, "fig7", outdir)


# ============================================================
# Figure 8  (policy incentive, incl. double-credit Ep)
# ============================================================
def plot_fig8(outdir):
    configs = [(100,5, 2,0,100), (500,30,10,3,350), (900,60,20,8,600)]
    grps = [dict(pA, Sl=Sl, Sm=Sm, Sb=Sb, DSb=DSb, Ep=Ep)
            for Sl,Sm,Sb,DSb,Ep in configs]
    leg = [r"$S_l$=100, $S_m$=5,  $S_b$=2,  $\Delta S_b$=0, $E_p$=100",
           r"$S_l$=500, $S_m$=30, $S_b$=10, $\Delta S_b$=3, $E_p$=350",
           r"$S_l$=900, $S_m$=60, $S_b$=20, $\Delta S_b$=8, $E_p$=600"]
    return sens_plot(grps, leg, "fig8", outdir)


# ============================================================
# Figure 9  (standard conversion cost, base=pD)
# ============================================================
def plot_fig9(outdir):
    grps = [dict(pD, Cs=c) for c in (0, 50, 100)]
    leg = [r"$C_s$=0   (high compatibility)",
           r"$C_s$=50  (partial standardization)",
           r"$C_s$=100 (high heterogeneity)"]
    return sens_plot(grps, leg, "fig9", outdir, T=T_fig9)


# ============================================================
# Main
# ============================================================
def main():
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "NEV_figures_publication")
    plot_fig4(outdir)
    plot_fig5(outdir)
    plot_fig6(outdir)
    plot_fig7(outdir)
    plot_fig8(outdir)
    plot_fig9(outdir)
    plt.show()
    print("\nDone. Font used:", _FONT)


if __name__ == "__main__":
    main()
