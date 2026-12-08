"""
Parameter robustness check for the three-party evolutionary game model
(lead enterprise / core supplier / supporting service provider).

Reproduces the paper's own replicator dynamics equations L(alpha), M(beta),
B(gamma), then tests whether the qualitative conclusions (which
evolutionarily stable point the system converges to) are sensitive to the
assumption that "cooperation cost = 10% of digitalization investment"
(Section 4.1), by rescaling the cost parameters to 5% and 15% and
re-running three representative scenarios.

Figure style (font, line style, legend, axis formatting, multi-format
export) matches the publication-style plotting conventions used for
Figures 4-9 of the paper.

Requires: numpy, scipy, matplotlib
    pip install numpy scipy matplotlib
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
# Font (same convention as the main simulation script)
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
# Replicator dynamics (identical to the paper's Eq. 4 / main script)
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


def classify(final, tol=0.05):
    """Label the terminal state as one of the 8 corner equilibria E(i,j,k)."""
    a, b, g = final
    def lab(x):
        if x < tol:
            return 0
        if x > 1 - tol:
            return 1
        return None
    la, lb, lg = lab(a), lab(b), lab(g)
    if None in (la, lb, lg):
        return f"non-convergent (alpha={a:.3f}, beta={b:.3f}, gamma={g:.3f})"
    return f"E({la},{lb},{lg})"


# ============================================================
# Baseline parameters (Section 4.1) + robustness scaling
# ============================================================
p0 = dict(
    DCl=900, Cm=30, Cb=10, DCb=2, Cs=15,
    R1=600, R2=350,
    dl=0.92, dm=0.06, db=0.02,
    Sl=0, Sm=0, Sb=0, DSb=0, Ep=200,
    Pl=150, fm=10, fb=3, Vb=80,
)
Cl0 = 450  # baseline lead-firm cooperation cost (paper: Cl=450 at the ~10% ratio)


def cost_scaled(base_p, ratio_pct):
    """
    Rescale the cooperation-cost parameters (Cl, DCl, Cm, Cb, DCb) proportionally
    to the assumed cooperation-cost-to-digitalization-investment ratio.
    The paper's baseline assumes ~10% -> Cl=450, DCl=900, Cm=30, Cb=10, DCb=2.
    """
    scale = ratio_pct / 10.0
    p = dict(base_p)
    p["DCl"] = 900 * scale
    p["Cm"] = 30 * scale
    p["Cb"] = 10 * scale
    p["DCb"] = 2 * scale
    return p


# Three representative scenarios (parameter values taken directly from
# Sections 4.1 / 4.2.2 of the paper)
SCEN_A = dict(p0)                                                     # baseline, low incentives
SCEN_B = dict(p0, Pl=350, fm=35, fb=6, Vb=200)                        # reputation-driven, medium
SCEN_C = dict(p0, Sl=900, Sm=60, Sb=20, DSb=8, Ep=600)                # high policy incentive

SCENARIOS = [
    ("(a) Baseline scenario\n(low incentives)", SCEN_A),
    ("(b) Reputation-driven\nscenario (medium)", SCEN_B),
    ("(c) High policy-incentive\nscenario", SCEN_C),
]

RATIOS = [5, 10, 15]  # cooperation-cost-to-digitalization-investment ratio, in %
T_ROB = 1.0

AGENT = [r"$\alpha$ (Lead firm)",
         r"$\beta$ (Core supplier)",
         r"$\gamma$ (Supporting service provider)"]

# same black-line convention as the main script: line style / width distinguish
# the series, not color
LS = ["-", "--", "-."]
LW = [1.6, 1.6, 2.0]

# 3-line color palette (matches CLR3 in simulation_NEV_color.py)
CLR3 = ["#1565C0", "#C62828", "#2E7D32"]   # deep blue / deep red / deep green


# ============================================================
# Utilities (same conventions as the main plotting script)
# ============================================================
def ax_fmt(ax, T, title=""):
    ax.set_xlim(0, T); ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(np.linspace(0, T, 6))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"Time $t$"); ax.grid(True)
    if title:
        ax.set_title(title, pad=4)


def pub_legend(ax, loc="center right", title=None):
    leg = ax.legend(loc=loc, frameon=True, framealpha=0.88, edgecolor="0.75",
                     handlelength=2.6, borderpad=0.5, labelspacing=0.35,
                     title=title)
    if title:
        leg.get_title().set_fontsize(8)
    return leg


def save_fig(fig, stem, outdir):
    d = Path(outdir); d.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "tiff", "pdf", "eps", "svg"):
        fig.savefig(d / f"{stem}.{ext}",
                    dpi=600 if ext in ("png", "tiff") else None,
                    bbox_inches="tight")
    print(f"Saved -> {d/stem}.png  (+tiff/pdf/eps/svg)")


# ============================================================
# Robustness table (printed to console)
# ============================================================
def run_table():
    print(f"{'Scenario':38s} {'Ratio':>6s}  Stable point")
    print("-" * 68)
    for sname, sp in SCENARIOS:
        sname_flat = sname.replace("\n", " ")
        for ratio in RATIOS:
            p = cost_scaled(sp, ratio)
            _, y = solve_sys(p, [0.5, 0.5, 0.5], T_ROB)
            final = y[:, -1]
            print(f"{sname_flat:38s} {ratio:>5d}%  {classify(final)}")
    print()


# ============================================================
# Robustness figure: 3 scenarios (rows) x 3 parties (columns),
# 3 cost ratios per panel, drawn in the same black/line-style
# convention as Figures 4-9
# ============================================================
def plot_robustness(outdir):
    leg = [f"{r}% of digitalization investment"
           + ("  (baseline)" if r == 10 else "")
           for r in RATIOS]

    fig, axes = plt.subplots(3, 3, figsize=(12, 9), constrained_layout=True)

    for row, (sname, sp) in enumerate(SCENARIOS):
        for col in range(3):
            ax = axes[row, col]
            for j, ratio in enumerate(RATIOS):
                p = cost_scaled(sp, ratio)
                t, y = solve_sys(p, [0.5, 0.5, 0.5], T_ROB)
                ax.plot(t, y[col], ls=LS[j], lw=LW[j], color=CLR3[j], label=leg[j])
            ax_fmt(ax, T_ROB, title=AGENT[col] if row == 0 else "")
            if col == 0:
                ax.set_ylabel(sname, fontsize=10)
            else:
                ax.set_ylabel("")
            pub_legend(ax, loc="center right",
                       title="Cost ratio" if (row == 0 and col == 2) else None)

    save_fig(fig, "fig_robustness", outdir)
    return fig


# ============================================================
# Main
# ============================================================
def main():
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "NEV_figures_publication")
    run_table()
    plot_robustness(outdir)
    plt.show()
    print("\nDone. Font used:", _FONT)


if __name__ == "__main__":
    main()
