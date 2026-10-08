#!/usr/bin/env python3
"""fig21i (all z): where the neutral hydrogen goes, phase by phase.

The earlier version compressed this into two hand-matched samples, a pair of
box plots with the ratio printed above them, and a three-bar budget with the
answer written on the figure. This version plots the measurement itself:
every unthrottled band halo at every redshift, median per accretion-rate bin,
one curve per snapshot in the fig21c house style.

Top: median x_HI of the two thermal phases of the non-EoS gas inside
0.25 R200, solid for the cold phase (T < 10^4.5 K) and dashed for the hot
phase.  Middle: the cold mass fraction of the same gas.  Bottom: N_halo.

Reading the two together separates the two ways an aperture can lose its
neutral hydrogen. Heating it out of the cold phase would push the middle
panel down while leaving the top panel where it is; ionizing it in place
pushes the top panel down at fixed cold fraction.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from lyc_plot_style import redshift_cmap_norm  # noqa: E402

SNAPS = (57, 74, 92, 97, 111, 116, 121)
FRAME_LW = 1.45
PANEL_GRID = "#e3e7ee"
LINE_LW = 2.65
XFLOOR = 3e-6
MIN_IN_BIN = 30


def outline(lw=LINE_LW, extra=1.35):
    return [pe.Stroke(linewidth=lw + extra, foreground="white"), pe.Normal()]


def dress(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False)
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for sp in ax.spines.values():
        sp.set_color("black")
        sp.set_linewidth(FRAME_LW)


plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 10.0, "axes.labelsize": 10.7,
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "legend.fontsize": 8.6,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False, "legend.frameon": False,
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
    "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42,
})

cmap, norm = redshift_cmap_norm()

fig, (axc, axh, axf, axn) = plt.subplots(
    4, 1, figsize=(3.9, 6.6), sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.72, 0.72, 0.34], "hspace": 0.0,
                 "left": 0.195, "right": 0.965, "bottom": 0.073, "top": 0.912})

xe = np.logspace(-2.6, -0.3, 26)
xc = np.sqrt(xe[1:] * xe[:-1])


def median_curve(lam, v):
    med = np.full(xc.size, np.nan)
    n = np.zeros(xc.size, dtype=np.int64)
    for i, (a_, b_) in enumerate(zip(xe[:-1], xe[1:])):
        m = (lam >= a_) & (lam < b_)
        n[i] = m.sum()
        if n[i] >= MIN_IN_BIN:
            med[i] = np.median(v[m])
    return med, n


zs = []
for s in SNAPS:
    f = DATA / f"gas_phase_allhalos_snap{s:03d}.npz"
    if not f.exists():
        print(f"missing: {f}", flush=True)
        continue
    d = np.load(f)
    z = float(d["z"])
    zs.append(z)
    lam = d["lam"]
    col = cmap(norm(z))

    for key, axp in (("xhi_cold", axc), ("xhi_hot", axh)):
        med, n = median_curve(lam, np.log10(np.maximum(d[key], XFLOOR)))
        ok = np.isfinite(med)
        if ok.sum() >= 2:
            axp.plot(xc[ok], med[ok], color=col, lw=LINE_LW,
                     path_effects=outline(), zorder=3)

    medf, n = median_curve(lam, d["f_cold"])
    ok = np.isfinite(medf)
    if ok.sum() >= 2:
        axf.plot(xc[ok], medf[ok], color=col, lw=LINE_LW,
                 path_effects=outline(), zorder=3)
    okn = n > 0
    if okn.sum() >= 2:
        axn.plot(xc[okn], n[okn], color=col, lw=2.0,
                 path_effects=outline(lw=2.0), zorder=3)

if not zs:
    raise SystemExit("no gas_phase_allhalos_snap*.npz -- run gas_phase_allz.py first")

for axp, lab in ((axc, r"cold gas,  $T<10^{4.5}\,$K"),
                 (axh, r"hot gas,  $T>10^{4.5}\,$K")):
    axp.set_xscale("log")
    axp.set_xlim(xe[0], xe[-1])
    axp.set_ylabel(r"$\log_{10} x_{\rm HI}$")
    axp.yaxis.set_minor_locator(mticker.MultipleLocator(0.25))
    axp.tick_params(labelbottom=False)
    dress(axp)
    axp.annotate(lab, (0.035, 0.06), xycoords="axes fraction", fontsize=8.8,
                 ha="left", va="bottom", zorder=6,
                 path_effects=[pe.withStroke(linewidth=3.6, foreground="white")])

axf.set_ylabel("cold mass fraction", fontsize=9.6)
axf.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
axf.tick_params(labelbottom=False)
dress(axf)

axn.set_yscale("log")
axn.set_ylabel(r"$N_{\rm halo}$", fontsize=9.6)
axn.set_xlabel(r"$\lambda_{\rm Edd}$")
axn.axhline(MIN_IN_BIN, color="0.55", lw=0.7, ls=":", zorder=1)
dress(axn)

zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
pos = axc.get_position()
cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.028])
cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                  orientation="horizontal")
cb.ax.set_xlim(zlo, zhi)
ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
cb.set_ticks(ticks)
cb.set_ticklabels([str(t) for t in ticks])
cb.ax.xaxis.set_ticks_position("top")
cb.ax.xaxis.set_label_position("top")
cb.ax.tick_params(labelsize=8.6)
cb.set_label("Redshift", labelpad=3, fontsize=9.4)

out = HERE / "fig21i_cold_phase_allz"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf", flush=True)
