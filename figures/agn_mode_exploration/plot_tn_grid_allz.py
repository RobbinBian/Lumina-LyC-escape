#!/usr/bin/env python3
"""x_HI at fixed temperature and fixed density, versus accretion rate.

Each curve follows one cell of (T, n_H) space across lambda_Edd. Because the
temperature and the density are held fixed along a curve, neither heating
(which would move gas to a hotter cell) nor evacuation (which would move it to
a thinner cell) can produce a trend along it. A decline is a decline in the
neutral fraction of gas at the same temperature and the same density, which
only a stronger ionizing radiation field can cause.

This replaces the phase-split version, which had to name a "cold" population
that on inspection is warm neutral medium (median 1.8e4 K, 0.44x the
star-formation density threshold), and whose label therefore could not be
defended. No temperature threshold is chosen anywhere here.

Left: one representative density row, several temperature cells, at one
redshift. Right: the same single (T, n) cell at every redshift.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from lyc_plot_style import redshift_cmap_norm  # noqa: E402

SNAPS = (57, 74, 92, 97, 111, 116, 121)
REF_SNAP = 121
MIN_MASS = 1e-6          # code-unit mass floor for a usable (lambda, T, n) cell
FRAME_LW, PANEL_GRID, LINE_LW = 1.45, "#e3e7ee", 2.5
# The (T, n) cell followed across redshift in the right-hand panel, chosen for
# being populated at every lambda and every snapshot rather than for its trend.
REF_LOGT = 4.25
REF_LOGN = -1.50


def outline(lw=LINE_LW, extra=1.3):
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
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "legend.fontsize": 8.2,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False, "legend.frameon": False,
    "lines.solid_capstyle": "round", "savefig.dpi": 360,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(s):
    f = DATA / f"gas_tn_grid_f05_snap{s:03d}.npz"
    return dict(np.load(f)) if f.exists() else None


def xhi_curve(d, it, iN):
    """x_HI versus lambda for one (T, n) cell; NaN where the cell is empty."""
    m = d["m_sum"][:, it, iN]
    mhi = d["mhi_sum"][:, it, iN]
    return np.where(m > MIN_MASS, mhi / np.maximum(m, 1e-30), np.nan)


ref = load(REF_SNAP)
if ref is None:
    raise SystemExit("run gas_tn_grid_allz.py first")
lam_e = ref["lam_edges"]
lam_c = np.sqrt(lam_e[1:] * lam_e[:-1])
logT_e, logn_e = ref["logT_edges"], ref["logn_edges"]
iN_ref = int(np.searchsorted(logn_e, REF_LOGN, side="right") - 1)
it_ref = int(np.searchsorted(logT_e, REF_LOGT, side="right") - 1)

cmap, norm = redshift_cmap_norm()
fig, (axL, axR) = plt.subplots(
    1, 2, figsize=(7.05, 3.4),
    gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.30,
                 "left": 0.088, "right": 0.965, "bottom": 0.155, "top": 0.80})

# ---- left: several temperature cells at one density, one redshift
tcmap = plt.get_cmap("viridis")
rows = [i for i in range(logT_e.size - 1)
        if np.count_nonzero(np.isfinite(xhi_curve(ref, i, iN_ref))) >= 4]
for k, it in enumerate(rows):
    y = xhi_curve(ref, it, iN_ref)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 4:
        continue
    col = tcmap(k / max(len(rows) - 1, 1))
    axL.plot(lam_c[ok], y[ok], color=col, lw=LINE_LW, path_effects=outline(),
             zorder=3, label=rf"$10^{{{logT_e[it]:.2f}}}$")
axL.set_xscale("log")
axL.set_yscale("log")
axL.set_xlabel(r"$\lambda_{\rm Edd}$")
axL.set_ylabel(r"$x_{\rm HI}$")
axL.set_title(rf"$z={float(ref['z']):.2f}$,  "
              rf"$\log_{{10}} n_{{\rm H}} = {logn_e[iN_ref]:.2f}$--${logn_e[iN_ref+1]:.2f}$",
              fontsize=9.0, pad=4)
axL.legend(title=r"$T\,[{\rm K}]$", title_fontsize=8.0, loc="lower left",
           handlelength=1.5, labelspacing=0.24, borderpad=0.3, ncol=2)
dress(axL)

# ---- right: one fixed (T, n) cell, every redshift
zs = []
for s in SNAPS:
    d = load(s)
    if d is None:
        print(f"missing snap{s:03d}", flush=True)
        continue
    y = xhi_curve(d, it_ref, iN_ref)
    ok = np.isfinite(y) & (y > 0)
    if ok.sum() < 3:
        continue
    z = float(d["z"])
    zs.append(z)
    axR.plot(lam_c[ok], y[ok], color=cmap(norm(z)), lw=LINE_LW,
             path_effects=outline(), zorder=3)
axR.set_xscale("log")
axR.set_yscale("log")
axR.set_xlabel(r"$\lambda_{\rm Edd}$")
axR.set_ylabel(r"$x_{\rm HI}$")
axR.set_title(rf"$T = 10^{{{logT_e[it_ref]:.2f}}}$--$10^{{{logT_e[it_ref+1]:.2f}}}\,$K,  "
              rf"$\log_{{10}} n_{{\rm H}} = {logn_e[iN_ref]:.2f}$--${logn_e[iN_ref+1]:.2f}$",
              fontsize=9.0, pad=26)
dress(axR)

if zs:
    zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
    pos = axR.get_position()
    cax = fig.add_axes([pos.x0, pos.y1 + 0.105, pos.width, 0.026])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.ax.set_xlim(zlo, zhi)
    ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
    cb.set_ticks(ticks)
    cb.set_ticklabels([str(t) for t in ticks])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=8.2)
    cb.set_label("Redshift", labelpad=3, fontsize=9.0)

out = HERE / "fig21n_xhi_fixed_tn"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf", flush=True)
