#!/usr/bin/env python3
"""Companion to the phase triptych: the same three facts, continuous in
lambda_Edd, at every redshift.

The triptych shows the (n_H, T) plane at three accretion states and one
redshift. This carries the redshift dimension instead, by collapsing each
plane to the three numbers the triptych is read for:

    <log n_H>   flat            the gas is not evacuated
    <log T>     rises modestly  the gas is heated, but only by ~0.3 dex
    x_HI        collapses       far more than that heating can account for

All three are mass-weighted over the whole non-EoS aperture, with no
temperature threshold and no phase definition anywhere -- the quantity in the
bottom panel is simply the neutral hydrogen mass of the aperture divided by
its gas mass, which is what sets the LyC opacity.

The point of putting them together is the mismatch: the middle panel's rise is
small on any scale where the bottom panel's fall is large, and collisional
ionization cannot bridge that gap. The decisive version of that argument, with
temperature and density held fixed rather than merely tracked, is the
fixed-(T, n) figure.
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
THROTTLE_CLEAR = 0.022
MIN_HALO = 50
FRAME_LW, PANEL_GRID, LINE_LW = 1.45, "#e3e7ee", 2.65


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
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,
    "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42,
})

cmap, norm = redshift_cmap_norm()
fig, (ax_n, ax_t, ax_x) = plt.subplots(
    3, 1, figsize=(3.9, 6.15), sharex=True,
    gridspec_kw={"hspace": 0.0, "left": 0.215, "right": 0.965,
                 "bottom": 0.078, "top": 0.905})


def cube(s):
    """Prefer the fine-binned cube, fall back to the coarse one."""
    for name in (f"gas_tn_grid_f05_snap{s:03d}.npz", f"gas_tn_grid_snap{s:03d}.npz"):
        f = DATA / name
        if f.exists():
            return dict(np.load(f))
    return None


zs = []
for s in SNAPS:
    d = cube(s)
    if d is None:
        print(f"missing snap{s:03d}", flush=True)
        continue
    lam_e, logT_e, logn_e = d["lam_edges"], d["logT_edges"], d["logn_edges"]
    lam_c = np.sqrt(lam_e[1:] * lam_e[:-1])
    Tc = 0.5 * (logT_e[1:] + logT_e[:-1])
    nc = 0.5 * (logn_e[1:] + logn_e[:-1])
    m, mhi, nh = d["m_sum"], d["mhi_sum"], d["n_halo"]

    tot = m.sum(axis=(1, 2))
    ok = (tot > 0) & (nh >= MIN_HALO) & (lam_c >= THROTTLE_CLEAR)
    if ok.sum() < 3:
        continue
    z = float(d["z"])
    zs.append(z)
    col = cmap(norm(z))

    mean_n = (m.sum(axis=1) * nc[None, :]).sum(axis=1) / np.maximum(tot, 1e-30)
    mean_T = (m.sum(axis=2) * Tc[None, :]).sum(axis=1) / np.maximum(tot, 1e-30)
    xhi = mhi.sum(axis=(1, 2)) / np.maximum(tot, 1e-30)

    for ax, y in ((ax_n, mean_n), (ax_t, mean_T), (ax_x, xhi)):
        ax.plot(lam_c[ok], y[ok], color=col, lw=LINE_LW,
                path_effects=outline(), zorder=3)

if not zs:
    raise SystemExit("run gas_tn_grid_allz.py first")

for ax in (ax_n, ax_t, ax_x):
    ax.set_xscale("log")
    dress(ax)
ax_n.set_ylabel(r"$\langle \log_{10} n_{\rm H} \rangle$")
ax_n.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
ax_n.tick_params(labelbottom=False)
ax_t.set_ylabel(r"$\langle \log_{10} T \rangle$")
ax_t.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
ax_t.tick_params(labelbottom=False)
ax_x.set_yscale("log")
ax_x.set_ylabel(r"$x_{\rm HI}$")
ax_x.set_xlabel(r"$\lambda_{\rm Edd}$")

zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
pos = ax_n.get_position()
cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.024])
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

out = HERE / "fig21q_aperture_vs_lambda"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf", flush=True)
