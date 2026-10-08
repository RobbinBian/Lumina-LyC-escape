#!/usr/bin/env python3
"""f_esc across the (accretion rate, nuclear SFR) plane, snap116.

The question the earlier figures could not answer: at fixed lambda_Edd,
does f_esc still depend on how much star formation sits in the nucleus?

  colour varies vertically   -> the nuclear starburst tracks f_esc
  colour varies horizontally -> the accretion rate tracks f_esc
  colour varies diagonally   -> the two are degenerate here

Left: median resolved f_esc in each cell, cells with <20 halos masked.
Right: the same data read as slices at fixed lambda, which is what makes
the direction of the gradient legible rather than eyeballed.
"""
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
CAT = "/home/yuanbian/orcd/pool/LyC/catalogs/ion_116_dustfree.hdf5"

FRAME_LW, PANEL_GRID, LINE_LW = 1.45, "#e3e7ee", 2.65
SFR_FLOOR = 3e-3

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 10.0, "axes.labelsize": 10.7,
    "xtick.labelsize": 9.2, "ytick.labelsize": 9.2, "legend.fontsize": 8.6,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False, "legend.frameon": False,
    "lines.solid_capstyle": "round", "savefig.dpi": 360,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def dress(ax):
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False)
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for sp in ax.spines.values():
        sp.set_color("black"); sp.set_linewidth(FRAME_LW)


d = np.load(DATA / "nuclear_sfr_perhalo_snap116.npz")
gid, lam, sfr_nuc = d["gid"].astype(np.int64), d["lam"], d["sfr_nuc"]
with h5py.File(CAT, "r") as f:
    cg = np.asarray(f["gid"][:], dtype=np.int64)
    fe_all = np.clip(np.asarray(f["f_esc"][:], dtype=np.float64), 0, 1)
_, i1, i2 = np.intersect1d(gid, cg, return_indices=True)
lam, sfr_nuc, fesc = lam[i1], sfr_nuc[i1], fe_all[i2]
y = np.log10(np.maximum(sfr_nuc, SFR_FLOOR))
print(f"halos: {lam.size:,}   with nuclear SF: {(sfr_nuc>0).sum():,}")

fig, (ax, axr) = plt.subplots(
    1, 2, figsize=(7.05, 3.35),
    gridspec_kw={"width_ratios": [1.0, 0.78], "wspace": 0.30,
                 "left": 0.085, "right": 0.90, "bottom": 0.155, "top": 0.965})

xe = np.logspace(-2.4, -0.4, 26)
ye = np.linspace(np.log10(SFR_FLOOR), 1.9, 26)
xc, yc = np.sqrt(xe[1:] * xe[:-1]), 0.5 * (ye[1:] + ye[:-1])

med = np.full((xe.size - 1, ye.size - 1), np.nan)
cnt = np.zeros_like(med)
ix = np.clip(np.searchsorted(xe, lam) - 1, 0, xe.size - 2)
iy = np.clip(np.searchsorted(ye, y) - 1, 0, ye.size - 2)
for a in range(xe.size - 1):
    for b in range(ye.size - 1):
        m = (ix == a) & (iy == b)
        cnt[a, b] = m.sum()
        if m.sum() >= 20:
            med[a, b] = np.median(fesc[m])
M = np.ma.masked_invalid(med)
pcm = ax.pcolormesh(xe, ye, M.T, cmap="magma", shading="flat",
                    vmin=np.nanpercentile(med, 2), vmax=np.nanpercentile(med, 98))
ax.set_xscale("log")
ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(ye[0], ye[-1])
ax.set_xlabel(r"$\lambda_{\rm Edd}$")
ax.set_ylabel(r"$\log_{10}\,$nuclear SFR   [M$_\odot\,$yr$^{-1}$]")
dress(ax)
cax = fig.add_axes([0.915, 0.155, 0.019, 0.81])
cb = fig.colorbar(pcm, cax=cax)
cb.set_label(r"median $f_{\rm esc}^{\rm halo}$", fontsize=9.4)
cb.ax.tick_params(labelsize=8.0); cb.outline.set_linewidth(0.8)

# vertical slices: f_esc vs nuclear SFR at fixed lambda
sl_cols = [np.argmin(np.abs(xc - t)) for t in (0.02, 0.035, 0.06, 0.12)]
cols = plt.cm.viridis(np.linspace(0.12, 0.88, len(sl_cols)))
for k, (a, col) in enumerate(zip(sl_cols, cols)):
    ok = np.isfinite(med[a])
    if ok.sum() >= 3:
        axr.plot(yc[ok], med[a][ok], "-o", color=col, lw=2.0, ms=3.4,
                 path_effects=[pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()],
                 label=rf"$\lambda_{{\rm Edd}}\approx{xc[a]:.3f}$")
    ax.axvline(xc[a], color=col, lw=1.0, ls=":", alpha=0.9, zorder=5)
axr.set_xlabel(r"$\log_{10}\,$nuclear SFR   [M$_\odot\,$yr$^{-1}$]")
axr.set_ylabel(r"median $f_{\rm esc}^{\rm halo}$")
axr.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
dress(axr)
axr.legend(loc="lower right", fontsize=7.8, handlelength=1.5, borderpad=0.3,
           labelspacing=0.3)

out = HERE / "fig21k_fesc_lambda_nuclearSFR_plane"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf")
