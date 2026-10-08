#!/usr/bin/env python3
"""fig21k: f_esc against accretion rate at fixed halo mass and fixed nuclear
star formation rate, every redshift.

The f_esc-lambda correlation has two obvious confounds. Halos that host a
rapidly accreting black hole are more massive, and they are also forming
stars harder in the same nucleus that feeds the black hole; either would
produce the correlation without the accretion rate mattering at all. Both
are held fixed here rather than corrected for: the grid is a halo mass bin
by a nuclear star formation rate bin, and within each cell f_esc is followed
against lambda_Edd, one median curve per snapshot.

Nuclear SFR is the star formation rate summed inside one BH_Hsml of the
black hole (each snapshot's own median kernel), the same aperture as fig21j.
Only halos whose black hole is not pressure-throttled (Mdot/MdotBondi >
0.95) enter, as in fig21g-j. No matching, no subsampling, no weighting: all
halos in the cell, median per lambda bin, drawn where the bin holds at least
25 of them.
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
from matplotlib.cm import ScalarMappable

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
CATDIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
SIMDIR = Path("/home/yuanbian/project/LyC/simtree/above")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from lyc_plot_style import redshift_cmap_norm  # noqa: E402

SNAPS = (57, 74, 92, 97, 111, 116, 121)
SFR_FLOOR = 3e-3
MASS_BINS = ((10.5, 11.0), (11.0, 11.5))
SFR_BANDS = ((-1.0, -0.5), (0.0, 0.5))
MIN_IN_BIN = 25
FRAME_LW, PANEL_GRID, LINE_LW = 1.45, "#e3e7ee", 2.4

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
        sp.set_color("black")
        sp.set_linewidth(FRAME_LW)


def outline(lw=LINE_LW, extra=1.3):
    return [pe.Stroke(linewidth=lw + extra, foreground="white"), pe.Normal()]


def load(s):
    f = DATA / f"nuclear_sfr_perhalo_snap{s:03d}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    gid, lam, sfr = d["gid"].astype(np.int64), d["lam"], d["sfr_nuc"]
    with h5py.File(SIMDIR / f"fof_subhalo_tab_{s:03d}.hdf5", "r") as f5:
        hpar = float(f5["Parameters"].attrs["HubbleParam"])
        m200 = f5["Group/Group_M_Crit200"][:int(gid.max()) + 1].astype(np.float64) * 1e10 / hpar
    logm = np.log10(np.maximum(m200[gid], 1.0))
    with h5py.File(CATDIR / f"ion_{s:03d}_dustfree.hdf5", "r") as fh:
        cg = np.asarray(fh["gid"][:], dtype=np.int64)
        fe = np.clip(np.asarray(fh["f_esc"][:], dtype=np.float64), 0, 1)
    _, i1, i2 = np.intersect1d(gid, cg, return_indices=True)
    return float(d["z"]), lam[i1], sfr[i1], logm[i1], fe[i2]


cmap, norm = redshift_cmap_norm()
nr, nc = len(SFR_BANDS), len(MASS_BINS)
fig, axes = plt.subplots(
    nr, nc, figsize=(6.6, 4.95), sharex=True, sharey=True,
    gridspec_kw={"wspace": 0.06, "hspace": 0.06,
                 "left": 0.098, "right": 0.935, "bottom": 0.105, "top": 0.845})

xb = np.logspace(-2.4, -0.4, 17)
xcen = np.sqrt(xb[1:] * xb[:-1])
zs = []
for s in SNAPS:
    got = load(s)
    if got is None:
        print(f"missing snap{s:03d}", flush=True)
        continue
    z, lam, sfr, logm, fesc = got
    zs.append(z)
    yy = np.log10(np.maximum(sfr, SFR_FLOOR))
    col = cmap(norm(z))
    for r, (slo, shi) in enumerate(SFR_BANDS):
        for c, (mlo, mhi) in enumerate(MASS_BINS):
            cell = (yy >= slo) & (yy < shi) & (logm >= mlo) & (logm < mhi)
            med = np.full(xcen.size, np.nan)
            for i, (a_, b_) in enumerate(zip(xb[:-1], xb[1:])):
                k = cell & (lam >= a_) & (lam < b_)
                if k.sum() >= MIN_IN_BIN:
                    med[i] = np.median(fesc[k])
            ok = np.isfinite(med)
            if ok.sum() >= 3:
                axes[r, c].plot(xcen[ok], med[ok], color=col, lw=LINE_LW,
                                path_effects=outline(), zorder=3)

if not zs:
    raise SystemExit("run nuclear_sfr_perhalo_allz.py first")

for r in range(nr):
    for c in range(nc):
        ax = axes[r, c]
        ax.set_xscale("log")
        ax.set_xlim(xb[0], xb[-1])
        ax.set_ylim(0.42, 1.02)
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
        dress(ax)
    axes[r, -1].annotate(
        rf"nuclear SFR  ${10**SFR_BANDS[r][0]:.2g}$--${10**SFR_BANDS[r][1]:.2g}\,$"
        r"M$_\odot\,$yr$^{-1}$",
        (1.028, 0.5), xycoords="axes fraction", rotation=270,
        ha="left", va="center", fontsize=9.0)
for c, (mlo, mhi) in enumerate(MASS_BINS):
    axes[0, c].set_title(rf"$10^{{{mlo:.1f}}}$--$10^{{{mhi:.1f}}}\,$M$_\odot$",
                         fontsize=9.8, pad=4)
for c in range(nc):
    axes[-1, c].set_xlabel(r"$\lambda_{\rm Edd}$")
for r in range(nr):
    axes[r, 0].set_ylabel(r"median $f_{\rm esc}^{\rm halo}$")

zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
p0, p1 = axes[0, 0].get_position(), axes[0, -1].get_position()
cax = fig.add_axes([p0.x0, p1.y1 + 0.052, p1.x1 - p0.x0, 0.026])
cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cbar.ax.set_xlim(zlo, zhi)
ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
cbar.set_ticks(ticks)
cbar.set_ticklabels([str(t) for t in ticks])
cbar.ax.xaxis.set_ticks_position("top")
cbar.ax.xaxis.set_label_position("top")
cbar.ax.tick_params(labelsize=8.2)
cbar.set_label("Redshift", labelpad=3, fontsize=9.0)

out = HERE / "fig21k_fesc_lambda_massgrid"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf")
