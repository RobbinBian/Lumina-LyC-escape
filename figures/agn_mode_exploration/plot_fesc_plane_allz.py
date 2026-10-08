#!/usr/bin/env python3
"""fig21k (all z): does f_esc depend on lambda_Edd once nuclear SFR is fixed?

Left: median resolved f_esc over the (lambda_Edd, nuclear SFR) plane, one
snapshot shown as the map (z=5.0) for orientation.

Right: the discriminator, at every redshift. The nuclear starburst is held
inside a fixed band and f_esc is then followed against lambda_Edd. If the
correlation between f_esc and lambda were carried entirely by the starburst
that feeds the black hole, these curves would be flat. Two bands (line
style) an order of magnitude apart in nuclear SFR, colour the redshift.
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
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from lyc_plot_style import redshift_cmap_norm  # noqa: E402

SNAPS = (57, 74, 92, 97, 111, 116, 121)
MAP_SNAP = 116
SFR_FLOOR = 3e-3
SFR_LO = (-1.0, -0.5)       # log10 nuclear SFR, faint-nucleus band
SFR_HI = (0.0, 0.5)         # log10 nuclear SFR, bright-nucleus band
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
        sp.set_color("black"); sp.set_linewidth(FRAME_LW)


def outline(lw=LINE_LW, extra=1.3):
    return [pe.Stroke(linewidth=lw + extra, foreground="white"), pe.Normal()]


def load(s):
    f = DATA / f"nuclear_sfr_perhalo_snap{s:03d}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    gid, lam, sfr = d["gid"].astype(np.int64), d["lam"], d["sfr_nuc"]
    with h5py.File(CATDIR / f"ion_{s:03d}_dustfree.hdf5", "r") as fh:
        cg = np.asarray(fh["gid"][:], dtype=np.int64)
        fe = np.clip(np.asarray(fh["f_esc"][:], dtype=np.float64), 0, 1)
    _, i1, i2 = np.intersect1d(gid, cg, return_indices=True)
    return float(d["z"]), lam[i1], sfr[i1], fe[i2]


cmap, norm = redshift_cmap_norm()
fig, (ax, axr) = plt.subplots(
    1, 2, figsize=(7.05, 3.5),
    gridspec_kw={"width_ratios": [1.0, 0.95], "wspace": 0.32,
                 "left": 0.085, "right": 0.965, "bottom": 0.15, "top": 0.86})

# ---- left: the plane at one redshift
got = next((g for g in (load(s) for s in (MAP_SNAP, 111, 121, 97)) if g is not None), None)
if got is None:
    raise SystemExit("run nuclear_sfr_perhalo_allz.py first")
zmap, lam, sfr, fesc = got
y = np.log10(np.maximum(sfr, SFR_FLOOR))
xe = np.logspace(-2.4, -0.4, 24)
ye = np.linspace(np.log10(SFR_FLOOR), 1.9, 24)
med = np.full((xe.size - 1, ye.size - 1), np.nan)
ix = np.clip(np.searchsorted(xe, lam) - 1, 0, xe.size - 2)
iy = np.clip(np.searchsorted(ye, y) - 1, 0, ye.size - 2)
for a in range(xe.size - 1):
    for b in range(ye.size - 1):
        m = (ix == a) & (iy == b)
        if m.sum() >= 20:
            med[a, b] = np.median(fesc[m])
pcm = ax.pcolormesh(xe, ye, np.ma.masked_invalid(med).T, cmap="magma",
                    shading="flat", vmin=0.4, vmax=1.0)
for lo, hi in (SFR_LO, SFR_HI):
    ax.axhspan(lo, hi, color="white", alpha=0.14, lw=0, zorder=3)
    for edge in (lo, hi):
        ax.axhline(edge, color="white", lw=0.85, ls=(0, (3.2, 2.2)), zorder=4)
ax.set_xscale("log")
ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(ye[0], ye[-1])
ax.set_xlabel(r"$\lambda_{\rm Edd}$")
ax.set_ylabel(r"$\log_{10}\,$nuclear SFR   [M$_\odot\,$yr$^{-1}$]")
ax.set_title(rf"$z={zmap:.2f}$", fontsize=9.4, pad=4)
dress(ax)
cb = fig.colorbar(pcm, ax=ax, pad=0.02, fraction=0.05)
cb.set_label(r"median $f_{\rm esc}^{\rm halo}$", fontsize=9.0)
cb.ax.tick_params(labelsize=7.8); cb.outline.set_linewidth(0.8)

# ---- right: hold the nuclear starburst fixed and vary lambda, every redshift
xb = np.logspace(-2.4, -0.4, 17)
xcen = np.sqrt(xb[1:] * xb[:-1])
zs = []
for s in SNAPS:
    got = load(s)
    if got is None:
        print(f"missing snap{s:03d}", flush=True)
        continue
    z, lam, sfr, fesc = got
    zs.append(z)
    yy = np.log10(np.maximum(sfr, SFR_FLOOR))
    col = cmap(norm(z))
    for (lo, hi), ls in ((SFR_LO, "-"), (SFR_HI, "--")):
        band = (yy >= lo) & (yy < hi)
        m = np.full(xcen.size, np.nan)
        for i, (a_, b_) in enumerate(zip(xb[:-1], xb[1:])):
            k = band & (lam >= a_) & (lam < b_)
            if k.sum() >= 25:
                m[i] = np.median(fesc[k])
        ok = np.isfinite(m)
        if ok.sum() >= 3:
            axr.plot(xcen[ok], m[ok], ls, color=col, lw=LINE_LW,
                     path_effects=outline(), zorder=3)

axr.set_xscale("log")
axr.set_xlim(xb[0], xb[-1])
axr.set_xlabel(r"$\lambda_{\rm Edd}$")
axr.set_ylabel(r"median $f_{\rm esc}^{\rm halo}$")
axr.set_ylim(0.3, 1.02)
axr.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
dress(axr)
axr.legend(handles=[
    plt.Line2D([], [], color="0.25", lw=2.2, ls="-",
               label=r"nuclear SFR $0.1$--$0.32\,$M$_\odot\,$yr$^{-1}$"),
    plt.Line2D([], [], color="0.25", lw=2.2, ls="--",
               label=r"nuclear SFR $1.0$--$3.2\,$M$_\odot\,$yr$^{-1}$")],
    loc="lower right", fontsize=8.0, handlelength=2.0, borderpad=0.3)

zlo, zhi = min(zs) - 0.15, max(zs) + 0.15
pos = axr.get_position()
cax = fig.add_axes([pos.x0, pos.y1 + 0.015, pos.width, 0.028])
cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cbar.ax.set_xlim(zlo, zhi)
ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
cbar.set_ticks(ticks); cbar.set_ticklabels([str(t) for t in ticks])
cbar.ax.xaxis.set_ticks_position("top"); cbar.ax.xaxis.set_label_position("top")
cbar.ax.tick_params(labelsize=8.2)
cbar.set_label("Redshift", labelpad=3, fontsize=9.0)

out = HERE / "fig21k_fesc_plane_allz"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf")
