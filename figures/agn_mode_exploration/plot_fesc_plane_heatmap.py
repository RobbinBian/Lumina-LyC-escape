#!/usr/bin/env python3
"""f_esc over the (lambda_Edd, nuclear SFR) plane, at fixed halo mass.

The band version of this sliced the nuclear star formation rate into two
strips and drew f_esc against lambda inside each. That discards most of the
plane and makes the reader reassemble it from two lines. Here each panel is
the plane itself, one halo-mass column per panel, so the two confounders are
held fixed by position rather than by selection.

Reading a panel: move horizontally and the nuclear starburst is fixed by
construction while the accretion rate rises. If f_esc were set by the
starburst alone the colour would be flat along a row, since the same nuclear
SFR would give the same escape whatever the black hole is doing. A horizontal
gradient is accretion rate acting on top of the starburst. Moving vertically
is the converse test.

Halo mass is fixed within a panel; the nuclear SFR is the star formation rate
summed inside one BH_Hsml of the black hole; only halos the pressure criterion
left untouched (Mdot/MdotBondi > 0.95) enter.
"""

import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
CATDIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs")
SIMDIR = Path("/home/yuanbian/project/LyC/simtree/above")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")

REF_SNAP = 121
MASS_BINS = ((10.5, 11.0), (11.0, 11.5))
SFR_FLOOR = 3e-3
MIN_PER_CELL = 25
FRAME_LW = 1.45
FESC_VMIN, FESC_VMAX = 0.35, 1.0

LAM_EDGES = np.logspace(-2.2, -0.4, 16)
LSFR_EDGES = np.arange(-2.0, 1.51, 0.25)


def dress(ax):
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="white")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for sp in ax.spines.values():
        sp.set_color("black")
        sp.set_linewidth(FRAME_LW)


plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 10.0, "axes.labelsize": 10.4,
    "xtick.labelsize": 9.0, "ytick.labelsize": 9.0,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,
    "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def load(s):
    d = np.load(DATA / f"nuclear_sfr_perhalo_snap{s:03d}.npz")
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


z, lam, sfr, logm, fesc = load(REF_SNAP)
y = np.log10(np.maximum(sfr, SFR_FLOOR))

fig, axes = plt.subplots(
    1, len(MASS_BINS), figsize=(7.05, 3.15), sharey=True,
    gridspec_kw={"wspace": 0.085, "left": 0.098, "right": 0.975,
                 "bottom": 0.155, "top": 0.775})

ix = np.clip(np.searchsorted(LAM_EDGES, lam) - 1, 0, LAM_EDGES.size - 2)
iy = np.clip(np.searchsorted(LSFR_EDGES, y) - 1, 0, LSFR_EDGES.size - 2)

pcm = None
for ax, (mlo, mhi) in zip(axes, MASS_BINS):
    band = (logm >= mlo) & (logm < mhi) & (lam >= LAM_EDGES[0]) & (lam < LAM_EDGES[-1])
    med = np.full((LAM_EDGES.size - 1, LSFR_EDGES.size - 1), np.nan)
    for a in range(LAM_EDGES.size - 1):
        for b in range(LSFR_EDGES.size - 1):
            m = band & (ix == a) & (iy == b)
            if m.sum() >= MIN_PER_CELL:
                med[a, b] = np.median(fesc[m])
    pcm = ax.pcolormesh(LAM_EDGES, LSFR_EDGES, med.T, cmap="magma",
                        vmin=FESC_VMIN, vmax=FESC_VMAX, shading="flat")
    ax.set_xscale("log")
    ax.set_xlim(LAM_EDGES[0], LAM_EDGES[-1])
    ax.set_ylim(LSFR_EDGES[0], LSFR_EDGES[-1])
    ax.set_xlabel(r"$\lambda_{\rm Edd}$")
    ax.set_title(rf"$10^{{{mlo:.1f}}}$--$10^{{{mhi:.1f}}}\,$M$_\odot$",
                 fontsize=9.4, pad=3)
    dress(ax)

axes[0].set_ylabel(r"$\log_{10}\,$nuclear SFR   [M$_\odot\,$yr$^{-1}$]")

p0, p1 = axes[0].get_position(), axes[-1].get_position()
cax = fig.add_axes([p0.x0, p0.y1 + 0.055, p1.x1 - p0.x0, 0.036])
cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
cb.set_label(rf"median $f_{{\rm esc}}^{{\rm halo}}$   ($z={z:.2f}$)",
             labelpad=3, fontsize=9.4)
cb.ax.xaxis.set_ticks_position("top")
cb.ax.xaxis.set_label_position("top")
cb.ax.tick_params(labelsize=8.4)
cb.outline.set_linewidth(0.8)

out = HERE / "fig21k_fesc_lambda_sfr_plane"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf  (z={z:.2f})", flush=True)
