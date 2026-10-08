#!/usr/bin/env python3
"""RT-fid-style phase triptych: all gas of the band halos to R200, on the
wide grid, coloured by mass-weighted mean radius (top) and x_HI (bottom).

Reads data/gas_tn_r200_wide_snap121.npz from gas_tn_r200_wide.py. Columns
are the same equal-population thirds of lambda_Edd as plot_phase_triptych.py.

This is the halo-interior counterpart of the radius-coloured (n, T) figures
in the RT literature. What it cannot show is the IGM continent below
n_H ~ 1e-4: FoF membership ends at the halo outskirts, and the true IGM
needs non-member gas from a full-box scan.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
SNAP = 121
THROTTLE_CLEAR = 0.022
LOGN_SF_THRESH = -0.973
# Bins holding less than this fraction of a panel's mass are blanked: at
# 0.05 dex over a 6 x 7.5 dex plane the tail is single-cell speckle.
MASS_FLOOR = 1e-8
FRAME_LW = 1.3

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 10.0, "axes.labelsize": 10.4,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "savefig.dpi": 300, "pdf.fonttype": 42,
})

d = dict(np.load(DATA / f"gas_tn_r200_wide_snap{SNAP:03d}.npz"))
lam_e, logT_e, logn_e = d["lam_edges"], d["logT_edges"], d["logn_edges"]
m, mr, mhi, n_halo = d["m_sum"], d["mr_sum"], d["mhi_sum"], d["n_halo"]
lam_c = np.sqrt(lam_e[1:] * lam_e[:-1])

usable = np.nonzero(lam_c >= THROTTLE_CLEAR)[0]
counts = n_halo[usable].astype(float)
best, cuts = None, None
for a in range(1, usable.size - 1):
    for b in range(a + 1, usable.size):
        g = (counts[:a].sum(), counts[a:b].sum(), counts[b:].sum())
        if min(g) <= 0:
            continue
        imb = max(g) / min(g)
        if best is None or imb < best:
            best, cuts = imb, [0, a, b, usable.size]
STATES = [(lam_e[usable[cuts[k]]], lam_e[usable[cuts[k + 1] - 1] + 1]) for k in range(3)]

fig, axes = plt.subplots(
    2, 3, figsize=(7.3, 4.9), sharex=True, sharey=True,
    gridspec_kw={"wspace": 0.05, "hspace": 0.06,
                 "left": 0.08, "right": 0.90, "bottom": 0.10, "top": 0.90})

pcm_r = pcm_h = None
for c, (lo, hi) in enumerate(STATES):
    sel = (lam_c >= lo) & (lam_c < hi)
    m_c, mr_c, mhi_c = m[sel].sum(0), mr[sel].sum(0), mhi[sel].sum(0)
    tot = m_c.sum()
    ok = m_c / max(tot, 1e-30) > MASS_FLOOR
    rmean = np.where(ok, mr_c / np.maximum(m_c, 1e-30), np.nan)
    xhi = np.where(ok, mhi_c / np.maximum(m_c, 1e-30), np.nan)

    pcm_r = axes[0, c].pcolormesh(logn_e, logT_e, rmean, cmap="Spectral_r",
                                  vmin=0.0, vmax=1.0, shading="flat")
    pcm_h = axes[1, c].pcolormesh(logn_e, logT_e, xhi, cmap="magma",
                                  norm=LogNorm(1e-5, 1.0), shading="flat")
    axes[0, c].set_title(
        rf"$\lambda_{{\rm Edd}} = {lo:.3f}$--${hi:.3f}$" "\n"
        rf"$N_{{\rm halo}} = {int(n_halo[sel].sum()):,}$", fontsize=9.0, pad=4)
    for r in (0, 1):
        axes[r, c].axvline(LOGN_SF_THRESH, color="0.15", lw=0.8,
                           ls=(0, (3.2, 2.2)), zorder=4,
                           path_effects=[pe.withStroke(linewidth=2.2,
                                                       foreground="white")])
        for sp in axes[r, c].spines.values():
            sp.set_linewidth(FRAME_LW)
        axes[r, c].tick_params(which="both", direction="in", top=True, right=True)

axes[0, 0].set_xlim(logn_e[0], logn_e[-1])
axes[0, 0].set_ylim(logT_e[0], logT_e[-1])
for c in range(3):
    axes[1, c].set_xlabel(r"$\log_{10} n_{\rm H}\ [{\rm cm^{-3}}]$")
for r in (0, 1):
    axes[r, 0].set_ylabel(r"$\log_{10} T\ [{\rm K}]$")
axes[0, 0].annotate(rf"$z = {float(d['z']):.2f}$", (0.04, 0.95),
                    xycoords="axes fraction", ha="left", va="top", fontsize=9.5)

for r, (pcm, lab) in enumerate(((pcm_r, r"$\langle r / R_{200}\rangle$"),
                                (pcm_h, r"$x_{\rm HI}$"))):
    pos = axes[r, 2].get_position()
    cax = fig.add_axes([0.91, pos.y0, 0.02, pos.y1 - pos.y0])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label(lab, fontsize=9.2, labelpad=4)
    cb.ax.tick_params(labelsize=8.2)

out = HERE / "fig21p_widephase"
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png")
print(f"[write] {out}.png  (states {STATES})", flush=True)
