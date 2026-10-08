#!/usr/bin/env python3
"""The (lambda_Edd, T) plane, coloured by density and by neutral fraction.

Both panels share the same axes: accretion rate across, gas temperature up.
Nothing is held fixed and nothing is sliced away -- the density dimension of
the measured cube is marginalised over (mass-weighted), so every cell that was
measured contributes to both maps.

  left   colour = n_H     where the gas sits in density
  right  colour = x_HI    how neutral that same gas is

Read a row left to right. The temperature is fixed by construction along a
row, and the left panel shows whether the density changed too. Where the left
panel's colour holds and the right panel's darkens, gas at unchanged
temperature and unchanged density lost its neutral hydrogen, which neither
heating (it would move gas up a row) nor evacuation (the left panel would
change) can produce.

Measured over non-EoS gas within 0.25 R200 of every 10^10.5-11.5 Msun halo
whose black hole the pressure criterion left untouched. No temperature
threshold is chosen anywhere.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")

REF_SNAP = 121
FRAME_LW = 1.45
MASS_FLOOR_FRAC = 2e-5   # of the cube's total mass, below which a cell is blank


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

d = dict(np.load(DATA / f"gas_tn_grid_f05_snap{REF_SNAP:03d}.npz"))
lam_e, logT_e, logn_e = d["lam_edges"], d["logT_edges"], d["logn_edges"]
m, mhi = d["m_sum"], d["mhi_sum"]
floor = MASS_FLOOR_FRAC * m.sum()

# Marginalise the density axis, mass-weighted, into the (lambda, T) plane.
logn_c = 0.5 * (logn_e[1:] + logn_e[:-1])
m_tn = m.sum(axis=2)
with np.errstate(divide="ignore", invalid="ignore"):
    logn_tn = np.where(m_tn > floor,
                       (m * logn_c[None, None, :]).sum(axis=2)
                       / np.maximum(m_tn, 1e-30), np.nan)
    xhi_tn = np.where(m_tn > floor, mhi.sum(axis=2) / np.maximum(m_tn, 1e-30), np.nan)
    logxhi_tn = np.log10(np.where(xhi_tn > 0, xhi_tn, np.nan))

fig, (axL, axR) = plt.subplots(
    1, 2, figsize=(7.05, 3.15), sharey=True,
    gridspec_kw={"wspace": 0.085, "left": 0.088, "right": 0.975,
                 "bottom": 0.155, "top": 0.775})

pcm_n = axL.pcolormesh(lam_e, logT_e, logn_tn.T, cmap="viridis", shading="flat")
pcm_x = axR.pcolormesh(lam_e, logT_e, logxhi_tn.T, cmap="magma",
                       vmin=-5.0, vmax=0.0, shading="flat")

for ax, pcm, lab in ((axL, pcm_n, r"$\log_{10} n_{\rm H}\ [{\rm cm^{-3}}]$"),
                     (axR, pcm_x, r"$\log_{10} x_{\rm HI}$")):
    ax.set_xscale("log")
    ax.set_xlabel(r"$\lambda_{\rm Edd}$")
    dress(ax)
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0, pos.y1 + 0.055, pos.width, 0.036])
    cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
    cb.set_label(lab, labelpad=3, fontsize=9.4)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(labelsize=8.4)
    cb.outline.set_linewidth(0.8)

axL.set_ylabel(r"$\log_{10} T\ [{\rm K}]$")

out = HERE / "fig21n_lambda_T_plane"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf  (z={float(d['z']):.2f})", flush=True)
