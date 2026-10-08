#!/usr/bin/env python3
"""fig21j (all z): nuclear concentration of recent star formation vs
accretion rate, one curve per snapshot, in the fig21c house style.

Top: aggregate f_nuc = [sum of M_star^young within 1 BH_Hsml of the BH,
over all band halos at this lambda] / [sum of M_star^young over the whole
halo, same halos] -- a mass-weighted budget share, not a per-halo average.
The aperture is each snapshot's own median BH_Hsml (the BH_Density kernel
scale), not a fixed 1 kpc, which drifts away from "the black hole's own
accretion scale" at higher z.

f_nuc alone is a ratio and cannot show whether the absolute nuclear photon
supply is growing, so the middle panel gives the nuclear star formation
rate itself, in Msun/yr, summed directly from the StarFormationRate of gas
cells inside the same aperture -- the same quantity and units as GroupSFR,
just restricted to the nucleus. No ratio, no proxy.

Restricted to pressure-unsuppressed black holes (Mdot/MdotBondi > 0.95), as
in fig21g-j. Attached strip: N_halo per bin, same convention as fig21c's
mass-grid panels.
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
sys.path.insert(0, str(Path("/home/yuanbian/project/LyC/code/analysis")))
from lyc_plot_style import redshift_cmap_norm  # noqa: E402

SNAPS = (57, 74, 92, 97, 111, 116, 121)

FRAME_LW = 1.45
PANEL_GRID = "#e3e7ee"
LINE_LW = 2.65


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
    "lines.solid_capstyle": "round", "savefig.dpi": 360,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

cmap, norm = redshift_cmap_norm()

fig, (ax, axs, axn) = plt.subplots(
    3, 1, figsize=(3.9, 5.15), sharex=True,
    gridspec_kw={"height_ratios": [1.0, 0.62, 0.36], "hspace": 0.0,
                 "left": 0.185, "right": 0.965, "bottom": 0.095, "top": 0.885})

any_data = False
zs_plotted = []
for s in SNAPS:
    f = DATA / f"nuclear_conc_binned_snap{s:03d}_hsmlap.npz"
    if not f.exists():
        print(f"missing: {f}", flush=True)
        continue
    d = np.load(f)
    z = float(d["z"])
    zs_plotted.append(z)
    edges = d["lam_edges"]
    xc = np.sqrt(edges[1:] * edges[:-1])
    color = cmap(norm(z))
    okg = np.isfinite(d["agg"])
    if okg.sum() >= 2:
        ax.plot(xc[okg], d["agg"][okg], color=color, lw=LINE_LW,
                path_effects=outline(), zorder=3)
        any_data = True
    okn = d["n_halo"] > 0
    if okn.sum() >= 2:
        axn.plot(xc[okn], d["n_halo"][okn], color=color, lw=2.0,
                 path_effects=outline(lw=2.0), zorder=3)

    fs = DATA / f"nuclear_sfr_binned_snap{s:03d}.npz"
    if fs.exists():
        ds = np.load(fs)
        xc_sfr = np.sqrt(ds["lam_edges"][1:] * ds["lam_edges"][:-1])
        med_sfr = ds["med_sfr_nuc"]
        oks = np.isfinite(med_sfr) & (med_sfr > 0)
        if oks.sum() >= 2:
            axs.plot(xc_sfr[oks], med_sfr[oks], color=color, lw=LINE_LW,
                     path_effects=outline(), zorder=3)

if not any_data:
    raise SystemExit("no per-snapshot data found -- run nuclear_concentration_allz.py first")

ax.set_xscale("log")
ax.set_xlim(edges[0], edges[-1])
ax.set_ylim(0.02, 0.92)
ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
ax.set_ylabel(r"$f_{\rm nuc}$")
ax.tick_params(labelbottom=False)
dress(ax)

axs.set_yscale("log")
axs.set_ylabel("median nuclear SFR\n" r"[M$_\odot\,$yr$^{-1}$]", fontsize=9.6)
axs.tick_params(labelbottom=False)
dress(axs)

axn.set_yscale("log")
axn.set_ylabel(r"$N_{\rm halo}$", fontsize=9.6)
axn.set_xlabel(r"$\lambda_{\rm Edd}$")
axn.axhline(30, color="0.55", lw=0.7, ls=":", zorder=1)
dress(axn)

# Colorbar flush against the top of the main panel (zero gap), cropped to
# the redshift range actually plotted (4.75-8.90) rather than the full
# 5-15 house scale, matching fig21c's convention.
zlo, zhi = min(zs_plotted) - 0.15, max(zs_plotted) + 0.15
pos = ax.get_position()
cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.028])
cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
cbar.ax.set_xlim(zlo, zhi)
z_ticks = list(range(int(np.ceil(zlo)), int(np.floor(zhi)) + 1))
cbar.set_ticks(z_ticks)
cbar.set_ticklabels([str(t) for t in z_ticks])
cbar.ax.xaxis.set_ticks_position("top")
cbar.ax.xaxis.set_label_position("top")
cbar.ax.tick_params(labelsize=8.6)
cbar.set_label("Redshift", labelpad=3, fontsize=9.4)

out = HERE / "fig21j_nuclear_concentration_allz_hsmlap"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf")
