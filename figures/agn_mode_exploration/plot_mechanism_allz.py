#!/usr/bin/env python3
"""The mechanism figure: what actually changes in the LyC-blocking gas.

Three panels, read top to bottom as eliminate / eliminate / what is left:

  log n_H              flat            the gas was not evacuated
  cold mass fraction   falls by ~1/3   the gas was not heated out of the cold phase
  x_HI of the cold gas falls ~100x     the gas that stayed cold was ionized in place

Same halos and same aperture throughout: every halo in 10^10.5-11.5 Msun whose
black hole the pressure criterion left untouched (Mdot/MdotBondi > 0.95), gas
within 0.25 R200, excluding the star-forming (effective-EoS) phase. Density is
measured on the same non-EoS gas as the ionization, so the top panel is a
statement about the medium the bottom panel is about, not about the halo's
total gas. One median curve per snapshot, colored by redshift, no matching and
no subsampling.

Panels 1 and 3 come from gas_props_allz.py, panel 2 from gas_phase_allz.py.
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

# Physical hydrogen number density from the stored code-unit density.
H_FRAC, M_P = 0.76, 1.6726e-24
RHO_CGS = 1.989e43 / 3.085678e21**3
HPAR = 0.6766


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

fig, (ax_n, ax_f, ax_x) = plt.subplots(
    3, 1, figsize=(3.9, 6.15), sharex=True,
    gridspec_kw={"height_ratios": [1.0, 1.0, 1.0], "hspace": 0.0,
                 "left": 0.205, "right": 0.965, "bottom": 0.078, "top": 0.905})

xe = np.logspace(-2.6, -0.3, 26)
xc = np.sqrt(xe[1:] * xe[:-1])


def percentile_curves(lam, v):
    """Median and the 16-84 range per lambda bin."""
    out = np.full((3, xc.size), np.nan)
    for i, (a_, b_) in enumerate(zip(xe[:-1], xe[1:])):
        m = (lam >= a_) & (lam < b_)
        if m.sum() >= MIN_IN_BIN:
            out[:, i] = np.percentile(v[m], [16, 50, 84])
    return out


def draw(ax, lam, v, col):
    """Median line per lambda bin."""
    _, med, _ = percentile_curves(lam, v)
    ok = np.isfinite(med)
    if ok.sum() < 2:
        return
    ax.plot(xc[ok], med[ok], color=col, lw=LINE_LW,
            path_effects=outline(), zorder=3)


zs = []
for s in SNAPS:
    f_props = DATA / f"gas_props_allhalos_snap{s:03d}.npz"
    f_phase = DATA / f"gas_phase_allhalos_snap{s:03d}.npz"
    if not (f_props.exists() and f_phase.exists()):
        print(f"missing data for snap{s:03d}", flush=True)
        continue
    dp = np.load(f_props)
    dq = np.load(f_phase)
    z = float(dp["z"])
    zs.append(z)
    col = cmap(norm(z))

    # n_H, from the same non-EoS gas the ionization panels are measured on.
    # Plotted on log axes, so the values themselves are passed and the
    # median is taken in linear space. Median commutes with log, so this is
    # identical to the previous median-of-log10 -- only the axis changed.
    c = np.log10(H_FRAC * RHO_CGS * HPAR**2 / M_P) + 3.0 * np.log10(1.0 + z)
    draw(ax_n, dp["lam"], 10.0 ** (dp["logdens_noneos"] + c), col)
    draw(ax_f, dq["lam"], dq["f_cold"], col)
    draw(ax_x, dq["lam"], np.maximum(dq["xhi_cold"], XFLOOR), col)

if not zs:
    raise SystemExit("run gas_props_allz.py and gas_phase_allz.py first")

for ax in (ax_n, ax_f, ax_x):
    ax.set_xscale("log")
    ax.set_xlim(xe[0], xe[-1])
    dress(ax)

ax_n.set_yscale("log")
ax_n.set_ylabel(r"$n_{\rm H}\ [{\rm cm^{-3}}]$")
ax_n.tick_params(labelbottom=False)
ax_f.set_ylabel("Cold Mass Fraction")
ax_f.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
ax_f.tick_params(labelbottom=False)
ax_x.set_yscale("log")
ax_x.set_ylabel(r"$x_{\rm HI}$   (cold gas)")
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

out = HERE / "fig21m_mechanism_allz"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf", flush=True)
