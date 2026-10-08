#!/usr/bin/env python3
"""The mechanism in one container: the (n_H, T) phase diagram at three
accretion states.

Every panel is the same phase plane, at the native 0.05 dex tally. Columns
are three accretion states of the host black hole; three rows say where the
mass is, where the opacity is, and what the ionization state is.

Top row: gas mass fraction over ALL aperture gas, the standard weighting.
The bright ridge rightward of the star-formation density threshold (dashed
line, n_H = 0.107 cm^-3) is the effective-EoS phase, which holds the
majority of the central gas mass (median 0.68 of the aperture at z = 4.75);
its temperature there is the subgrid model's, not a physical one.

Middle row: the share of the sightline neutral column each bin supplies --
Aaron's path weighting, from los_column_vs_lambda.py -- normalized per panel
and drawn on the SAME colour scale as the mass row, so the two rows differ
only in what they weight by. That comparison is the row's point: the mass
ridge all but vanishes here, because EoS cells carry x_HI = 0 by convention,
and the opacity instead concentrates in the diffuse T ~ 10^4 K corner a
decade or more lower in density. Where the mass is and what blocks the
photons are not the same phase.

Per-panel normalization means this row shows the shape of the supply, not
its amount: the absolute collapse across states (per-halo diffuse N_HI
0.27x from the first state to the last, 40x over the full lambda range) is
printed at runtime and carried by fig21r, together with the diffuse N_H
rise (1.9x) that rules out evacuation. Both of those numbers are immune to the EoS
transparency convention; the raw N_H is not, since ~96% of the traversed
total sits in the EoS ridge.

The bottom row's stationarity claim applies to the SOLVED side, left of the
threshold, and that is where the mechanism argument runs. Right of the
threshold the three columns visibly differ -- the dense non-EoS gas of the
top third is far more ionized -- which is not a contradiction but the AGN
directly ionizing dense gas, and the middle row shows the complement: once
the diffuse corner is gone, what little blocking remains comes from that
dense feedback-heated material.

Bottom row: x_HI of the non-EoS gas only. EoS cells are excluded from the
thermochemistry update entirely, so their neutral fraction is exactly zero
by construction, not by solution -- colouring them as data would dress a
convention up as physics. Cells where the EoS phase dominates the mass are
overlaid in flat grey instead: transparent by construction, not modeled.
This row is a nearly stationary ionization-equilibrium surface: x_HI is set
by (T, n) and barely responds to the accretion state, so the top row is gas
being pushed across a fixed surface. Of the displaced mass, 73-74% lands in
the photoionization-equilibrium band (T = 10^4.1-10^4.6 K) at every
redshift measured (73.0/73.8/73.8% at z = 5.99/5.00/4.75), the signature of
an ionization front rather than of shocks or thermal feedback, which take
the remaining quarter to T > 10^4.6 K.

Caption numbers: rightward of the threshold only 2.6% of the dense cells
escape the SFR > 0 cut (feedback-heated, 98.4% at T > 10^4.5 K), carrying
1.3% of the aperture's non-EoS mass. The mass rows' aperture is 0.25 R200;
the path-weighted row integrates star -> R200, because that is the path the
photons take.

Columns are equal-population thirds of the accretion-rate distribution above
THROTTLE_CLEAR, computed from the cube's own halo counts rather than chosen:
bracketing the fitted f_esc break would make the column edges depend on the
very quantity the figure is about, and any column reaching below
THROTTLE_CLEAR would be built from a sample the pressure criterion has
already filtered. Equal populations also give the three maps comparable shot
noise, which matters when the argument is that the bottom row looks the same.

Non-EoS cube from gas_tn_grid_allz.py, EoS cube from gas_tn_eos_grid_allz.py
(wider density range; the first columns coincide bin-for-bin). Halos
10^10.5-11.5 Msun, gas within 0.25 R200, Mdot/MdotBondi > 0.95.
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, ListedColormap

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
TEXTFIG = Path("/home/yuanbian/project/LyC/text/fig")
sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")

REF_SNAP = 121
FRAME_LW = 1.45
THROTTLE_CLEAR = 0.022
# log10 of the star-formation density threshold (PhysDensThresh = 0.2326 h^2
# = 0.1065 cm^-3 physical), the model boundary that separates the solved
# phase from the effective-EoS phase.
LOGN_SF_THRESH = -0.973
MASS_VMIN, MASS_VMAX = 1e-7, 1e-2
HI_VMIN, HI_VMAX = 1e-5, 1.0
# x_HI is a ratio, so its noise is set by the sparser of the two sums; blank
# cells holding less than this fraction of the column's non-EoS mass.
XHI_MASS_FLOOR = 3e-7
EOS_GREY = "#c8c8c8"


def dress(ax):
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="white")
    ax.tick_params(which="major", length=4.6, width=1.05)
    ax.tick_params(which="minor", length=2.5, width=0.75)
    for sp in ax.spines.values():
        sp.set_color("black")
        sp.set_linewidth(FRAME_LW)


plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 10.0, "axes.labelsize": 10.4,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "axes.linewidth": FRAME_LW, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": False, "ytick.right": False,
    "savefig.dpi": 360, "pdf.fonttype": 42, "ps.fonttype": 42,
})

d = dict(np.load(DATA / f"gas_tn_grid_f05_snap{REF_SNAP:03d}.npz"))
lam_e, logT_e, logn_e = d["lam_edges"], d["logT_edges"], d["logn_edges"]
m, mhi = d["m_sum"], d["mhi_sum"]
n_halo = d["n_halo"]
lam_c = np.sqrt(lam_e[1:] * lam_e[:-1])

# EoS cube: wider density axis whose leading columns coincide bin-for-bin
# with the non-EoS grid. Optional so the figure still renders (top row then
# showing only the solved phase) while the EoS scan is running.
eos_f = DATA / f"gas_tn_grid_f05_eos_snap{REF_SNAP:03d}.npz"
if eos_f.exists():
    de = dict(np.load(eos_f))
    logn_eos_e = de["logn_edges"]
    assert np.allclose(logn_eos_e[: logn_e.size], logn_e)
    assert np.allclose(de["logT_edges"], logT_e)
    m_eos = de["m_sum"]
else:
    print(f"[warn] {eos_f.name} not found -- top row shows non-EoS gas only",
          flush=True)
    logn_eos_e = logn_e
    m_eos = np.zeros_like(m)

# Shared plotting grid: the union in density (EoS axis is the wider one).
n_all = logn_eos_e.size - 1
n_non = logn_e.size - 1


def widen(a):
    """Pad a (lambda, T, n_non) array with zeros out to the EoS density axis."""
    out = np.zeros(a.shape[:2] + (n_all,))
    out[:, :, :n_non] = a
    return out


m_wide = widen(m)
mhi_wide = widen(mhi)
m_all = m_wide + m_eos


# Display rebin factor. 1 = the native 0.05 dex tally. A 2x2 rebin to
# 0.1 dex was used while the path cube was sampled at 128 rays/halo and
# rendered as speckle; at 1024 rays/halo the native grid carries itself and
# the coarsening only costs resolution.
REBIN = 1


def rebin(a, f=REBIN):
    """Sum f x f blocks of the trailing (T, n) axes."""
    if f == 1:
        return a
    s = a.shape
    return a.reshape(s[:-2] + (s[-2] // f, f, s[-1] // f, f)).sum(axis=(-3, -1))


m_wide = rebin(m_wide)
mhi_wide = rebin(mhi_wide)
m_eos = rebin(m_eos)
m_all = rebin(m_all)
logT_e = logT_e[::REBIN]
logn_eos_e = logn_eos_e[::REBIN]

# Split the bins above THROTTLE_CLEAR into three near-equal halo populations
# (search all split-point pairs; lambda falls steeply enough that snapping a
# cumulative distribution at 1/3 and 2/3 lands badly).
usable = np.nonzero(lam_c >= THROTTLE_CLEAR)[0]
counts = n_halo[usable].astype(float)
best, cuts = None, None
for a in range(1, usable.size - 1):
    for b in range(a + 1, usable.size):
        g = (counts[:a].sum(), counts[a:b].sum(), counts[b:].sum())
        if min(g) <= 0:
            continue
        imbalance = max(g) / min(g)
        if best is None or imbalance < best:
            best, cuts = imbalance, [0, a, b, usable.size]
print(f"[split] column populations balanced to max/min = {best:.2f}", flush=True)
STATES = []
for k in range(3):
    idx = usable[cuts[k]:cuts[k + 1]]
    if idx.size:
        STATES.append((lam_e[idx[0]], lam_e[idx[-1] + 1]))

# Path-weighted phase tallies from los_column_vs_lambda.py. Same lambda bins
# and the same (log T, log n) grid as the EoS cube above, bin for bin.
#
# This is the row Aaron's note asks for. The mass row says where the gas is;
# this one says which phase actually supplies the neutral column the escaping
# photons have to cross, tallied along rays from the stars and weighted by
# each star's ionizing output rather than by cell mass or volume.
#
# Two differences from the mass rows, both deliberate and neither hidden:
# the tally runs over rays from the stars out to R200 rather than over the
# 0.25 R200 aperture, because that is the path the photons take; and it uses
# 1000 halos per lambda bin rather than the full population, which is ample
# for a normalized 2D distribution.
PATH_FILE = DATA / "los_columns_vs_lambda_snap121.npz"
dp = dict(np.load(PATH_FILE))
assert np.allclose(dp["ph_logT_edges"][::REBIN], logT_e)
assert np.allclose(dp["ph_logn_edges"][::REBIN], logn_eos_e)
assert np.allclose(dp["lam_edges"], lam_e)
ph_nhi = rebin(dp["ph_NHI"])
ph_nh = rebin(dp["ph_NH"])
ph_nhalo = dp["ph_nhalo"]
_nc = 0.5 * (logn_eos_e[1:] + logn_eos_e[:-1])
# Keep any bin whose LEFT edge is below the threshold. By bin center, the
# rebinned 0.1 dex bin straddling the threshold (whose center lands just
# above it) was dropped whole, and the neutral corner's peak sits against
# the threshold: the dropped share jumped from 1.8% to 10.7%. EoS cells
# tally zero N_HI, so a straddling bin's signal is sub-threshold gas anyway.
SOLVED_N = logn_eos_e[:-1] < LOGN_SF_THRESH
print(f"[path] {int(ph_nhalo.sum()):,} halos in the path-weighted cube; "
      f"{100 * ph_nhi[:, :, ~SOLVED_N].sum() / ph_nhi.sum():.2f}% of its N_HI "
      f"lies above the SF threshold and is dropped", flush=True)

# Per-halo mean cubes, reported for the record even though the rows below
# are drawn as per-panel fractions. The path sample caps at 1000 halos per
# lambda bin while the population does not, so a state's mean is the
# population-weighted (n_halo) average of the per-bin sample means.
def state_mean(cube3d, sel):
    per_bin = cube3d[sel] / ph_nhalo[sel, None, None]
    return (n_halo[sel, None, None] * per_bin).sum(axis=0) / n_halo[sel].sum()


nh_sums, nhi_sums = [], []
for lo, hi in STATES:
    sel = (lam_c >= lo) & (lam_c < hi) & (ph_nhalo > 0)
    nh_sums.append(state_mean(ph_nh, sel).sum())
    nhi_sums.append(state_mean(ph_nhi, sel)[:, SOLVED_N].sum())
print("[path] per-halo N_H by state: "
      + "  ".join(f"{v:.3e}" for v in nh_sums)
      + f"  (last/first = {nh_sums[-1]/nh_sums[0]:.2f})", flush=True)
print("[path] per-halo diffuse N_HI by state: "
      + "  ".join(f"{v:.3e}" for v in nhi_sums)
      + f"  (last/first = {nhi_sums[-1]/nhi_sums[0]:.4f})", flush=True)


fig, axes = plt.subplots(
    3, 3, figsize=(7.05, 6.65), sharex=True, sharey=True,
    gridspec_kw={"wspace": 0.06, "hspace": 0.06,
                 "left": 0.083, "right": 0.905, "bottom": 0.072, "top": 0.925})

pcm_m = pcm_p = pcm_h = None
for c, (lo, hi) in enumerate(STATES):
    sel = (lam_c >= lo) & (lam_c < hi)
    m_all_c = m_all[sel].sum(axis=0)          # (T, n) all gas
    m_non_c = m_wide[sel].sum(axis=0)         # (T, n) solved phase
    m_eos_c = m_eos[sel].sum(axis=0)
    mhi_c = mhi_wide[sel].sum(axis=0)
    tot = m_all_c.sum()
    tot_non = m_non_c.sum()
    nh = int(n_halo[sel].sum())

    frac_m = np.where(m_all_c > 0, m_all_c / tot, np.nan)
    frac_h = np.where(m_non_c / max(tot_non, 1e-30) > XHI_MASS_FLOOR,
                      mhi_c / np.maximum(m_non_c, 1e-30), np.nan)
    # Middle row: the share of the sightline neutral column each bin supplies,
    # normalized per panel exactly as the mass row above it and drawn on the
    # same colour scale, so the two rows differ only in what they weight by.
    ph_c = ph_nhi[sel].sum(axis=0)
    frac_p = np.where(ph_c > 0, ph_c / max(ph_c.sum(), 1e-30), np.nan)

    pcm_m = axes[0, c].pcolormesh(logn_eos_e, logT_e, frac_m, cmap="viridis",
                                  norm=LogNorm(MASS_VMIN, MASS_VMAX),
                                  shading="flat")
    pcm_p = axes[1, c].pcolormesh(logn_eos_e, logT_e, frac_p, cmap="viridis",
                                  norm=LogNorm(MASS_VMIN, MASS_VMAX),
                                  shading="flat")
    # The panel is normalized to its own total, so the absolute collapse
    # across the columns is invisible by construction; this number is the
    # per-halo diffuse neutral column the panel's shares are shares OF.
    axes[1, c].annotate(
        rf"$\langle N_{{\rm HI}}^{{\rm LOS}}\rangle"
        rf" = {nhi_sums[c] / 1e19:.1f}\times10^{{19}}\,{{\rm cm^{{-2}}}}$",
        (0.965, 0.045), xycoords="axes fraction", ha="right", va="bottom",
        fontsize=8.2, color="0.15",
        path_effects=[pe.withStroke(linewidth=2.6, foreground="white")])
    pcm_h = axes[2, c].pcolormesh(logn_eos_e, logT_e, frac_h, cmap="magma",
                                  norm=LogNorm(HI_VMIN, HI_VMAX),
                                  shading="flat")
    # Flat grey where the EoS phase dominates the cell's mass: its x_HI is
    # zero by construction (the thermochemistry update skips it), so there is
    # no data to colour there.
    eos_dom = (m_eos_c > m_non_c) & (m_eos_c / max(tot, 1e-30) > XHI_MASS_FLOOR)
    if eos_dom.any():
        grey = np.ma.masked_where(~eos_dom, np.ones_like(m_eos_c))
        axes[2, c].pcolormesh(logn_eos_e, logT_e, grey,
                              cmap=ListedColormap([EOS_GREY]),
                              vmin=0, vmax=1, shading="flat", zorder=2.5)

    axes[0, c].set_title(
        rf"$\lambda_{{\rm Edd}} = {lo:.3f}$--${hi:.3f}$" "\n"
        rf"$N_{{\rm halo}} = {nh:,}$", fontsize=9.0, pad=4)
    for r in (0, 1, 2):
        # The star-formation density threshold: a model boundary, not a
        # physical feature. Everything rightward of it in the top row is the
        # effective-EoS phase (plus the 2.6% of dense cells feedback heating
        # keeps off the EoS).
        axes[r, c].axvline(LOGN_SF_THRESH, color="0.15", lw=0.9,
                           ls=(0, (3.2, 2.2)), zorder=4,
                           path_effects=[pe.withStroke(linewidth=2.4,
                                                       foreground="white")])
        dress(axes[r, c])

for c in range(3):
    axes[2, c].set_xlabel(r"$\log_{10} n_{\rm H}\ [{\rm cm^{-3}}]$")
for r in (0, 1, 2):
    axes[r, 0].set_ylabel(r"$\log_{10} T\ [{\rm K}]$")

for r, (pcm, lab) in enumerate((
        (pcm_m, "gas mass fraction"),
        (pcm_p, r"share of $N_{\rm HI}^{\rm LOS}$"),
        (pcm_h, r"$x_{\rm HI}$"))):
    pos = axes[r, 2].get_position()
    cax = fig.add_axes([0.915, pos.y0, 0.022, pos.y1 - pos.y0])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_label(lab, fontsize=9.2, labelpad=4)
    cb.ax.tick_params(labelsize=8.2)
    cb.outline.set_linewidth(0.8)

axes[0, 0].annotate(rf"$z = {float(d['z']):.2f}$", (0.955, 0.945),
                    xycoords="axes fraction", ha="right", va="top",
                    fontsize=9.6, color="0.15",
                    path_effects=[pe.withStroke(linewidth=2.6,
                                                foreground="white")])

out = HERE / "fig21p_phase_triptych"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}")
fig.savefig(TEXTFIG / f"{out.name}.pdf")
print(f"[write] {out}.pdf   (EoS cube: {eos_f.exists()})", flush=True)
