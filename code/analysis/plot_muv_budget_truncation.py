#!/usr/bin/env python3
"""The escaped-budget handover in observational coordinates.

Share of the escaped LyC budget supplied by galaxies brighter than a given
dust-attenuated M_UV, as a function of cosmic time. The vertical axis is the
cumulative share running from the faint end (bottom) to the bright end (top),
so a horizontal cut at height y is answered by the colour at that point: the
M_UV of the galaxies delivering that part of the budget.

2026-08-19 redesign (Aaron's request on the four-band version): the four
hand-picked M_UV intervals are replaced by a fine colour field keyed to M_UV
with a colourbar on the right, plus thin black iso-M_UV contours at
M_UV = -21 ... -16 with inline labels on -19 and -17. The two contours that
carried the old band boundaries (-19, -17) are still drawn explicitly, so the
earlier figure is a strict subset of this one.

The fill is built from the same cumulative shares the contours are, via
fill_between over a fine ladder of M_UV levels, rather than from contourf on
an inverted field. That keeps every boundary numerically exact and sidesteps
the plateau at frac_fainter == 1 that the bright end develops at high z.

The quantile magnitudes M_UV^{50/80/90} are not drawn but are still written
to the summary sidecar, alongside the share at each contour level.

Reuses the binned M_UV budget from the muv_xiion cache (no recomputation).
"""

from __future__ import annotations

import argparse
import io
import re
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable

from plot_global_emissivity_overview import cosmic_time_gyr

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
# 2026-07-26: follow the dust-free switch. This script consumes the cache
# produced by plot_muv_xiion_observational_axis.py, so it was missed when
# that script was migrated and kept reading the old dtm cache.
CACHE = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series" / "muv_xiion_observational_axis_dustfree.npz"

# 2026-08-14: 080/086/097/102/106/116 REINSTATED. They were dropped for a
# ~5-15x Ndot_int/L_1500 offset attributed to the gid join, on the V2 subfind
# path (080/097/116) or the pre-newgc catalogs (086/102/106).
# _diag_muv_ion_join.py, which measures the join directly via each halo's
# Ndot_bpass (muv_*.hdf5) against Ndot_int (ion_*.hdf5) rather than through
# any M_UV binning, now finds all six join-consistent: median ratio 0.837-
# 0.840, >2x-deviation fraction 3.8-4.3%, indistinguishable from every other
# snapshot in the figure (48-116 all land in the same range). Whatever
# produced the collapsing faint-side share, it was not this.
# 126/136 stay out for the unrelated, still-unresolved reason: dwarf backfill
# incomplete, missing faint halos biasing the faint-side share low by ~6x
# (0.02 vs 0.13 at z=4.75). Re-add after the backfill merge + muv refresh.
BAD_MUV_SNAPS = (126, 136)

# Iso-M_UV contours, and the subset that carries an inline label. Aaron's
# list. -21 runs into the top frame above z ~ 10, which is the real statement
# that no galaxy brighter than -21 exists there, not a rendering artefact.
MUV_CONTOURS = (-21.0, -20.0, -19.0, -18.0, -17.0, -16.0)
LABELLED_CONTOURS = (-19.0, -17.0)
# Fractional position along the x axis for each inline label, tuned to sit in
# open sky between neighbouring contours.
LABEL_X_FRAC = {-19.0: 0.27, -17.0: 0.55}

# Colour field limits. Everything brighter than MUV_BRIGHT or fainter than
# MUV_FAINT is a saturated extend colour; together those occupy roughly the
# top and bottom 2 per cent of the panel at every epoch.
MUV_BRIGHT = -22.0
MUV_FAINT = -16.0
# Ladder spacing of the fill. 0.5 matches the native cache binning and reads
# as discrete steps; 0.1 reads as a continuous ramp.
FILL_STEP = 0.5
CMAP_NAME = "viridis_r"

# --- M_halo companion panel (2026-08-22, Aaron: "add panel for M_halo, as I
# think this is complementary to Fig 9") ------------------------------------
# Same construction as the M_UV panel, with the colour axis carrying the halo
# mass of the sources instead of their dust-attenuated magnitude. The panel is
# the full budget distribution whose 16/50/84 horizontal cuts are exactly the
# three white curves in the M_halo row of Fig. 9, which only shows those three
# percentiles. It also puts the intrinsic handover next to the observed one,
# a comparison the surrounding text asserts but no figure currently shows.
#
# Picking the source is NOT free: the three candidates disagree on what counts
# as an escaped photon, and the gap is 12-16 per cent of the budget.
#   fig7 (property_escape_sweep_grid): F_ESC_CLOUD * Ndot_int * f_esc.
#        No Ndot_outside, no outside_only group. Holds 84-88% of the budget.
#   fig9 (fig5_fig6_catalog_style):    + Ndot_outside, still no outside_only.
#        Holds 87-99%, worst at high z where outside_only is 13% of the total.
#   full (build_mhalo_budget_cache):   everything, all 14 snapshots. This is
#        the definition Section 2 mandates for photon-budget figures, and the
#        one the M_UV panel above already uses.
# Use "full". The other two stay reachable so the discrepancy stays auditable,
# and because fig9 is what Fig. 9 itself is drawn from.
#
# The difference is not a binning artefact: rebinning fig9's 0.025 dex
# histogram onto fig7's 0.18 dex grid reproduces fig9, not fig7. At z = 4.75
# the share of the budget below 10^11 Msun is 0.307 under fig9's definition
# against 0.243 under fig7's.
MHALO_CACHES = {
    "full": (
        ROOT / "figures" / "_intermediate_cache" / "multi_z"
        / "fig5_fig6_catalog_style_v8_dustfree_outcorr_all15.npz"
    ),
    "fig9": (
        ROOT / "figures" / "_intermediate_cache" / "multi_z"
        / "fig5_fig6_catalog_style_v6_fig5_extra074_102_106_111_131_all14.npz"
    ),
    "fig7": (
        ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
        / "property_escape_sweep_grid_mstar_masked_dustfree_v3_all14.npz"
    ),
}
MHALO_CACHE_KEYS = {
    "full": ("q_logmhalo_edges", "_mhalo_hist_esc"),
    "fig9": ("q_logmhalo_edges", "_mhalo_hist_esc"),
    "fig7": ("mhalo_edges", "_mhalo_sum_esc"),
}
# Integer dex, the natural analogue of the M_UV panel's integer magnitudes.
# 12 runs into the top frame above z ~ 9, the same true statement the -21
# contour makes there: no halo that massive exists yet.
MHALO_CONTOURS = (9.0, 10.0, 11.0, 12.0)
MHALO_LABELLED = (10.0, 11.0)
MHALO_LABEL_X_FRAC = {10.0: 0.30, 11.0: 0.62}
# Limits chosen on the same rule as the M_UV pair: the saturated extend
# regions hold about the outer 2 per cent. Budget-weighted 2/98 per cent
# points run 8.40-9.28 and 9.74-12.41 dex across the 14 snapshots.
MHALO_LO = 8.5
MHALO_HI = 12.5
MHALO_FILL_STEP = 0.25
# Not the reversed map used for M_UV: there the bright end is the low end of
# the ladder, here the massive end is the high end, and both should come out
# yellow at the top of the panel.
MHALO_CMAP_NAME = "viridis"

FIG_W = 3.35  # starting width, refined by the calibration in render()
FIG_H = 3.05
# Two stacked panels sharing one redshift axis. Kept at \columnwidth rather
# than promoted to a figure*, so the float placement in main.tex is unchanged.
FIG_H_STACKED = 5.05
# The colourbar and its labels overflow the figure box, so the tight-cropped
# PDF is wider than FIG_W. Both this figure and the one below are placed at
# \columnwidth, so matching their rendered font size means matching their
# cropped widths. 2026-08-19: without this the colourbar silently shrank every
# label in the panel by 8 per cent relative to the neighbouring figure.
TARGET_PDF_WIDTH_PT = 249.39  # fig_muv_xiion_observational_axis.pdf
PAD_INCHES = 0.025

Z_TICKS = (5, 6, 7, 8, 10, 12, 15)
GYR_TICKS = (0.3, 0.5, 0.7, 1.0, 1.3)
FRAME_LW = 1.45
CONTOUR_LW = 0.75
LABEL_FONTSIZE = 8.2

# Variants written by --variants, for picking the final look. Previews only:
# they never touch text/fig.
VARIANTS = tuple(
    (step, cmap)
    for cmap in ("magma_r", "viridis_r", "cividis_r")
    for step in (0.5, 0.1)
)


def setup_style() -> None:
    # Matched to fig6_style_photon_percentiles_catalog (2026-08-09 request):
    # same fonts, frame weight, tick convention, high-z-on-the-left redshift
    # axis, and t [Gyr] secondary axis on top.
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            # 2026-08-11: scaled to match fig_muv_xiion_observational_axis.pdf
            # (12.39pt effective at \columnwidth). Do not change the figure
            # width without rescaling these.
            "font.size": 13.10,
            "axes.labelsize": 14.01,
            "xtick.labelsize": 12.05,
            "ytick.labelsize": 12.05,
            "legend.fontsize": 11.00,
            "axes.linewidth": FRAME_LW,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "legend.frameon": False,
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_shares():
    """Return (z, x, edges, frac_fainter, sum_esc, totals).

    frac_fainter[i, j] is the share of snapshot i's escaped budget supplied by
    galaxies fainter than edges_bright_side[j].
    """
    d = np.load(CACHE)
    z = np.asarray(d["redshift"], dtype=float)
    snaps = np.asarray(d["snaps"], dtype=int)
    edges = np.asarray(d["muv_edges"], dtype=float)  # ascending M_UV (bright -> faint)
    sum_esc = np.asarray(d["sum_esc"], dtype=float)  # (n_z, n_bins)
    keep = ~np.isin(snaps, BAD_MUV_SNAPS)
    dropped = sorted(int(s) for s in snaps[~keep])
    if dropped:
        print(f"[skip] excluded snaps: {dropped}", flush=True)
    z, sum_esc = z[keep], sum_esc[keep]
    order = np.argsort(z)
    z, sum_esc = z[order], sum_esc[order]
    x = -cosmic_time_gyr(z)  # low z on the left, cosmic time increasing right

    totals = np.sum(sum_esc, axis=1, keepdims=True)
    frac_fainter = np.cumsum(sum_esc[:, ::-1], axis=1)[:, ::-1] / totals
    return z, x, edges, frac_fainter, sum_esc, totals


def share_fainter_than(m: float, edges: np.ndarray, frac_fainter: np.ndarray) -> np.ndarray:
    """Share of the escaped budget from galaxies fainter than M_UV = m, per z.

    Unchanged from the four-band version, just called for many more m.
    """
    return np.array([float(np.interp(m, edges[:-1], frac)) for frac in frac_fainter])


def load_mhalo_shares(z_muv: np.ndarray, source: str = "fig9"):
    """Return (z, x, log_edges, frac_below) for the halo-mass companion panel.

    frac_below[i, j] is the share of snapshot i's escaped budget supplied by
    haloes less massive than log_edges[j + 1], i.e. the height at which that
    iso-mass contour sits. This is the mass-side mirror of frac_fainter: there
    the stack runs faint at the bottom, here it runs low-mass at the bottom,
    so both panels put the sources that dominate the budget at the top.

    `source` picks which cache, and with it which definition of the escaped
    rate. See the MHALO_CACHES comment: they are not interchangeable.
    """
    edge_key, hist_suffix = MHALO_CACHE_KEYS[source]
    d = np.load(MHALO_CACHES[source])
    log_edges = np.asarray(d[edge_key], dtype=float)  # already log10
    snaps = sorted({int(k[4:7]) for k in d.files if k.endswith(hist_suffix)})
    z = np.asarray([float(d[f"snap{s:03d}_z"]) for s in snaps], dtype=float)
    sum_esc = np.asarray([d[f"snap{s:03d}{hist_suffix}"] for s in snaps], dtype=float)

    order = np.argsort(z)
    z, sum_esc = z[order], sum_esc[order]
    # Ideally the two panels sample the same epochs, otherwise the reader can
    # read the difference in contour smoothness as a difference in physics.
    missing = sorted(set(np.round(z_muv, 3)) - set(np.round(z, 3)))
    if missing:
        print(f"[warn] M_halo panel is missing {len(missing)} of the M_UV "
              f"panel's epochs: z = {missing}", flush=True)
    print(f"[mhalo] source={source}, {z.size} snapshots, "
          f"{log_edges.size - 1} bins of {np.diff(log_edges)[0]:.3f} dex",
          flush=True)

    frac_below = np.cumsum(sum_esc, axis=1) / np.sum(sum_esc, axis=1, keepdims=True)
    return z, -cosmic_time_gyr(z), log_edges, frac_below


def share_below(m: float, log_edges: np.ndarray, frac_below: np.ndarray) -> np.ndarray:
    """Share of the escaped budget from haloes below log10 M_halo = m, per z."""
    return np.array([float(np.interp(m, log_edges[1:], frac)) for frac in frac_below])


def build_cmap(lo: float, hi: float, step: float, cmap_name: str):
    """Discrete colours for the fill and a colourbar that matches it exactly.

    `lo` is the end of the ladder that ends up at the TOP of the panel (the
    bright end for M_UV, and the extend colour below it is "under"); `hi` is
    the end at the bottom. For the M_halo panel that mapping is inverted by
    passing the levels the other way round, see build_specs().
    """
    levels = np.arange(lo, hi + 0.5 * step, step)
    mids = 0.5 * (levels[:-1] + levels[1:])
    base = plt.get_cmap(cmap_name)
    frac = (mids - lo) / (hi - lo)
    listed = mcolors.ListedColormap(base(frac))
    listed.set_under(base(0.0))  # beyond `lo`
    listed.set_over(base(1.0))  # beyond `hi`
    norm = mcolors.BoundaryNorm(levels, listed.N)
    return levels, mids, listed, norm


def draw_contour(ax, fig, x, y, label: str | None, x_frac: float) -> None:
    """A thin black iso-M_UV curve, optionally broken for an inline label."""
    xd = np.linspace(float(x[0]), float(x[-1]), 801)
    yd = np.interp(xd, x, y)
    if label is None:
        ax.plot(xd, yd, color="black", lw=CONTOUR_LW, zorder=3.2,
                solid_capstyle="butt")
        return

    span = float(x[-1] - x[0])
    x0 = float(x[0]) + x_frac * span
    y0 = float(np.interp(x0, x, y))
    # Local slope in display coordinates, so the label lies along the curve
    # rather than along its data-space slope.
    eps = 0.02 * span
    pts = ax.transData.transform(
        np.column_stack(([x0 - eps, x0 + eps],
                         np.interp([x0 - eps, x0 + eps], x, y)))
    )
    angle = float(np.degrees(np.arctan2(pts[1, 1] - pts[0, 1], pts[1, 0] - pts[0, 0])))

    txt = ax.text(x0, y0, label, rotation=angle, rotation_mode="anchor",
                  ha="center", va="center", fontsize=LABEL_FONTSIZE,
                  color="black", zorder=4.0)
    fig.canvas.draw()
    bb = txt.get_window_extent(renderer=fig.canvas.get_renderer())
    half = 0.55 * (bb.transformed(ax.transData.inverted()).width)

    left = xd <= x0 - half
    right = xd >= x0 + half
    for mask in (left, right):
        if mask.sum() >= 2:
            ax.plot(xd[mask], yd[mask], color="black", lw=CONTOUR_LW,
                    zorder=3.2, solid_capstyle="butt")


def build_specs(muv, mhalo, step: float, cmap_name: str) -> list[dict]:
    """One dict per panel, in top-to-bottom order.

    `y_of` gives the height of an iso-level contour at each epoch. `y_rises`
    records whether that height grows with the level value, which is what
    separates the two panels: the M_UV stack runs faint at the bottom, so the
    contour drops as the level goes faint, while the M_halo stack runs
    low-mass at the bottom, so it climbs. Everything else is shared.
    """
    _, x_muv, muv_edges, frac_fainter = muv
    specs = [dict(
        key="muv", x=x_muv,
        lo=MUV_BRIGHT, hi=MUV_FAINT, step=step, cmap=cmap_name,
        y_of=lambda m: share_fainter_than(m, muv_edges, frac_fainter),
        y_rises=False,
        contours=MUV_CONTOURS, labelled=LABELLED_CONTOURS, label_x=LABEL_X_FRAC,
        cbar_label=r"$M_{\rm UV}$",
        cbar_ticks=np.arange(MUV_BRIGHT, MUV_FAINT + 0.5, 1.0),
        cbar_fmt=lambda t: f"${int(t)}$",
        contour_fmt=lambda m: f"${int(m)}$",
        cbar_invert=True,  # bright end on top, matching the panel
    )]
    if mhalo is not None:
        _, x_mhalo, log_edges, frac_below = mhalo
        specs.append(dict(
            key="mhalo", x=x_mhalo,
            lo=MHALO_LO, hi=MHALO_HI, step=MHALO_FILL_STEP, cmap=MHALO_CMAP_NAME,
            y_of=lambda m: share_below(m, log_edges, frac_below),
            y_rises=True,
            contours=MHALO_CONTOURS, labelled=MHALO_LABELLED,
            label_x=MHALO_LABEL_X_FRAC,
            # The ladder is already log-spaced, so the bar reads as a decade
            # axis in mass rather than a linear axis in log-mass.
            cbar_label=r"$M_{\rm halo}\ [{\rm M}_\odot]$",
            cbar_ticks=np.arange(9.0, MHALO_HI, 1.0),
            cbar_fmt=lambda t: rf"$10^{{{int(t)}}}$",
            contour_fmt=lambda m: rf"$10^{{{int(m)}}}$",
            cbar_invert=False,  # massive end is already on top
        ))
    return specs


def draw_panel(fig, ax, xlim, spec: dict, *, show_time_axis: bool,
               show_z_labels: bool, show_top_ytick: bool = True,
               cbar_pad: float = 0.0, compact_colorbar: bool = False) -> None:
    x = spec["x"]
    levels, _, listed, norm = build_cmap(spec["lo"], spec["hi"], spec["step"],
                                         spec["cmap"])
    y_of = spec["y_of"]
    heights = {float(m): y_of(float(m))
               for m in np.concatenate([levels, np.asarray(spec["contours"])])}

    # edgecolor="face" with a hairline width closes the antialiasing seams
    # that otherwise show up as white pinstripes between adjacent bands, badly
    # so at small step.
    def band(lo, hi, color):
        ax.fill_between(x, lo, hi, facecolor=color, edgecolor=color,
                        linewidth=0.35, zorder=2.0)

    zero, one = np.zeros_like(x), np.ones_like(x)
    if spec["y_rises"]:
        # Bottom of the panel is the low end of the ladder, so the region
        # under levels[0] is the colormap's "under" colour and the region
        # over levels[-1] is "over".
        band(zero, heights[float(levels[0])], listed.get_under())
        band(heights[float(levels[-1])], one, listed.get_over())
        for k in range(len(levels) - 1):
            band(heights[float(levels[k])], heights[float(levels[k + 1])], listed(k))
    else:
        band(heights[float(levels[0])], one, listed.get_under())
        band(zero, heights[float(levels[-1])], listed.get_over())
        for k in range(len(levels) - 1):
            band(heights[float(levels[k + 1])], heights[float(levels[k])], listed(k))

    ax.set_xlim(*xlim)
    ax.set_ylim(0.0, 1.0)
    zt = np.asarray(Z_TICKS, dtype=float)
    ax.xaxis.set_major_locator(mticker.FixedLocator(list(-cosmic_time_gyr(zt))))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter(
        [f"{int(t)}" for t in zt] if show_z_labels else ["" for _ in zt]))
    ax.xaxis.set_minor_locator(mticker.FixedLocator([]))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))
    if not show_top_ytick:
        # At a shared boundary the lower panel's 1.0 lands on the upper
        # panel's 0.0. Only one of the two can be printed.
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _pos: "" if v > 0.999 else f"{v:.1f}"))
    if show_z_labels:
        ax.set_xlabel("Redshift")
    # rcParams["axes.axisbelow"] defaults to "line", which sets the Axis
    # container's own zorder to 1.5 -- below the fill at 2.0 -- regardless of
    # any per-tick zorder passed to tick_params. With direction="in" the
    # ticks point into the color field, so left at the default they render
    # completely hidden under it.
    ax.set_axisbelow(False)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)

    if show_time_axis:
        time_ax = ax.secondary_xaxis("top", functions=(lambda xx: -xx, lambda tt: -tt))
        # secondary_xaxis returns a child Axes that the parent draws as one of
        # its own artists, sorted by zorder. It defaults to zorder 0, i.e.
        # before the fill at 2.0, so its direction="in" ticks get painted over
        # by the color field and vanish. set_axisbelow() does not reach this
        # (that only moves the Axis inside the child) and neither does clip_on
        # (nothing is being clipped). Raising the child Axes above the fill is
        # what works.
        time_ax.set_zorder(5.0)
        time_ax.patch.set_visible(False)
        time_ax.set_xticks(list(GYR_TICKS))
        time_ax.set_xticklabels([f"{t:g}" for t in GYR_TICKS])
        time_ax.set_xlabel(r"Time  [Gyr]", labelpad=4.5)
        time_ax.tick_params(which="major", direction="in", color="black",
                            labelcolor="black", labelsize=12.05, length=5.0,
                            width=1.10)
        time_ax.spines["top"].set_color("black")
        time_ax.spines["top"].set_linewidth(FRAME_LW)
    else:
        # Keep the marks at the shared boundary, drop the labels.
        ax.tick_params(which="both", top=True, labeltop=False)

    # Contours last, after the axes limits are final (the label placement
    # measures text in display coordinates).
    for m in spec["contours"]:
        label = spec["contour_fmt"](m) if m in spec["labelled"] else None
        draw_contour(ax, fig, x, heights[float(m)], label,
                     spec["label_x"].get(m, 0.5))

    pos = ax.get_position()
    # Inset vertically when panels touch, otherwise the two colourbars meet
    # and their extend arrows overlap.
    cax = fig.add_axes([pos.x1 + (0.010 if compact_colorbar else 0.016), pos.y0 + cbar_pad,
                        0.036, pos.height - 2.0 * cbar_pad])
    cb = fig.colorbar(ScalarMappable(cmap=listed, norm=norm), cax=cax,
                      extend="both", extendfrac=0.035)
    cb.set_ticks(spec["cbar_ticks"])
    cb.set_ticklabels([spec["cbar_fmt"](t) for t in spec["cbar_ticks"]])
    cb.set_label(spec["cbar_label"], labelpad=1.0 if compact_colorbar else 2.0)
    cb.ax.tick_params(which="both", direction="in", color="black",
                      labelcolor="black", labelsize=10.6, length=3.4, width=0.9)
    if compact_colorbar:
        cb.ax.tick_params(which="major", pad=2.0)
    cb.outline.set_linewidth(0.9)
    cb.outline.set_edgecolor("black")
    if cb.solids is not None:
        cb.solids.set_edgecolor("face")
    if spec["step"] < 0.5:
        # BoundaryNorm puts a minor tick on every band edge, which is noise
        # once the ladder is fine enough to read as continuous.
        cb.ax.minorticks_off()
    # Tie the labelled contours to the colourbar.
    for m in spec["labelled"]:
        cb.ax.plot([0.0, 1.0], [m, m], color="black", lw=CONTOUR_LW,
                   transform=cb.ax.get_yaxis_transform(), clip_on=False)
    if spec["cbar_invert"]:
        cb.ax.invert_yaxis()


def build_figure(fig_w: float, specs: list[dict]):
    n = len(specs)
    # Both panels share one redshift axis, set from the M_UV panel, which is
    # the one whose epoch list defines the figure.
    xlim = (float(np.nanmin(specs[0]["x"])), float(np.nanmax(specs[0]["x"])))
    fig = plt.figure(figsize=(fig_w, FIG_H if n == 1 else FIG_H_STACKED))
    # Right edge pulled in from 0.975 to make room for the colourbar. The
    # legend the colourbar replaces used to eat the panel's upper right.
    left, right = 0.165, 0.815
    if n == 1:
        gs = fig.add_gridspec(1, 1, left=left, right=right, bottom=0.155, top=0.865)
    else:
        # Panels touch, house style. Each still carries its own frame, so the
        # doubled line at the boundary is hidden on the upper panel below.
        gs = fig.add_gridspec(n, 1, left=left, right=right, bottom=0.088,
                              top=0.923, hspace=0.0)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(n)]

    for i, (ax, spec) in enumerate(zip(axes, specs)):
        draw_panel(fig, ax, xlim, spec, show_time_axis=(i == 0),
                   show_z_labels=(i == n - 1), show_top_ytick=(i == 0),
                   cbar_pad=(0.0 if n == 1 else 0.013), compact_colorbar=(n > 1))
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)

    if n == 1:
        axes[0].set_ylabel(r"$\mathrm{Share\ of\ Escaped\ Budget}$")
    else:
        # Both panels carry the same axis, so it is named once, centred on the
        # stack rather than repeated.
        top, bot = axes[0].get_position(), axes[-1].get_position()
        fig.text(left - 0.115, 0.5 * (top.y1 + bot.y0),
                 r"$\mathrm{Share\ of\ Escaped\ Budget}$",
                 rotation=90, ha="center", va="center",
                 fontsize=plt.rcParams["axes.labelsize"])

    return fig


def cropped_width_pt(fig) -> float:
    """MediaBox width of what savefig(bbox_inches="tight") actually writes.

    Measured from a throwaway PDF rather than from get_tightbbox(), which
    disagrees with the written MediaBox by a few points.
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches="tight", pad_inches=PAD_INCHES)
    m = re.search(rb"/MediaBox\s*\[\s*[\d.]+\s+[\d.]+\s+([\d.]+)", buf.getvalue())
    return float(m.group(1))


def render(specs: list[dict], out: Path, sync: bool) -> None:
    # Fixed-point iteration on the figure width. The cropped width is not a
    # linear function of FIG_W (the labels keep their point size), so solve it
    # rather than hardcoding a number that any layout tweak would invalidate.
    fig_w = FIG_W
    for _ in range(6):
        fig = build_figure(fig_w, specs)
        got = cropped_width_pt(fig)
        if abs(got - TARGET_PDF_WIDTH_PT) < 0.25:
            break
        plt.close(fig)
        fig_w += (TARGET_PDF_WIDTH_PT - got) / 72.0
    print(f"[width] fig_w={fig_w:.4f} in -> cropped {got:.2f} pt "
          f"(target {TARGET_PDF_WIDTH_PT:.2f})", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=PAD_INCHES)
    print(f"[write] {out}", flush=True)
    if sync:
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=PAD_INCHES)
        import shutil

        text_fig = ROOT / "text" / "fig" / out.with_suffix(".pdf").name
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        shutil.copy2(out, text_fig.with_suffix(".png"))
        print(f"[sync] {text_fig}", flush=True)
    plt.close(fig)


def write_summary(z, edges, frac_fainter, sum_esc, totals) -> None:
    cum_bright = np.cumsum(sum_esc, axis=1) / totals
    quant = np.array(
        [[float(np.interp(q, cb, edges[1:])) for q in (0.5, 0.8, 0.9)] for cb in cum_bright]
    )
    cols = list(MUV_CONTOURS) + [-15.0]
    shares = {m: share_fainter_than(m, edges, frac_fainter) for m in cols}
    summary = OUT_DIR / "fig20_muv_budget_truncation_summary.txt"
    with open(summary, "w") as fh:
        fh.write("z " + " ".join(f"frac_fainter_than_{m:.0f}" for m in cols)
                 + " muv50 muv80 muv90\n")
        for i, zi in enumerate(z):
            row = [f"{shares[m][i]:.4f}" for m in cols]
            row += [f"{quant[i, j]:.3f}" for j in range(3)]
            fh.write(f"{zi:.4f} " + " ".join(row) + "\n")
    print(f"[write] {summary}", flush=True)


def write_mhalo_summary(z, x, log_edges, frac_below) -> None:
    """Numbers behind the companion panel, including the cuts Fig. 9 draws."""
    cols = list(MHALO_CONTOURS)
    shares = {m: share_below(m, log_edges, frac_below) for m in cols}
    quant = np.array(
        [[float(np.interp(q, cb, log_edges[1:])) for q in (0.16, 0.5, 0.84)]
         for cb in frac_below]
    )
    summary = OUT_DIR / "fig20_mhalo_panel_summary.txt"
    with open(summary, "w") as fh:
        fh.write("z " + " ".join(f"frac_below_logM{m:.0f}" for m in cols)
                 + " logM16 logM50 logM84\n")
        for i, zi in enumerate(z):
            row = [f"{shares[m][i]:.4f}" for m in cols]
            row += [f"{quant[i, j]:.3f}" for j in range(3)]
            fh.write(f"{zi:.4f} " + " ".join(row) + "\n")
    print(f"[write] {summary}", flush=True)
    print("[check] logM16/50/84 above are the three white curves in Fig. 9's "
          "M_halo row", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", action="store_true",
                    help="write preview PNGs across fill steps and colormaps; "
                         "does not touch text/fig")
    ap.add_argument("--step", type=float, default=FILL_STEP)
    ap.add_argument("--cmap", type=str, default=CMAP_NAME)
    ap.add_argument("--sync", action="store_true",
                    help="also write PDF and PNG to text/fig under the selected variant's name")
    ap.add_argument("--mhalo", action="store_true",
                    help="add the halo-mass companion panel below the M_UV one; "
                         "writes a preview PNG and does not touch text/fig")
    ap.add_argument("--mhalo-source", choices=("full", "fig9", "fig7"), default="full",
                    help="which cached halo-mass budget to use. fig9 shares the "
                         "M_UV panel's escaped-rate definition (Ndot_outside "
                         "included) but covers 9 epochs; fig7 covers 14 but "
                         "omits the outside-star term. See MHALO_CACHES.")
    args = ap.parse_args()

    setup_style()
    z, x, edges, frac_fainter, sum_esc, totals = load_shares()
    muv = (z, x, edges, frac_fainter)

    if args.variants:
        for step, cmap_name in VARIANTS:
            tag = f"step{step:g}".replace(".", "p")
            out = OUT_DIR / f"fig20_variant_{cmap_name}_{tag}.png"
            render(build_specs(muv, None, step, cmap_name), out, sync=False)
        return

    mhalo = load_mhalo_shares(z, args.mhalo_source) if args.mhalo else None
    specs = build_specs(muv, mhalo, args.step, args.cmap)
    if args.mhalo:
        # The manuscript uses the full-budget two-panel version.
        out = OUT_DIR / f"fig20_muv_budget_truncation_with_mhalo_{args.mhalo_source}.png"
        render(specs, out, sync=args.sync)
        write_mhalo_summary(*mhalo)
        return

    out = OUT_DIR / "fig20_muv_budget_truncation.png"
    render(specs, out, sync=True)
    write_summary(z, edges, frac_fainter, sum_esc, totals)


if __name__ == "__main__":
    main()
