#!/usr/bin/env python3
"""The escaped-budget handover, isolated to one diagnostic: where along the
halo-mass axis does transmission add or remove budget relative to intrinsic
production. Single panel: cumulative (escaped - intrinsic) mass-CDF
difference, x time x halo mass (2026-08-08 -- the ridge map and spread panel
that used to accompany this were dropped as redundant with the mhalo row of
fig6_style_photon_percentiles_catalog.pdf).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, NullFormatter
from scipy.ndimage import gaussian_filter

import plot_sphinx_style_diagnostics as sphinx
from plot_global_emissivity_overview import cosmic_time_gyr
from plot_sphinx_style_followup_diagnostics import _budget_quantiles

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"

Z_TICKS = (5, 6, 7, 8, 10, 12, 15)
GYR_TICKS = (0.3, 0.5, 0.7, 1.0, 1.3)
MASS_LIM = (8.0, 12.6)  # log10(M/Msun); the axis itself is drawn in log scale
FRAME_LW = 1.25


def M(logm):
    """log10(M/Msun) -> M/Msun, for plotting on a logarithmic mass axis."""
    return np.power(10.0, logm)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.6,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.linewidth": FRAME_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": True,
            "legend.frameon": False,
        }
    )


def load_handover_data():
    stats = sphinx.load_stats(force=False)
    _, _, z_by_snap, _ = sphinx.redshift_colormap(stats)
    prop = next(p for p in sphinx.PROPERTIES if p.key == "mhalo")
    edges = np.asarray(prop.edges, dtype=float)
    width = float(edges[1] - edges[0])
    centers = 0.5 * (edges[:-1] + edges[1:])

    snaps = sorted(z_by_snap, key=lambda s: z_by_snap[s], reverse=True)  # early -> late
    zs = np.array([z_by_snap[s] for s in snaps])
    cdf_diff = np.full((len(snaps), len(centers)), np.nan)
    quant = np.full((len(snaps), 4), np.nan)  # M10, M50, M80, M90
    for i, snap in enumerate(snaps):
        int_hist = np.asarray(stats[f"snap{snap:03d}_mhalo_int_hist"], dtype=float)
        esc_hist = np.asarray(stats[f"snap{snap:03d}_mhalo_esc_hist"], dtype=float)
        esc_frac = 100.0 * esc_hist / esc_hist.sum()  # % in this bin, not per dex
        int_frac = 100.0 * int_hist / int_hist.sum()
        # Cumulative from the low-mass end: how much more (or less) of the
        # *total* budget has been delivered by this mass than intrinsic
        # production would give. Empirically this trails intrinsic (negative)
        # through low-to-mid mass -- intrinsic production is front-loaded by
        # sheer halo number there -- then overtakes (positive) near the
        # high-mass end, relaxing back to 0 once both CDFs reach 100%.
        cdf_diff[i] = np.cumsum(esc_frac) - np.cumsum(int_frac)
        quant[i] = _budget_quantiles(edges, esc_hist, qs=(0.10, 0.50, 0.80, 0.90))
    return zs, centers, edges, cdf_diff, quant


def time_axis(zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """x coordinate (low z on the left, house convention) and cell edges."""
    x = -cosmic_time_gyr(zs)
    order = np.argsort(x)  # ascending x for pcolormesh/interp
    x = x[order]
    xe = np.empty(len(x) + 1)
    xe[1:-1] = 0.5 * (x[:-1] + x[1:])
    xe[0] = x[0] - 0.5 * (x[1] - x[0])
    xe[-1] = x[-1] + 0.5 * (x[-1] - x[-2])
    return x, xe, order


def style_time_axis(ax: plt.Axes, *, labelbottom: bool) -> None:
    zt = np.asarray(Z_TICKS, dtype=float)
    ax.xaxis.set_major_locator(FixedLocator(list(-cosmic_time_gyr(zt))))
    if labelbottom:
        ax.set_xticklabels([f"{int(z)}" for z in zt])
        ax.set_xlabel("Redshift")
    else:
        ax.xaxis.set_major_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(FixedLocator([]))


def add_gyr_axis(ax: plt.Axes) -> None:
    top = ax.secondary_xaxis("top", functions=(lambda x: -x, lambda t: -t))
    top.set_xticks(list(GYR_TICKS))
    top.set_xticklabels([f"{t:g}" for t in GYR_TICKS])
    top.set_xlabel(r"$t$ [Gyr]", labelpad=4.5)
    top.tick_params(labelsize=7.8, width=1.0, length=3.8)
    top.spines["top"].set_linewidth(FRAME_LW)


def style_mass_axis(ax) -> None:
    ax.set_yscale("log")
    ax.set_ylim(M(MASS_LIM[0]), M(MASS_LIM[1]))
    ax.set_ylabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")


def plot_hero() -> Path:
    setup_style()
    zs, centers, edges, cdf_diff, quant = load_handover_data()
    x, xe, order = time_axis(zs)
    zs = zs[order]
    cdf_diff = cdf_diff[order]
    quant = quant[order]

    fig = plt.figure(figsize=(3.55, 2.85))
    gs = fig.add_gridspec(1, 1, left=0.155, right=0.822, top=0.90, bottom=0.135)
    ax_b = fig.add_subplot(gs[0])

    # Spread (M80/M50, M90/M50) and the peak-normalised ridge map both moved
    # out (2026-08-08): the ridge duplicates the mhalo row of Figure
    # fig6_style_photon_percentiles_catalog.pdf, and the spread is carried
    # there by the +/-1sigma band width. quant is kept only to locate the
    # transition-band plateau shaded below.
    sp80 = quant[:, 2] - quant[:, 1]

    add_gyr_axis(ax_b)

    # --- where transmission moves the budget (cumulative) -------------------
    # Cumulative from the low-mass end (Aaron feedback, 2026-08-08): the raw
    # PDF difference has a surplus lobe and a deficit lobe that cancel in any
    # single-number summary (see the median-offset discussion in the text).
    # The CDF difference instead tracks how far the escaped budget's
    # cumulative mass distribution trails (blue) or has overtaken (red)
    # intrinsic production's, relaxing back to 0 once both reach 100%.
    vmax = float(np.nanmax(np.abs(cdf_diff)))
    im_b = ax_b.pcolormesh(
        xe, M(edges), cdf_diff.T, cmap="RdBu_r", vmin=-vmax, vmax=vmax, rasterized=True
    )
    smooth = gaussian_filter(np.nan_to_num(cdf_diff), sigma=(0.6, 0.9))
    ax_b.contour(x, M(centers), smooth.T, levels=[0.0], colors="0.25", linewidths=0.7)
    ax_b.plot(x, M(quant[:, 1]), color="0.35", lw=1.0, ls=(0, (4.5, 2.0)), alpha=0.9)

    style_mass_axis(ax_b)
    style_time_axis(ax_b, labelbottom=True)

    # Transition epoch: the spread peaks on a plateau spanning two
    # outputs rather than at a single one, so mark the span, not a line.
    plateau = np.flatnonzero(sp80 >= 0.97 * np.nanmax(sp80))
    i0, i1 = int(plateau.min()), int(plateau.max())
    span = (x[i0], x[i1]) if i1 > i0 else (x[i0] - 0.02, x[i0] + 0.02)
    ax_b.axvspan(*span, color="0.55", alpha=0.16, lw=0, zorder=4)
    for xv in span:
        ax_b.axvline(xv, color="0.5", lw=0.7, ls="--", alpha=0.75, zorder=4)
    ax_b.annotate(
        rf"transition, $z \simeq {zs[i0]:.1f}$–${zs[i1]:.1f}$",
        (0.5 * (span[0] + span[1]), M(MASS_LIM[1] - 0.05)),
        color="0.32",
        fontsize=6.8,
        ha="center",
        va="top",
    )

    # --- colorbar: flush against the panel's right edge, zero gap ----------
    fig.canvas.draw()
    pos = ax_b.get_position()
    cax = fig.add_axes([pos.x1, pos.y0, 0.036, pos.height])
    cb = fig.colorbar(im_b, cax=cax)
    cb.set_label("cumulative escaped $-$ intrinsic  [%]", fontsize=8.0, labelpad=3.0)
    cb.ax.tick_params(labelsize=7.2, length=2.8, width=0.9)
    cb.outline.set_linewidth(FRAME_LW)

    stem = "hero_handover"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    fig.savefig(png, dpi=220, bbox_inches="tight", pad_inches=0.025, facecolor=fig.get_facecolor())
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.025, facecolor=fig.get_facecolor())
    plt.close(fig)
    return png


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sync",
        action="store_true",
        help="copy the PDF into text/fig as fig06a_budget_handover_map.pdf",
    )
    args = ap.parse_args()
    print(plot_hero())
    if args.sync:
        import shutil

        src = OUT_DIR / "hero_handover.pdf"
        dst = ROOT / "text" / "fig" / "fig06a_budget_handover_map.pdf"
        shutil.copy2(src, dst)
        print(dst)


if __name__ == "__main__":
    main()
