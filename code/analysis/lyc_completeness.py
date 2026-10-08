"""Shared halo-selection completeness curve for the paper figures.

The underlying caches are built elsewhere (`plot_catalog_completeness_fused.py`
writes the all-FoF denominator, `plot_fig5_fig6_catalog_style.py` writes the
runlist-selected numerator and the Behroozi HMF variant).  This module
reduces the cache to a common curve and provides plotting helpers so Figs. 5,
6c, and 8 share its definition, threshold, and colorbar styling.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "multi_z"
# 2026-08-19: v1 -> v2. Both numerators come from the runlists, which now
# come from tables_newgc/ rather than the old tables/. The gid sets differ
# even though the row counts agree, so the v1 caches paired old-vintage gids
# with masses read out of the current group catalogue.
# v3 (2026-09-09) adds snapshot 066 and identifies cumulative thresholds
# with lower histogram edges; v2 is retained for reproducibility.
COMPLETENESS_CACHE = CACHE_DIR / "fig5_runlist_selection_completeness_v3_newgc_all15_lower_edges.npz"
BEHROOZI_COMPLETENESS_CACHE = CACHE_DIR / "fig5_behroozi_hmf_completeness_v2_newgc_runlists.npz"

# Completeness level marked by the vertical line in Figs. 5 and 8.  The figure
# captions in text/main.tex quote this number -- keep them in sync.  For the
# 15-snapshot median selection curve, C = 0.90 at 10^9.439 Msun.
# Cumulative histogram counts refer to lower bin edges, not bin centres.
COMPLETENESS_LEVEL = 0.90

# Mass range over which the threshold is solved for; outside it the median
# curve is either dominated by unresolved objects or already saturated at 1.
COMPLETENESS_FIT_RANGE = (1.0e8, 1.0e12)


def load_completeness_curve(
    path: Path,
    build_func=None,
    level: float = COMPLETENESS_LEVEL,
    *,
    cumulative_at_lower_edges: bool = True,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return (log10 mass edges, median completeness, threshold mass).

    The threshold mass is the halo mass at which the monotonised median
    completeness first reaches `level`, or NaN if the curve never crosses it.
    Reverse cumulative histogram counts apply at lower mass edges. The
    separate Behroozi variant retains its explicitly centred coordinates.
    """
    path = Path(path)
    if not path.exists():
        if build_func is None:
            raise FileNotFoundError(
                f"Missing completeness cache {path}; run "
                "plot_fig5_fig6_catalog_style.py once to build it."
            )
        build_func()

    with np.load(path, allow_pickle=False) as data:
        edges = np.asarray(data["mass_edges"], dtype=np.float64)
        logmass = edges[:-1] if cumulative_at_lower_edges else 0.5 * (edges[:-1] + edges[1:])
        masses = 10.0 ** logmass
        curves = [
            np.asarray(data[f"snap{snap:03d}_cum_comp"], dtype=np.float64)
            for snap in np.asarray(data["snaps"], dtype=int)
            if f"snap{snap:03d}_cum_comp" in data
        ]
    if not curves:
        return None

    comp = np.nanmedian(np.vstack(curves), axis=0)
    lo, hi = COMPLETENESS_FIT_RANGE
    valid = np.isfinite(comp) & (masses >= lo) & (masses <= hi)
    if np.count_nonzero(valid) < 3:
        return None

    x = logmass[valid]
    y = np.maximum.accumulate(np.clip(comp[valid], 0.0, 1.0))
    m_level = np.nan
    if y[0] <= level <= y[-1]:
        m_level = 10.0 ** float(np.interp(level, y, x))
    return edges, np.clip(comp, 0.0, 1.0), m_level


def blended_cmap(cmap, background, alpha: float, n: int = 256) -> mcolors.ListedColormap:
    """Opaque colormap equal to `cmap` drawn at `alpha` over `background`.

    Used for the legend swatch, so the colours in the inset colorbar are the
    colours the shading actually produces on the panel.
    """
    base = cmap(np.linspace(0.0, 1.0, n))[:, :3]
    bg = np.asarray(mcolors.to_rgb(background), dtype=np.float64)
    return mcolors.ListedColormap(alpha * base + (1.0 - alpha) * bg)


def alpha_ramp_cmap(color, alpha_max: float, n: int = 256) -> mcolors.ListedColormap:
    """Constant-colour map whose opacity ramps from `alpha_max` down to zero.

    The counterpart of a fixed-alpha ramp that fades to the panel colour: over
    an empty panel the two look the same, but this one stops hiding whatever is
    underneath as the mapped value approaches the top of the range.  That is
    what a shading layer drawn in front of the curves needs, so that the curves
    re-emerge as the sample becomes complete instead of being dimmed uniformly.
    """
    rgba = np.zeros((n, 4), dtype=np.float64)
    rgba[:, :3] = mcolors.to_rgb(color)
    rgba[:, 3] = np.linspace(float(alpha_max), 0.0, n)
    return mcolors.ListedColormap(rgba)


def load_selection_completeness(build_func=None) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Runlist-selected haloes / all FoF groups above a given mass."""
    return load_completeness_curve(COMPLETENESS_CACHE, build_func)


def paper_completeness_colorbar(fig, ax, *, right: float, bottom: float):
    """Identical bar dimensions at column width under redshift_figure_bbox."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.ticker import NullLocator
    import matplotlib.patheffects as pe
    from lyc_plot_style import (
        REDSHIFT_COLUMN_WIDTH, REDSHIFT_PANEL_LEFT, REDSHIFT_PANEL_RIGHT,
    )

    pos = ax.get_position()
    panel_width = fig.get_figwidth() * pos.width
    panel_height = fig.get_figheight() * pos.height
    scale = panel_width / (REDSHIFT_COLUMN_WIDTH *
                           (REDSHIFT_PANEL_RIGHT - REDSHIFT_PANEL_LEFT))
    width = 64.0 * scale / (72.0 * panel_width)
    height = 4.5 * scale / (72.0 * panel_height)
    cax = ax.inset_axes([right - width, bottom, width, height], zorder=12)
    cax.set_facecolor("white")
    cmap = mcolors.LinearSegmentedColormap.from_list("completeness_bar", ["black", "white"])
    cbar = fig.colorbar(ScalarMappable(norm=mcolors.Normalize(0, 1), cmap=cmap),
                        cax=cax, orientation="horizontal")
    cbar.set_ticks([0, 0.5, 1], labels=["0", "0.5", "1"])
    cbar.ax.xaxis.set_ticks_position("bottom")
    cbar.ax.xaxis.set_label_position("top")
    cbar.minorticks_off()
    cbar.ax.xaxis.set_minor_locator(NullLocator())
    cbar.set_label("Completeness", labelpad=7.0 * scale, fontsize=9.7 * scale,
                   fontfamily="STIXGeneral", color="black")
    cbar.outline.set_edgecolor("black")
    cbar.outline.set_linewidth(0.75 * scale)
    cbar.ax.tick_params(which="major", direction="in", top=False, bottom=True,
                        labeltop=False, labelbottom=True, length=2.4 * scale,
                        width=0.75 * scale, pad=0.8 * scale, labelsize=9.0 * scale,
                        color="black", labelcolor="black")
    halo = [pe.withStroke(linewidth=0.9 * scale, foreground="white")]
    cbar.ax.xaxis.label.set_path_effects(halo)
    for label in cbar.ax.get_xticklabels():
        label.set_fontfamily("STIXGeneral")
        label.set_path_effects(halo)
    return cbar


def add_selection_shade(ax, background):
    """Shade halo-mass axes with the same two-layer ramp as Figs. 5 and 8."""
    if background is None:
        return
    edges, comp, m_level = background
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    centers = 0.5 * (edges[:-1] + edges[1:])
    incomplete = centers < (np.log10(m_level) if np.isfinite(m_level) else -np.inf)
    shade = np.ma.masked_invalid(comp[np.newaxis, :])
    cmap = mcolors.LinearSegmentedColormap.from_list("completeness_shade", ["black", "white"])
    layers = ((np.ma.masked_where(incomplete[np.newaxis, :], shade), cmap, 0.05),
              (np.ma.masked_where(~incomplete[np.newaxis, :], shade),
               alpha_ramp_cmap("black", 1.0), 3.4))
    for data, layer_cmap, zorder in layers:
        ax.pcolormesh(10.0**edges, np.asarray(ylim), data, cmap=layer_cmap,
                       norm=mcolors.Normalize(0, 1), shading="flat",
                       rasterized=True, zorder=zorder)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def add_selection_marker(ax, background):
    """Single-line 90% label and a short stub confined to the bottom panel."""
    import matplotlib.patheffects as pe
    if background is None or not np.isfinite(background[2]):
        return
    m_level = background[2]
    ax.plot([m_level, m_level], [0, 0.235], transform=ax.get_xaxis_transform(),
            color="#1a1a1a", lw=1.8, alpha=0.92, solid_capstyle="butt", zorder=4,
            path_effects=[pe.Stroke(linewidth=2, foreground="white"), pe.Normal()])
    label = ax.annotate(f"{COMPLETENESS_LEVEL:.0%} complete", xy=(m_level, 0.235),
                        xycoords=ax.get_xaxis_transform(), xytext=(-12, 0),
                        textcoords="offset points", ha="right", va="top",
                        fontsize=7.5, fontweight="bold", color="#d8d8d8", zorder=4)
    label.set_path_effects([pe.Stroke(linewidth=0.6, foreground="#d8d8d8"), pe.Normal()])
