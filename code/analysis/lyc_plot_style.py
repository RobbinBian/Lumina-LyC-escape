"""Shared plotting style helpers for LyC paper figures."""

from __future__ import annotations

import numpy as np
import matplotlib.colors as mcolors
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import NullLocator
from matplotlib.transforms import Bbox


# Canonical redshift colour scale matched to fig5_style_photon_density_catalog.
# Anchors are ordered by increasing redshift so a given z maps consistently.
REDSHIFT_VALUE_ANCHORS: tuple[tuple[float, str], ...] = (
    (4.0044, "#3a1b10"),
    (4.2489, "#4b2415"),
    (4.7530, "#6b241b"),
    (4.9999, "#9b2a2f"),
    (5.2335, "#c43a3a"),
    (5.5011, "#df5b2f"),
    (5.7285, "#ee7f2d"),
    (5.9905, "#f49b2f"),
    (6.2905, "#dca52e"),
    (6.9906, "#d89c27"),
    (7.4618, "#84af25"),
    (8.9000, "#2f9e44"),
    (10.0100, "#00a1a7"),
    (11.9300, "#3182bd"),
    (15.0200, "#6a3d9a"),
)

REDSHIFT_TICKS = np.asarray([5, 7, 9, 11, 13, 15], dtype=float)
REDSHIFT_TICK_LABELS = [str(int(tick)) for tick in REDSHIFT_TICKS]

# Dimensions at a 3.45-inch manuscript column, independent of figure height.
REDSHIFT_COLUMN_WIDTH = 3.45
REDSHIFT_PANEL_LEFT = 0.205
REDSHIFT_PANEL_RIGHT = 0.95
REDSHIFT_BAR_HEIGHT_PT = 8.5
REDSHIFT_LABEL_SIZE = 13.5
REDSHIFT_TICK_SIZE = 11.5


def redshift_cmap_norm() -> tuple[mcolors.Colormap, mcolors.Normalize]:
    z_min = REDSHIFT_VALUE_ANCHORS[0][0]
    z_max = REDSHIFT_VALUE_ANCHORS[-1][0]
    stops = [((z - z_min) / (z_max - z_min), color) for z, color in REDSHIFT_VALUE_ANCHORS]
    cmap = mcolors.LinearSegmentedColormap.from_list("lumina_z_fig5_catalog", stops)
    norm = mcolors.Normalize(vmin=z_min, vmax=z_max)
    return cmap, norm


def paper_redshift_colorbar(fig, cax, cmap, norm):
    """Style a top colorbar; call after the data-panel layout is finalized."""
    pos = cax.get_position()
    width = fig.get_figwidth() * pos.width
    scale = width / (REDSHIFT_COLUMN_WIDTH * (REDSHIFT_PANEL_RIGHT - REDSHIFT_PANEL_LEFT))
    height = REDSHIFT_BAR_HEIGHT_PT * scale / (72.0 * fig.get_figheight())
    cax.set_position([pos.x0, pos.y0, pos.width, height])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    ticks = REDSHIFT_TICKS[(REDSHIFT_TICKS >= norm.vmin) & (REDSHIFT_TICKS <= norm.vmax)]
    cbar.set_ticks(ticks, labels=[str(int(tick)) for tick in ticks])
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.minorticks_off()
    cbar.ax.xaxis.set_minor_locator(NullLocator())
    cbar.set_label("Redshift", labelpad=4.0 * scale, fontsize=REDSHIFT_LABEL_SIZE * scale,
                   fontfamily="STIXGeneral", color="black")
    cbar.outline.set_edgecolor("black")
    cbar.outline.set_linewidth(1.2 * scale)
    cbar.ax.tick_params(which="major", direction="in", top=True, bottom=False,
                        labeltop=True, labelbottom=False, color="black", labelcolor="black",
                        labelsize=REDSHIFT_TICK_SIZE * scale, length=4.5 * scale,
                        width=1.0 * scale, pad=3.0 * scale)
    for label in cbar.ax.get_xticklabels():
        label.set_fontfamily("STIXGeneral")
    return cbar


def redshift_figure_bbox(fig, cbar):
    """Export bounds giving identical bar dimensions at column width.

    Tight cropping alone changes the printed bar width with ylabel length.
    Keep fixed horizontal margins relative to the data panel, and crop only
    the vertical whitespace. Refuse a crop that would clip horizontal text.
    """
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    pos = cbar.ax.get_position()
    width = fig.get_figwidth() * pos.width / (REDSHIFT_PANEL_RIGHT - REDSHIFT_PANEL_LEFT)
    left = fig.get_figwidth() * pos.x0 - REDSHIFT_PANEL_LEFT * width
    if tight.x0 < left - 0.01 or tight.x1 > left + width + 0.01:
        raise ValueError("Figure labels exceed the shared redshift-colorbar export margins")
    pad = 0.025 * width / REDSHIFT_COLUMN_WIDTH
    return Bbox.from_extents(left, tight.y0 - pad, left + width, tight.y1 + pad)


def compact_figure_bbox(fig, *, top=None, pad=0.025):
    """Tighten the sides and bottom, retaining the top margin and all labels."""
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    upper = fig.get_figheight() if top is None else top
    return Bbox.from_extents(tight.x0 - pad, tight.y0 - pad,
                             tight.x1 + pad, max(upper, tight.y1 + pad))


def paper_inset_colorbar(fig, ax, mappable, *, anchor, orientation):
    """Add a 1.2-inch by 4.5-point inset bar after laying out the parent axes."""
    if orientation not in ("horizontal", "vertical"):
        raise ValueError("orientation must be horizontal or vertical")
    pos = ax.get_position()
    length_pt, thickness_pt = 86.4, 4.5
    width_pt, height_pt = ((length_pt, thickness_pt) if orientation == "horizontal"
                           else (thickness_pt, length_pt))
    width = width_pt / (72.0 * fig.get_figwidth() * pos.width)
    height = height_pt / (72.0 * fig.get_figheight() * pos.height)
    cax = ax.inset_axes([*anchor, width, height], zorder=20)
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation)
    cb.set_label("Redshift", fontsize=8.6, labelpad=2.0)
    if orientation == "horizontal":
        cax.xaxis.set_label_position("top")
        cax.xaxis.set_ticks_position("bottom")
    else:
        cax.yaxis.set_label_position("right")
        cax.yaxis.set_ticks_position("right")
    cb.minorticks_off()
    cax.tick_params(which="major", direction="in", labelsize=8.15,
                    length=2.4, width=0.7, pad=1.4)
    cb.outline.set_linewidth(0.8)
    return cb
