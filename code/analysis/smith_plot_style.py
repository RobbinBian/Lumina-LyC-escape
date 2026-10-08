#!/usr/bin/env python3
"""Shared figure style for the Lumina LyC paper.

Distilled from the figure sources of Smith et al. 2019 (arXiv:1810.08185),
Smith et al. 2022a (arXiv:2111.13721), and Smith et al. 2022b
(arXiv:2110.02966): DejaVu Sans with large labels, a small set of bold
named colors with per-curve legends (no continuous redshift colormaps),
thick round-capped lines, 16-84% same-color bands, hspace=0 stacked panels,
dark inferno/magma 2D fields with white-outlined median curves and boxed
internal colorbars, frameless legends, outward bottom/left ticks.
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

# Bold named palette recurring across the reference figures.
PALETTE = {
    "steel": "#4477aa",   # LyC / escaped / primary
    "olive": "#6b8e23",   # secondary series
    "crimson": "#d62728", # emphasis / hot
    "orchid": "#b04fbf",  # quaternary
    "orange": "#ff7f0e",  # warm mid
    "teal": "#2ca089",
    "slate": "#404040",   # intrinsic / neutral dark
    "gray": "#999999",    # observations / references
}

# Discrete redshift series colors (max 6 curves per panel, high to low z).
Z_SERIES = ["#9467bd", "#4477aa", "#2ca089", "#6b8e23", "#ff7f0e", "#d62728"]


def setup_style(scale: float = 1.0) -> None:
    """Apply the shared rcParams. `scale` multiplies font sizes for
    full-width figures that will be downscaled less than column figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "font.size": 11.0 * scale,
            "axes.labelsize": 13.0 * scale,
            "axes.titlesize": 12.0 * scale,
            "xtick.labelsize": 11.0 * scale,
            "ytick.labelsize": 11.0 * scale,
            "legend.fontsize": 10.0 * scale,
            "axes.linewidth": 1.1,
            "lines.linewidth": 2.2,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.top": False,
            "ytick.right": False,
            "xtick.major.size": 4.5,
            "ytick.major.size": 4.5,
            "xtick.minor.size": 2.5,
            "ytick.minor.size": 2.5,
            "xtick.major.width": 1.0,
            "ytick.major.width": 1.0,
            "legend.frameon": False,
            "legend.handlelength": 1.6,
            "legend.columnspacing": 1.0,
            "legend.handletextpad": 0.5,
            "legend.labelspacing": 0.32,
            "savefig.dpi": 320,
            "figure.constrained_layout.use": False,
        }
    )


def band(ax, x, med, lo, hi, color, lw=2.2, ls="-", alpha=0.28, label=None, zorder=3):
    """Median curve with a same-color 16-84% band."""
    ax.fill_between(x, lo, hi, color=color, alpha=alpha, lw=0, zorder=zorder - 1)
    return ax.plot(x, med, color=color, lw=lw, ls=ls, label=label, zorder=zorder)


def corner_tag(ax, text, loc="upper right", fontsize=None, pad=0.04, color="k"):
    """Bold panel annotation like 'z = 6'."""
    ha = "right" if "right" in loc else "left"
    va = "top" if "upper" in loc else "bottom"
    x = 1.0 - pad if ha == "right" else pad
    y = 1.0 - pad if va == "top" else pad
    return ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fontsize or plt.rcParams["axes.labelsize"],
        fontweight="bold", color=color, zorder=10,
    )


def outlined_line(ax, x, y, lw=2.4, ls=(0, (6, 1.6, 1.2, 1.6)), color="k",
                  outline="w", outline_extra=2.6, zorder=6, label=None):
    """Dash-dot median curve with a white outline, legible over any colormap."""
    return ax.plot(
        x, y, color=color, lw=lw, ls=ls, zorder=zorder, label=label,
        path_effects=[pe.Stroke(linewidth=lw + outline_extra, foreground=outline), pe.Normal()],
    )


def dark_panel(ax):
    """Black facecolor with white ticks/labels kept outside (Smith 2D style)."""
    ax.set_facecolor("black")


def boxed_cbar(fig, ax, mappable, label, rect=(0.55, 0.80, 0.38, 0.05),
               fontsize=None, tick_fontsize=None, text_color="w"):
    """Internal boxed mini-colorbar; `rect` in axes-fraction coordinates."""
    fs = fontsize or plt.rcParams["legend.fontsize"]
    tfs = tick_fontsize or 0.9 * fs
    bbox = ax.get_position()
    cax = fig.add_axes([
        bbox.x0 + rect[0] * bbox.width,
        bbox.y0 + rect[1] * bbox.height,
        rect[2] * bbox.width,
        rect[3] * bbox.height,
    ])
    cb = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    cb.outline.set_edgecolor(text_color)
    cb.outline.set_linewidth(0.9)
    cax.xaxis.set_ticks_position("bottom")
    cax.tick_params(labelsize=tfs, color=text_color, labelcolor=text_color,
                    length=2.5, width=0.8)
    cax.set_title(label, fontsize=fs, color=text_color, pad=2.5)
    return cb


def log_norm(vmin, vmax):
    return mcolors.LogNorm(vmin=vmin, vmax=vmax)


def obs_points(ax, x, y, xerr=None, yerr=None, label=None, ms=5.0):
    """Light-gray observational points with error bars."""
    return ax.errorbar(
        x, y, xerr=xerr, yerr=yerr, fmt="o", ms=ms, color=PALETTE["gray"],
        ecolor=PALETTE["gray"], elinewidth=1.2, capsize=0, label=label, zorder=8,
    )


def refline_text(ax, x, y, text, color=None, fontsize=None, ha="left", va="bottom"):
    """Inline annotation for a reference line (instead of a legend entry)."""
    return ax.text(
        x, y, text, color=color or PALETTE["gray"], ha=ha, va=va,
        fontsize=fontsize or plt.rcParams["legend.fontsize"],
    )


def stacked_axes(fig, n, height_ratios=None, left=0.14, right=0.97,
                 bottom=0.115, top=0.97):
    """Vertically stacked shared-x axes with hspace=0."""
    gs = fig.add_gridspec(
        n, 1, height_ratios=height_ratios or [1.0] * n,
        left=left, right=right, bottom=bottom, top=top, hspace=0.0,
    )
    axes = [fig.add_subplot(gs[0, 0])]
    for i in range(1, n):
        axes.append(fig.add_subplot(gs[i, 0], sharex=axes[0]))
    for ax in axes[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    return axes


def percentiles_from_hist(centers: np.ndarray, hist: np.ndarray,
                          qs=(0.16, 0.5, 0.84)) -> np.ndarray:
    """Weighted quantiles from a 1D histogram (rows of a binned statistic)."""
    total = float(np.sum(hist))
    if total <= 0.0:
        return np.full(len(qs), np.nan)
    cum = (np.cumsum(hist) - 0.5 * hist) / total
    return np.interp(qs, cum, centers)
