#!/usr/bin/env python3
"""
Photon-rate density functions as a function of halo ionizing photon rate.

Solid curves show escaped photon-rate density functions; dashed curves show
intrinsic photon-rate density functions.  The top panel is cumulative above a
moving halo photon-rate threshold, while the bottom panel is differential per
dex.  Escaped quantities include the fixed birth-cloud factor.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import matplotlib.colors as mcolors
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext

import plot_sphinx_style_diagnostics as fig07
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "multi_z"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "multi_z"
CACHE = CACHE_DIR / "photon_density_fig5_style_ndot_no086_v1.npz"
OUTPATH = OUT_DIR / "fig5_style_photon_density_merged.png"

SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 121)
F_ESC_CLOUD = 0.18
CHUNK_SIZE = 750_000

LOGNDOT_EDGES = np.arange(50.0, 56.05, 0.10)
LOGNDOT_CENTERS = 0.5 * (LOGNDOT_EDGES[:-1] + LOGNDOT_EDGES[1:])
NDOT_CENTERS = 10.0**LOGNDOT_CENTERS
DEX = float(LOGNDOT_EDGES[1] - LOGNDOT_EDGES[0])

FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
FRAME_LW = 1.45
LINE_EDGE = "white"
LINE_EDGE_EXTRA = 1.20
YLABEL_X = -0.145


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.labelsize": 10.7,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "legend.fontsize": 8.6,
            "axes.linewidth": FRAME_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def line_outline(lw: float, extra: float = LINE_EDGE_EXTRA) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
        pe.Normal(),
    ]


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def box_volume_cmpc3(handle: h5py.File) -> float:
    box = float(handle.attrs.get("BoxSize", 500_000.0))
    h = float(handle.attrs.get("HubbleParam", 1.0))
    return (box / 1000.0 / h) ** 3


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logndot_edges": LOGNDOT_EDGES,
        "logndot_centers": LOGNDOT_CENTERS,
        "ndot_centers": NDOT_CENTERS,
    }

    for snap in SNAPS:
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue

        print(f"[read] snap{snap:03d} {path}", flush=True)
        hist_int = np.zeros(len(LOGNDOT_CENTERS), dtype=np.float64)
        hist_esc = np.zeros_like(hist_int)
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            volume = box_volume_cmpc3(handle)
            n_total = int(handle["Ndot_int"].shape[0])

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                ndot_int = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
                fesc = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
                ndot_esc = ndot_int * fesc

                valid_int = np.isfinite(ndot_int) & (ndot_int > 0.0)
                valid_esc = np.isfinite(ndot_esc) & (ndot_esc > 0.0)
                if np.any(valid_int):
                    hist_int += np.histogram(np.log10(ndot_int[valid_int]), bins=LOGNDOT_EDGES, weights=ndot_int[valid_int])[0]
                if np.any(valid_esc):
                    hist_esc += np.histogram(np.log10(ndot_esc[valid_esc]), bins=LOGNDOT_EDGES, weights=ndot_esc[valid_esc])[0]

        payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"snap{snap:03d}_volume_cMpc3"] = np.asarray(volume, dtype=np.float64)
        payload[f"snap{snap:03d}_hist_int"] = hist_int
        payload[f"snap{snap:03d}_hist_esc"] = hist_esc

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    return payload


def density_curves(hist: np.ndarray, volume: float) -> tuple[np.ndarray, np.ndarray]:
    differential = hist / (volume * DEX)
    cumulative = np.cumsum(hist[::-1])[::-1] / volume
    return np.where(differential > 0.0, differential, np.nan), np.where(cumulative > 0.0, cumulative, np.nan)


def redshift_colormap(stats: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float], np.ndarray]:
    mini_stats: dict[str, np.ndarray] = {"snaps": np.asarray(stats["snaps"], dtype=np.int32)}
    for snap in np.asarray(stats["snaps"], dtype=int):
        key = f"snap{snap:03d}_z"
        if key in stats:
            mini_stats[key] = np.asarray(stats[key], dtype=np.float64)
    return fig07.redshift_colormap(mini_stats)


def plot(force: bool = False, *, paper_style: bool = False) -> Path:
    setup_style()
    if paper_style:
        plt.rcParams.update({"axes.labelsize": 13.52, "xtick.labelsize": 11.62,
                             "ytick.labelsize": 11.62, "legend.fontsize": 10.0})
    stats = load_stats(force=force)
    snaps = [int(snap) for snap in np.asarray(stats["snaps"], dtype=int) if f"snap{int(snap):03d}_z" in stats]
    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats)

    fig, (ax_cum, ax_diff) = plt.subplots(
        2,
        1,
        figsize=(3.45, 4.95),
        sharex=True,
        gridspec_kw={"hspace": 0.0},
    )
    fig.patch.set_facecolor(FIG_BG)

    all_diff = []
    all_cum = []
    for snap in sorted(snaps, key=lambda s: z_by_snap[s], reverse=True):
        color = cmap(norm(z_by_snap[snap]))
        volume = float(stats[f"snap{snap:03d}_volume_cMpc3"])
        diff_int, cum_int = density_curves(np.asarray(stats[f"snap{snap:03d}_hist_int"], dtype=float), volume)
        diff_esc, cum_esc = density_curves(np.asarray(stats[f"snap{snap:03d}_hist_esc"], dtype=float), volume)

        all_diff.extend([diff_int, diff_esc])
        all_cum.extend([cum_int, cum_esc])
        main_lw = 2.25
        dash_lw = 2.05
        ax_cum.plot(
            NDOT_CENTERS,
            cum_esc,
            color=color,
            lw=main_lw,
            path_effects=line_outline(main_lw, extra=1.25),
            zorder=3.0,
        )
        ax_cum.plot(
            NDOT_CENTERS,
            cum_int,
            color=color,
            lw=dash_lw,
            ls="--",
            alpha=0.96,
            path_effects=line_outline(dash_lw, extra=1.10),
            zorder=3.0,
        )
        ax_diff.plot(
            NDOT_CENTERS,
            diff_esc,
            color=color,
            lw=main_lw,
            path_effects=line_outline(main_lw, extra=1.25),
            zorder=3.0,
        )
        ax_diff.plot(
            NDOT_CENTERS,
            diff_int,
            color=color,
            lw=dash_lw,
            ls="--",
            alpha=0.96,
            path_effects=line_outline(dash_lw, extra=1.10),
            zorder=3.0,
        )

    for ax in (ax_cum, ax_diff):
        ax.set_facecolor(PANEL_BG)
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10.0**LOGNDOT_EDGES[0], 10.0**LOGNDOT_EDGES[-1])
        ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.55, alpha=0.92)
        ax.tick_params(which="both", direction="in", top=False, right=False, color="black", labelcolor="black")
        ax.tick_params(which="major", length=5.0, width=1.10)
        ax.tick_params(which="minor", length=2.7, width=0.78)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)

    ax_cum.spines["bottom"].set_visible(False)
    ax_cum.tick_params(which="both", bottom=False)
    ax_diff.tick_params(which="both", top=False)

    ax_cum.set_ylim(1.0e48, 1.2e52)
    ax_diff.set_ylim(1.0e48, 1.2e52)
    formatter = LogFormatterMathtext(base=10)
    ax_cum.yaxis.set_major_locator(FixedLocator([1.0e49, 1.0e50, 1.0e51, 1.0e52]))
    ax_diff.yaxis.set_major_locator(FixedLocator([1.0e48, 1.0e49, 1.0e50, 1.0e51]))
    ax_cum.yaxis.set_major_formatter(formatter)
    ax_diff.yaxis.set_major_formatter(formatter)
    ax_cum.set_ylabel(r"$\Phi(>\dot{N})\ [\#\,{\rm s}^{-1}\,{\rm cMpc}^{-3}]$")
    ax_diff.set_ylabel(r"$\phi\ [\#\,{\rm s}^{-1}\,{\rm cMpc}^{-3}\,{\rm dex}^{-1}]$")
    ax_cum.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax_diff.yaxis.set_label_coords(YLABEL_X, 0.5)
    ax_diff.set_xlabel(r"$\mathrm{Halo}\ \ \dot N\ [\mathrm{photons\ s^{-1}}]$")
    plt.setp(ax_cum.get_xticklabels(), visible=False)

    legend_main_lw = 2.45
    legend_dash_lw = 2.25
    handles = [
        Line2D(
            [0],
            [0],
            color="#2b2b2b",
            lw=legend_main_lw,
            label="Escaped",
            path_effects=line_outline(legend_main_lw, extra=1.25),
        ),
        Line2D(
            [0],
            [0],
            color="#2b2b2b",
            lw=legend_dash_lw,
            ls="--",
            label="Intrinsic",
            path_effects=line_outline(legend_dash_lw, extra=1.10),
        ),
    ]
    ax_cum.legend(handles=handles, loc="lower left", handlelength=2.6,
                  borderpad=0.12, labelspacing=0.30, frameon=paper_style,
                  facecolor="white", edgecolor="none", framealpha=0.88)

    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.11, top=0.895)
    cax = fig.add_axes([0.175, 0.895, 0.80, 0.022])
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    if paper_style:
        from lyc_plot_style import compact_figure_bbox
        cbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
        fig.align_ylabels((ax_cum, ax_diff))
        export_bbox = compact_figure_bbox(fig)
    else:
        export_bbox = redshift_figure_bbox(fig, cbar)

    out = OUTPATH
    fig.savefig(out, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
    fig.savefig(out.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    return out


if __name__ == "__main__":
    plot()
