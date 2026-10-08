#!/usr/bin/env python3
"""
Atlas-style halo LyC diagnostics versus halo mass.

This mirrors the compact 2x4 atlas layout used in the reference paper figure:
each column is a representative redshift, the top row shows the halo escape
fraction distribution versus halo mass, and the bottom row shows the intrinsic
and escaped photon-rate distributions versus halo mass.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.ticker import AutoMinorLocator, FixedFormatter, FixedLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"

SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 102, 106, 111, 116, 121)
ATLAS_SNAPS = (36, 57, 80, 121)
F_ESC_CLOUD = 0.18

MHALO_RANGE = (9.0, 12.5)
FESC_RANGE = (-3.0, np.log10(F_ESC_CLOUD))
NDOT_RANGE = (45.0, 56.0)

N_BINS = 50
N_STATS = 25
CHUNK_SIZE = 850_000

FREQ_NORM = LogNorm(vmin=1.0e-3, vmax=1.0)
CMAP_TOP = "Blues"
CMAP_BOT = "viridis"


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 8.8,
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "xtick.minor.size": 2.2,
        "ytick.minor.size": 2.2,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "legend.frameon": False,
        "savefig.dpi": 320,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def load_catalog(snap: int) -> dict[str, np.ndarray | float]:
    path = catalog_path(snap)
    with h5py.File(path, "r") as handle:
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        out: dict[str, np.ndarray | float] = {
            "snap": float(snap),
            "z": float(handle.attrs["Redshift"]),
            "M_200": np.asarray(handle["M_200"][:], dtype=np.float64) * mass_unit,
            "f_esc": np.clip(np.asarray(handle["f_esc"][:], dtype=np.float64) * F_ESC_CLOUD, 0.0, F_ESC_CLOUD),
            "Ndot_int": np.asarray(handle["Ndot_int"][:], dtype=np.float64),
        }
    return out


def selected_atlas_snaps() -> list[int]:
    return [snap for snap in ATLAS_SNAPS if catalog_path(snap).exists()]


def freq_hist2d(logx: np.ndarray, logy: np.ndarray, xrange: tuple[float, float], yrange: tuple[float, float]):
    xedges = np.linspace(xrange[0], xrange[1], N_BINS + 1)
    yedges = np.linspace(yrange[0], yrange[1], N_BINS + 1)
    dy = yedges[1] - yedges[0]
    H, _, _ = np.histogram2d(logx, logy, bins=[xedges, yedges])
    col_sum = H.sum(axis=1, keepdims=True)
    col_sum[col_sum == 0] = np.nan
    Hn = H / col_sum / dy
    return Hn, xedges, yedges


def binned_stats(logx: np.ndarray, logy: np.ndarray, xrange: tuple[float, float], min_count: int = 30):
    edges = np.linspace(xrange[0], xrange[1], N_STATS + 1)
    cx = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(cx), np.nan)
    p16 = np.full(len(cx), np.nan)
    p84 = np.full(len(cx), np.nan)
    for i in range(len(cx)):
        m = (logx >= edges[i]) & (logx < edges[i + 1]) & np.isfinite(logy)
        if m.sum() >= min_count:
            med[i] = np.median(logy[m])
            p16[i] = np.percentile(logy[m], 16)
            p84[i] = np.percentile(logy[m], 84)
    return cx, med, p16, p84


def set_log_ticks(ax: plt.Axes, axis: str, vrange: tuple[float, float]) -> None:
    lo, hi = vrange
    ticks = [v for v in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)]
    labels = [rf"$10^{{{v}}}$" for v in ticks]
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)


def draw_fesc_panel(ax: plt.Axes, logx: np.ndarray, log_fesc: np.ndarray, xrange: tuple[float, float], add_legend: bool = False):
    Hn, xe, ye = freq_hist2d(logx, log_fesc, xrange, FESC_RANGE)
    ax.pcolormesh(xe, ye, Hn.T, cmap=CMAP_TOP, norm=FREQ_NORM, rasterized=True)

    cx, med, p16, p84 = binned_stats(logx, log_fesc, xrange)
    ok = np.isfinite(med)
    ax.plot(cx[ok], med[ok], color="r", lw=1.5)
    ax.plot(cx[ok], p16[ok], color="r", lw=0.9, ls="--")
    ax.plot(cx[ok], p84[ok], color="r", lw=0.9, ls="--")

    ax.set_xlim(xrange)
    ax.set_ylim(FESC_RANGE)
    if add_legend:
        ax.legend(
            handles=[
                plt.Line2D([], [], color="r", lw=1.5, label="Median"),
                plt.Line2D([], [], color="r", lw=0.9, ls="--", label=r"$\pm\sigma$"),
            ],
            loc="lower right",
            fontsize=8,
            framealpha=0.8,
        )


def draw_ndot_panel(
    ax: plt.Axes,
    logx: np.ndarray,
    log_nint: np.ndarray,
    log_nesc: np.ndarray,
    xrange: tuple[float, float],
    add_legend: bool = False,
):
    Hn_i, xe, ye = freq_hist2d(logx, log_nint, xrange, NDOT_RANGE)
    Hn_e, _, _ = freq_hist2d(logx, log_nesc, xrange, NDOT_RANGE)
    Hn = 0.5 * (np.nan_to_num(Hn_i) + np.nan_to_num(Hn_e))
    Hn[Hn == 0] = np.nan

    ax.pcolormesh(xe, ye, Hn.T, cmap=CMAP_BOT, norm=FREQ_NORM, rasterized=True)

    for log_n, color, label in [
        (log_nint, "k", "Intrinsic"),
        (log_nesc, "#0057ff", "Escaped"),
    ]:
        cx, med, p16, p84 = binned_stats(logx, log_n, xrange)
        ok = np.isfinite(med)
        ax.plot(cx[ok], med[ok], color=color, lw=1.5, label=label)
        ax.plot(cx[ok], p16[ok], color=color, lw=0.9, ls="--")
        ax.plot(cx[ok], p84[ok], color=color, lw=0.9, ls="--")

    ax.set_xlim(xrange)
    ax.set_ylim(NDOT_RANGE)
    if add_legend:
        ax.legend(
            handles=[
                plt.Line2D([], [], color="k", lw=1.5, label="Intrinsic"),
                plt.Line2D([], [], color="#0057ff", lw=1.5, label="Escaped"),
                plt.Line2D([], [], color="k", lw=0.9, ls="--", label=r"$\pm\sigma$"),
            ],
            loc="upper left",
            fontsize=8,
            framealpha=0.8,
        )


def make_figure(cats: list[dict[str, np.ndarray | float]], out_path: Path) -> None:
    n_cols = len(cats)
    fig = plt.figure(figsize=(3.5 * n_cols + 1.5, 7.5))
    gs = fig.add_gridspec(
        2,
        n_cols + 1,
        left=0.08,
        right=0.90,
        bottom=0.10,
        top=0.96,
        hspace=0.05,
        wspace=0.04,
        width_ratios=[1] * n_cols + [0.07],
    )

    sm_top = ScalarMappable(cmap=CMAP_TOP, norm=FREQ_NORM)
    sm_bot = ScalarMappable(cmap=CMAP_BOT, norm=FREQ_NORM)
    sm_top.set_array([])
    sm_bot.set_array([])

    top_mesh = None
    bot_mesh = None
    for col, d in enumerate(cats):
        z = float(d["z"])
        M = np.asarray(d["M_200"], dtype=np.float64)
        fe = np.asarray(d["f_esc"], dtype=np.float64)
        nd = np.asarray(d["Ndot_int"], dtype=np.float64)

        base = (M > 1.0e9) & np.isfinite(fe) & (fe > 0) & np.isfinite(nd) & (nd > 0)
        logx = np.log10(M[base])
        log_fesc = np.log10(fe[base])
        log_nint = np.log10(nd[base])
        log_nesc = np.log10(nd[base] * fe[base])

        ax_top = fig.add_subplot(gs[0, col])
        draw_fesc_panel(ax_top, logx, log_fesc, MHALO_RANGE, add_legend=(col == 0))
        ax_top.text(
            0.05,
            0.05,
            rf"$z = {z:.1f}$",
            transform=ax_top.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0),
        )
        if col == 0:
            ax_top.set_ylabel(r"Halo $f_{\rm esc}$")
            set_log_ticks(ax_top, axis="y", vrange=FESC_RANGE)
        else:
            ax_top.tick_params(labelleft=False, labelright=False)
        ax_top.set_xticklabels([])
        ax_top.tick_params(which="both", direction="in", top=True, right=True, labelright=False)
        set_log_ticks(ax_top, axis="x", vrange=MHALO_RANGE)
        ax_top.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax_top.xaxis.set_minor_formatter(NullFormatter())
        ax_top.yaxis.set_major_locator(FixedLocator([-3.0, -2.0, -1.0, np.log10(F_ESC_CLOUD)]))
        ax_top.yaxis.set_major_formatter(
            FixedFormatter([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$0.18$"])
        )
        ax_top.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax_top.yaxis.set_minor_formatter(NullFormatter())

        ax_bot = fig.add_subplot(gs[1, col])
        draw_ndot_panel(ax_bot, logx, log_nint, log_nesc, MHALO_RANGE, add_legend=(col == 0))
        if col == 0:
            ax_bot.set_ylabel(r"Halo $\dot{N}$ (photons s$^{-1}$)")
            set_log_ticks(ax_bot, axis="y", vrange=NDOT_RANGE)
        else:
            ax_bot.tick_params(labelleft=False, labelright=False)
        ax_bot.set_xlabel(r"$M_{\rm halo}\;(M_\odot)$")
        ax_bot.tick_params(which="both", direction="in", top=True, right=True, labelright=False)
        set_log_ticks(ax_bot, axis="x", vrange=MHALO_RANGE)
        ax_bot.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax_bot.xaxis.set_minor_formatter(NullFormatter())
        set_log_ticks(ax_bot, axis="y", vrange=NDOT_RANGE)
        ax_bot.yaxis.set_minor_locator(AutoMinorLocator(5))
        ax_bot.yaxis.set_minor_formatter(NullFormatter())

    cax_top = fig.add_subplot(gs[0, n_cols])
    cax_bot = fig.add_subplot(gs[1, n_cols])
    cb_top = fig.colorbar(sm_top, cax=cax_top)
    cb_bot = fig.colorbar(sm_bot, cax=cax_bot)
    cb_top.set_label(r"Frequency (dex$^{-1}$)", fontsize=9)
    cb_bot.set_label(r"Frequency (dex$^{-1}$)", fontsize=9)
    cb_top.ax.tick_params(labelsize=8)
    cb_bot.ax.tick_params(labelsize=8)

    fig.savefig(out_path, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snaps = selected_atlas_snaps()
    cats = [load_catalog(snap) for snap in snaps]
    out = OUT_DIR / "fig_halo_fesc_ndot_density_atlas.png"
    make_figure(cats, out)


if __name__ == "__main__":
    main()
