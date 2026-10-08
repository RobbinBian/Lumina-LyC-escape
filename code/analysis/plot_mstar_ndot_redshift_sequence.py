#!/usr/bin/env python3
"""
Stellar-mass number density and LyC photon-rate locus across redshift.

The figure mirrors a compact two-panel catalog diagnostic: the upper panel
shows the differential and cumulative stellar-mass number densities, while the
lower panel shows the corresponding intrinsic and escaped halo ionizing photon
rates using full-catalog percentile ridges rather than point samples.  Axes use
physical values with log scaling rather than pre-logged plotted data.  The
companion atlas decomposes the LyC budget into intrinsic production, escaped
production, and escape efficiency at four representative redshifts.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import (
    FixedFormatter,
    FixedLocator,
    FuncFormatter,
    LogFormatterMathtext,
    LogLocator,
    NullFormatter,
)

import plot_sphinx_style_diagnostics as fig07
import smith_plot_style as smith
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "mstar_ndot_redshift_sequence_no086_v2_all15.npz"
LEGACY_CACHE = CACHE_DIR / "mstar_ndot_redshift_sequence_v3.npz"

# 2026-08-19: 102/106 ADDED. They were held out while their catalogs were
# being rebuilt. Both are now promoted in catalogs_newgc (25.83M/27.26M rows)
# and clear both checks: _diag_vintage_crossing.py gives 0.00% of Ndot_int>0
# rows on star-free groups and a bit-identical M_200 against the group
# catalogue, and _diag_gid_gaps.py puts their largest contiguous gid gap at
# 180k/206k, on the same smooth trend as 97 (131k) and 111 (236k), not the
# 15.6M/7.5M an older note claimed. Their 1e8-1e9 Msun share is 8.5%/7.8%,
# likewise on trend between 97 (9.0%) and 111 (6.9%).
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# 2026-08-19: 136 dropped (imposed-UVB continuation run) and 24 added in
# its place, so the atlas keeps its five panels and now spans z=15.0 to
# z=4.75 entirely within the self-consistent RT branch.
ATLAS_SNAPS = (24, 36, 57, 80, 121)
F_ESC_CLOUD = 0.18
CHUNK_SIZE = 850_000
ATLAS_MSTAR_COARSEN = 2
ATLAS_NDOT_COARSEN = 2
ATLAS_FESC_COARSEN = 2
ATLAS_DISPLAY_SMOOTH_SIGMA = 0.5
ATLAS_RIDGE_MIN_COUNT = 50.0
ATLAS_RIDGE_SAVGOL_WINDOW = 5
ATLAS_NDOT_LABEL_TICKS = [1.0e48, 1.0e50, 1.0e52, 1.0e54]

LOGMSTAR_EDGES = np.arange(5.5, 11.35, 0.15)
MSTAR_EDGES = 10.0**LOGMSTAR_EDGES
MSTAR_CENTERS = 10.0 ** (0.5 * (LOGMSTAR_EDGES[:-1] + LOGMSTAR_EDGES[1:]))
LOGNDOT_EDGES = np.arange(47.0, 55.65, 0.10)
NDOT_EDGES = 10.0**LOGNDOT_EDGES
LOGNDOT_CENTERS = 0.5 * (LOGNDOT_EDGES[:-1] + LOGNDOT_EDGES[1:])
NDOT_CENTERS = 10.0**LOGNDOT_CENTERS
LOGFESC_EDGES = np.arange(-3.0, np.log10(0.2401), 0.05)
FESC_EDGES = 10.0**LOGFESC_EDGES
LOGFESC_CENTERS = 0.5 * (LOGFESC_EDGES[:-1] + LOGFESC_EDGES[1:])
FESC_CENTERS = 10.0**LOGFESC_CENTERS

COLORS = (
    "#5E3C99",
    "#3B7BBF",
    "#0072B2",
    "#009E73",
    "#66A61E",
    "0.42",
    "#cf4c2a",
    "0.28",
    "#111111",
)

LOG_MINOR_SUBS = np.arange(2, 10)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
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
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def decade_ticks(xmin: float, xmax: float) -> list[float]:
    lo = int(np.ceil(np.log10(xmin)))
    hi = int(np.floor(np.log10(xmax)))
    return [10.0**power for power in range(lo, hi + 1)]


def log_minor_ticks(xmin: float, xmax: float) -> list[float]:
    if xmin <= 0 or xmax <= 0:
        return []
    lo = int(np.floor(np.log10(xmin))) - 1
    hi = int(np.ceil(np.log10(xmax))) + 1
    ticks: list[float] = []
    for power in range(lo, hi + 1):
        decade = 10.0**power
        ticks.extend(float(sub * decade) for sub in LOG_MINOR_SUBS)
    return [tick for tick in ticks if xmin < tick < xmax]


def edge_suppressed_log_formatter(
    ticks: list[float] | tuple[float, ...] | np.ndarray,
    *,
    hide_first: bool = False,
    hide_last: bool = False,
    show_only: list[float] | tuple[float, ...] | np.ndarray | None = None,
) -> FuncFormatter:
    tick_values = np.asarray(ticks, dtype=float)
    first = float(tick_values[0])
    last = float(tick_values[-1])
    show_values = None if show_only is None else np.asarray(show_only, dtype=float)
    base_formatter = LogFormatterMathtext(base=10.0)

    def _fmt(value: float, _pos: int | None = None) -> str:
        if hide_first and np.isclose(value, first, rtol=1.0e-10, atol=0.0):
            return ""
        if hide_last and np.isclose(value, last, rtol=1.0e-10, atol=0.0):
            return ""
        if show_values is not None and not np.any(np.isclose(value, show_values, rtol=1.0e-10, atol=0.0)):
            return ""
        return base_formatter(value)

    return FuncFormatter(_fmt)


def sparse_label_ticks(
    ticks: list[float] | tuple[float, ...] | np.ndarray,
    *,
    dense_threshold: int = 5,
) -> list[float]:
    values = list(np.asarray(ticks, dtype=float))
    if len(values) < dense_threshold:
        return values
    sparse = values[1::2]
    if not sparse:
        sparse = values
    return sparse


def apply_log_tick_style(
    ax: plt.Axes,
    *,
    x_major_ticks: list[float] | tuple[float, ...] | np.ndarray | None = None,
    y_major_ticks: list[float] | tuple[float, ...] | np.ndarray | None = None,
    x_label_ticks: list[float] | tuple[float, ...] | np.ndarray | None = None,
    x_formatter=None,
    y_formatter=None,
    hide_first_x: bool = False,
    hide_last_x: bool = False,
    skip_y: bool = False,
) -> None:
    if x_major_ticks is None:
        ax.xaxis.set_major_locator(LogLocator(base=10.0))
        ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    else:
        ax.xaxis.set_major_locator(FixedLocator(x_major_ticks))
        if x_formatter is None:
            x_formatter = edge_suppressed_log_formatter(
                x_major_ticks,
                hide_first=hide_first_x,
                hide_last=hide_last_x,
                show_only=x_label_ticks,
            )
        ax.xaxis.set_major_formatter(x_formatter)
    ax.xaxis.set_minor_locator(FixedLocator(log_minor_ticks(*ax.get_xlim())))
    ax.xaxis.set_minor_formatter(NullFormatter())

    if not skip_y:
        if y_major_ticks is None:
            ax.yaxis.set_major_locator(LogLocator(base=10.0))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
        else:
            ax.yaxis.set_major_locator(FixedLocator(y_major_ticks))
            if y_formatter is not None:
                ax.yaxis.set_major_formatter(y_formatter)
        ax.yaxis.set_minor_locator(FixedLocator(log_minor_ticks(*ax.get_ylim())))
        ax.yaxis.set_minor_formatter(NullFormatter())

    ax.tick_params(which="major", direction="in", top=True, right=True, length=6.0, width=0.85)
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=2.4, width=0.65)


def fixed_width_bin_groups(n_bins: int, width: int) -> list[tuple[int, int]]:
    if width <= 1:
        return [(i, i + 1) for i in range(n_bins)]
    return [(i, min(i + width, n_bins)) for i in range(0, n_bins, width)]


def grouped_edges(edges: np.ndarray, groups: list[tuple[int, int]]) -> np.ndarray:
    if not groups:
        return np.asarray(edges, dtype=float)
    indices = [groups[0][0]] + [stop for _start, stop in groups]
    return np.asarray(edges, dtype=float)[indices]


def grouped_log_centers(edges: np.ndarray) -> np.ndarray:
    return 10.0 ** (0.5 * (np.log10(edges[:-1]) + np.log10(edges[1:])))


def sum_2d_groups(
    values: np.ndarray,
    x_groups: list[tuple[int, int]],
    y_groups: list[tuple[int, int]],
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.zeros((len(x_groups), len(y_groups)), dtype=float)
    for i, (x0, x1) in enumerate(x_groups):
        for j, (y0, y1) in enumerate(y_groups):
            out[i, j] = np.nansum(values[x0:x1, y0:y1])
    return out


def catalog_path(snap: int, model: str = "dtm") -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{model}.hdf5"


def box_volume_cmpc3(snap: int) -> float:
    with h5py.File(catalog_path(snap), "r") as handle:
        box_cmpc = float(handle.attrs["BoxSize"]) / 1000.0 / float(handle.attrs["HubbleParam"])
    return box_cmpc**3


def add_dustfree_escaped_stats(payload: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dirty = False
    for snap in np.asarray(payload["snaps"], dtype=int):
        have_esc = f"snap{snap:03d}_mstar_ndot_esc_dustfree_hist2d" in payload
        have_fesc = f"snap{snap:03d}_mstar_fesc_dustfree_hist2d" in payload
        if have_esc and have_fesc:
            continue
        path = catalog_path(int(snap), "dustfree")
        if not path.exists():
            continue

        print(f"[read] snap{snap:03d} dustfree {path}", flush=True)
        hist2d_esc = np.zeros((len(MSTAR_CENTERS), len(NDOT_CENTERS)), dtype=np.float64)
        hist2d_fesc = np.zeros((len(MSTAR_CENTERS), len(FESC_CENTERS)), dtype=np.float64)
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as f:
            h = float(f.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(f["M_stars"].shape[0])

            if f"snap{snap:03d}_volume_cMpc3" not in payload:
                box_cmpc = float(f.attrs["BoxSize"]) / 1000.0 / h
                payload[f"snap{snap:03d}_volume_cMpc3"] = np.asarray(box_cmpc**3, dtype=np.float64)

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d} dustfree: {start:,}/{n_total:,}", flush=True)

                mstar = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * mass_unit
                ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
                fesc = F_ESC_CLOUD * np.clip(np.asarray(f["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
                ndot_esc = ndot * fesc
                valid_m = np.isfinite(mstar) & (mstar >= MSTAR_EDGES[0]) & (mstar < MSTAR_EDGES[-1])
                escaped = valid_m & np.isfinite(ndot_esc) & (ndot_esc > 0)
                valid_fesc = valid_m & np.isfinite(fesc) & (fesc > 0) & np.isfinite(ndot) & (ndot > 0)
                if np.any(escaped):
                    hist2d_esc += np.histogram2d(
                        mstar[escaped], ndot_esc[escaped], bins=[MSTAR_EDGES, NDOT_EDGES]
                    )[0]
                if np.any(valid_fesc):
                    hist2d_fesc += np.histogram2d(
                        mstar[valid_fesc], fesc[valid_fesc], bins=[MSTAR_EDGES, FESC_EDGES]
                    )[0]

        payload[f"snap{snap:03d}_mstar_ndot_esc_dustfree_hist2d"] = hist2d_esc
        payload[f"snap{snap:03d}_mstar_fesc_dustfree_hist2d"] = hist2d_fesc
        dirty = True

    if dirty:
        np.savez_compressed(CACHE, **payload)
        print(f"[write] {CACHE}", flush=True)
    return payload


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logmstar_edges": LOGMSTAR_EDGES,
        "mstar_edges": MSTAR_EDGES,
        "mstar_centers": MSTAR_CENTERS,
        "logndot_edges": LOGNDOT_EDGES,
        "ndot_edges": NDOT_EDGES,
        "ndot_centers": NDOT_CENTERS,
        "logfesc_edges": LOGFESC_EDGES,
        "fesc_edges": FESC_EDGES,
        "fesc_centers": FESC_CENTERS,
    }

    for snap in SNAPS:
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue

        print(f"[read] snap{snap:03d} {path}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as f:
            z = float(f.attrs["Redshift"])
            h = float(f.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(f["M_stars"].shape[0])

            count_total = np.zeros(len(MSTAR_CENTERS), dtype=np.float64)
            count_active = np.zeros_like(count_total)
            hist2d = np.zeros((len(MSTAR_CENTERS), len(NDOT_CENTERS)), dtype=np.float64)
            hist2d_esc = np.zeros_like(hist2d)
            hist2d_fesc = np.zeros((len(MSTAR_CENTERS), len(FESC_CENTERS)), dtype=np.float64)

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mstar = np.asarray(f["M_stars"][start:stop], dtype=np.float64) * mass_unit
                ndot = np.asarray(f["Ndot_int"][start:stop], dtype=np.float64)
                fesc = F_ESC_CLOUD * np.clip(np.asarray(f["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
                ndot_esc = ndot * fesc
                valid_m = np.isfinite(mstar) & (mstar >= MSTAR_EDGES[0]) & (mstar < MSTAR_EDGES[-1])
                active = valid_m & np.isfinite(ndot) & (ndot > 0)
                escaped = active & np.isfinite(ndot_esc) & (ndot_esc > 0)
                valid_fesc = active & np.isfinite(fesc) & (fesc > 0)
                if np.any(valid_m):
                    count_total += np.histogram(mstar[valid_m], bins=MSTAR_EDGES)[0]
                if np.any(active):
                    count_active += np.histogram(mstar[active], bins=MSTAR_EDGES)[0]
                    hist2d += np.histogram2d(mstar[active], ndot[active], bins=[MSTAR_EDGES, NDOT_EDGES])[0]
                if np.any(escaped):
                    hist2d_esc += np.histogram2d(
                        mstar[escaped], ndot_esc[escaped], bins=[MSTAR_EDGES, NDOT_EDGES]
                    )[0]
                if np.any(valid_fesc):
                    hist2d_fesc += np.histogram2d(
                        mstar[valid_fesc], fesc[valid_fesc], bins=[MSTAR_EDGES, FESC_EDGES]
                    )[0]

            box_cmpc = float(f.attrs["BoxSize"]) / 1000.0 / h
            payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)
            payload[f"snap{snap:03d}_volume_cMpc3"] = np.asarray(box_cmpc**3, dtype=np.float64)
            payload[f"snap{snap:03d}_count_total"] = count_total
            payload[f"snap{snap:03d}_count_active"] = count_active
            payload[f"snap{snap:03d}_mstar_ndot_hist2d"] = hist2d
            payload[f"snap{snap:03d}_mstar_ndot_esc_hist2d"] = hist2d_esc
            payload[f"snap{snap:03d}_mstar_fesc_hist2d"] = hist2d_fesc

    return add_dustfree_escaped_stats(payload)


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        if not force and LEGACY_CACHE.exists():
            with np.load(LEGACY_CACHE, allow_pickle=False) as data:
                payload = {key: data[key] for key in data.files}
            if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
                return build_cache()
            return add_dustfree_escaped_stats(payload)
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    return add_dustfree_escaped_stats(payload)


def redshift_label(z: float) -> str:
    return rf"$z={z:.2f}$"


def redshift_colormap(stats: dict[str, np.ndarray]):
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS


def percentile_ridge(
    hist2d: np.ndarray,
    y_centers: np.ndarray = NDOT_CENTERS,
    min_count: float = 30.0,
) -> np.ndarray:
    out = np.full((hist2d.shape[0], 3), np.nan, dtype=np.float64)
    for i, row in enumerate(hist2d):
        n = float(np.sum(row))
        if n < min_count:
            continue
        cdf = np.cumsum(row) / n
        out[i] = np.interp([0.16, 0.50, 0.84], cdf, np.log10(y_centers))
    return 10.0 ** out


def smooth_frequency_display(freq: np.ndarray, sigma: float = ATLAS_DISPLAY_SMOOTH_SIGMA) -> np.ndarray:
    if sigma <= 0:
        return freq
    freq = np.asarray(freq, dtype=float)
    smooth = gaussian_filter(freq, sigma=sigma, mode="nearest")
    has_data = np.sum(freq, axis=1, keepdims=True) > 0.0
    smooth_sum = np.sum(smooth, axis=1, keepdims=True)
    smooth = np.divide(smooth, smooth_sum, out=np.zeros_like(smooth), where=smooth_sum > 0.0)
    return np.where(has_data, smooth, 0.0)


def smoothed_row_frequency_from_counts(
    hist: np.ndarray,
    sigma: float = ATLAS_DISPLAY_SMOOTH_SIGMA,
) -> np.ndarray:
    hist = np.asarray(hist, dtype=float)
    if sigma > 0:
        hist = gaussian_filter(hist, sigma=sigma, mode="nearest")
    row_sum = np.sum(hist, axis=1, keepdims=True)
    return np.divide(hist, row_sum, out=np.zeros_like(hist), where=row_sum > 0.0)


def smooth_ridge_log(ridge: np.ndarray, window: int = ATLAS_RIDGE_SAVGOL_WINDOW) -> np.ndarray:
    if window < 3:
        return ridge
    out = np.asarray(ridge, dtype=float).copy()
    if window % 2 == 0:
        window += 1
    for col in range(out.shape[1]):
        values = out[:, col]
        finite = np.isfinite(values) & (values > 0.0)
        start = 0
        while start < len(values):
            while start < len(values) and not finite[start]:
                start += 1
            stop = start
            while stop < len(values) and finite[stop]:
                stop += 1
            length = stop - start
            if length >= window:
                log_values = np.log10(values[start:stop])
                out[start:stop, col] = 10.0 ** savgol_filter(log_values, window_length=window, polyorder=2)
            start = stop
    return out


def selected_atlas_snaps(stats: dict[str, np.ndarray]) -> list[int]:
    available = {int(s) for s in np.asarray(stats["snaps"], dtype=int) if f"snap{int(s):03d}_z" in stats}
    return [snap for snap in ATLAS_SNAPS if snap in available]


def plot(force: bool = False) -> Path:
    setup_style()
    stats = load_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int) if f"snap{int(s):03d}_z" in stats]
    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats)

    fig, (ax_phi, ax_cum) = plt.subplots(
        2,
        1,
        figsize=(3.35, 4.45),
        sharex=True,
        gridspec_kw={"hspace": 0.0},
    )

    dex_width = np.diff(LOGMSTAR_EDGES)
    for snap in sorted(snaps, key=lambda item: z_by_snap[item], reverse=True):
        color = cmap(norm(z_by_snap[snap]))
        total = np.asarray(stats[f"snap{snap:03d}_count_total"], dtype=float)
        volume = float(stats.get(f"snap{snap:03d}_volume_cMpc3", box_volume_cmpc3(snap)))
        phi = np.divide(
            total,
            volume * dex_width,
            out=np.full_like(total, np.nan, dtype=float),
            where=(volume > 0.0) & (dex_width > 0.0),
        )
        cumulative = np.cumsum(total[::-1])[::-1] / volume
        phi = np.where(phi > 0.0, phi, np.nan)
        cumulative = np.where(cumulative > 0.0, cumulative, np.nan)

        ax_phi.plot(
            MSTAR_CENTERS,
            phi,
            color=color,
            lw=1.25,
            alpha=0.95,
        )
        ax_cum.plot(MSTAR_CENTERS, cumulative, color=color, lw=1.25, alpha=0.95)

    for ax in (ax_phi, ax_cum):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(MSTAR_EDGES[0], MSTAR_EDGES[-1])
        ax.set_ylim(1.0e-9, None)
        ax.grid(True, which="major", color="0.84", lw=0.45)
        ax.tick_params(which="both", direction="in", top=True, right=True)

    ax_phi.set_xlabel("")
    ax_phi.set_ylabel(r"$\phi(M_\star)\ [\#\,{\rm cMpc}^{-3}\,{\rm dex}^{-1}]$")
    ax_cum.set_xlabel(r"$M_\star\ [{\rm M}_\odot]$")
    ax_cum.set_ylabel(r"$\Phi(>M_\star)\ [\#\,{\rm cMpc}^{-3}]$")

    fig.subplots_adjust(left=0.190, right=0.965, bottom=0.12, top=0.845)
    cax = fig.add_axes([0.190, 0.880, 0.775, 0.020])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)
    out = OUT_DIR / "fig08_mstar_ndot_redshift_sequence.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_density_atlas(force: bool = False) -> Path:
    setup_style()
    stats = load_stats(force=force)
    snaps = selected_atlas_snaps(stats)
    photon_norm = LogNorm(vmin=1.0e-3, vmax=1.0)
    fesc_norm = LogNorm(vmin=1.0e-3, vmax=1.0)
    mstar_groups = fixed_width_bin_groups(len(MSTAR_EDGES) - 1, ATLAS_MSTAR_COARSEN)
    ndot_groups = fixed_width_bin_groups(len(NDOT_EDGES) - 1, ATLAS_NDOT_COARSEN)
    fesc_groups = fixed_width_bin_groups(len(FESC_EDGES) - 1, ATLAS_FESC_COARSEN)
    mstar_edges = grouped_edges(MSTAR_EDGES, mstar_groups)
    ndot_edges = grouped_edges(NDOT_EDGES, ndot_groups)
    fesc_edges = grouped_edges(FESC_EDGES, fesc_groups)
    mstar_centers = grouped_log_centers(mstar_edges)
    ndot_centers = grouped_log_centers(ndot_edges)
    fesc_centers = grouped_log_centers(fesc_edges)

    ncols_fig = len(ATLAS_SNAPS)
    fig, axes = plt.subplots(2, ncols_fig, figsize=(8.05 * ncols_fig / 4, 3.55), sharex=True)
    int_mesh = None
    esc_mesh = None
    fesc_mesh = None
    ncols = axes.shape[1]
    x_major_ticks = decade_ticks(mstar_edges[0], mstar_edges[-1])
    x_label_ticks = sparse_label_ticks(x_major_ticks)
    y_ndot_ticks = decade_ticks(ndot_edges[0], ndot_edges[-1])

    fesc_freq_floor = 1.0e-3
    for icol, snap in enumerate(snaps):
        ax = axes[0, icol]
        z = float(stats[f"snap{snap:03d}_z"])
        hist2d = sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_fesc_dustfree_hist2d"], dtype=float),
            mstar_groups,
            fesc_groups,
        )
        hist2d_dust = sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_fesc_hist2d"], dtype=float),
            mstar_groups,
            fesc_groups,
        )
        row_sum = np.sum(hist2d, axis=1, keepdims=True)
        freq = np.divide(hist2d, row_sum, out=np.zeros_like(hist2d), where=row_sum > 0.0)
        masked = np.ma.masked_where(freq.T <= 0.0, freq.T)
        fesc_mesh = ax.pcolormesh(
            mstar_edges,
            fesc_edges,
            masked,
            cmap="viridis",
            norm=fesc_norm,
            shading="auto",
            rasterized=True,
        )
        ridge = percentile_ridge(hist2d, fesc_centers, min_count=ATLAS_RIDGE_MIN_COUNT)
        ok = np.isfinite(ridge[:, 1]) & (ridge[:, 1] > 0)
        ax.plot(mstar_centers[ok], ridge[ok, 1], color="white", lw=1.05)
        ax.plot(mstar_centers[ok], ridge[ok, 0], color="white", lw=0.62, ls="--")
        ax.plot(mstar_centers[ok], ridge[ok, 2], color="white", lw=0.62, ls="--")
        ridge_dust = percentile_ridge(hist2d_dust, fesc_centers, min_count=ATLAS_RIDGE_MIN_COUNT)
        ok_dust = np.isfinite(ridge_dust[:, 1]) & (ridge_dust[:, 1] > 0)
        ax.plot(mstar_centers[ok_dust], ridge_dust[ok_dust, 1], color="#d62728", lw=0.95, ls=":")
        ok_dust_lo = np.isfinite(ridge_dust[:, 0]) & (ridge_dust[:, 0] > 0)
        ok_dust_hi = np.isfinite(ridge_dust[:, 2]) & (ridge_dust[:, 2] > 0)
        ax.plot(mstar_centers[ok_dust_lo], ridge_dust[ok_dust_lo, 0], color="#d62728", lw=0.5, ls=":")
        ax.plot(mstar_centers[ok_dust_hi], ridge_dust[ok_dust_hi, 2], color="#d62728", lw=0.5, ls=":")
        ax.axhline(F_ESC_CLOUD, color="0.25", lw=0.6, ls="--", alpha=0.85)
        ax.set_title(redshift_label(z), fontsize=8.6, pad=2.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(mstar_edges[0], mstar_edges[-1])
        ax.set_ylim(max(fesc_edges[0], fesc_freq_floor), fesc_edges[-1])
        apply_log_tick_style(
            ax,
            x_major_ticks=x_major_ticks,
            x_label_ticks=x_label_ticks,
            y_major_ticks=[1e-3, 1e-2, 1e-1, 0.18],
            hide_first_x=icol > 0,
            hide_last_x=icol < ncols - 1,
        )

    for icol, snap in enumerate(snaps):
        ax = axes[1, icol]
        hist_int = sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_ndot_hist2d"], dtype=float),
            mstar_groups,
            ndot_groups,
        )
        hist_esc = sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_ndot_esc_dustfree_hist2d"], dtype=float),
            mstar_groups,
            ndot_groups,
        )
        hist_esc_dust = sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_ndot_esc_hist2d"], dtype=float),
            mstar_groups,
            ndot_groups,
        )
        int_freq = smoothed_row_frequency_from_counts(hist_int)
        esc_freq = smoothed_row_frequency_from_counts(hist_esc)
        int_masked = np.ma.masked_where(int_freq.T < 1.0e-3, int_freq.T)
        esc_masked = np.ma.masked_where(esc_freq.T < 1.0e-3, esc_freq.T)
        int_mesh = ax.pcolormesh(
            mstar_edges,
            ndot_edges,
            int_masked,
            cmap="YlOrRd",
            norm=photon_norm,
            shading="auto",
            rasterized=True,
            alpha=0.58,
        )
        esc_mesh = ax.pcolormesh(
            mstar_edges,
            ndot_edges,
            esc_masked,
            cmap="PuBuGn",
            norm=photon_norm,
            shading="auto",
            rasterized=True,
            alpha=0.58,
        )

        for hist, color in ((hist_int, "black"), (hist_esc, "#0057ff")):
            ridge = smooth_ridge_log(percentile_ridge(hist, ndot_centers, min_count=ATLAS_RIDGE_MIN_COUNT))
            ok = np.isfinite(ridge[:, 1]) & (ridge[:, 1] > 0)
            ax.plot(mstar_centers[ok], ridge[ok, 1], color=color, lw=1.25)
            ax.plot(mstar_centers[ok], ridge[ok, 0], color=color, lw=0.82, ls="--")
            ax.plot(mstar_centers[ok], ridge[ok, 2], color=color, lw=0.82, ls="--")

        ridge_dust = smooth_ridge_log(percentile_ridge(hist_esc_dust, ndot_centers, min_count=ATLAS_RIDGE_MIN_COUNT))
        ok_dust = np.isfinite(ridge_dust[:, 1]) & (ridge_dust[:, 1] > 0)
        ax.plot(mstar_centers[ok_dust], ridge_dust[ok_dust, 1], color="#d62728", lw=0.85, ls=":")
        ok_dust_lo = np.isfinite(ridge_dust[:, 0]) & (ridge_dust[:, 0] > 0)
        ok_dust_hi = np.isfinite(ridge_dust[:, 2]) & (ridge_dust[:, 2] > 0)
        ax.plot(mstar_centers[ok_dust_lo], ridge_dust[ok_dust_lo, 0], color="#d62728", lw=0.45, ls=":")
        ax.plot(mstar_centers[ok_dust_hi], ridge_dust[ok_dust_hi, 2], color="#d62728", lw=0.45, ls=":")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(mstar_edges[0], mstar_edges[-1])
        ax.set_ylim(ndot_edges[0], ndot_edges[-1])
        apply_log_tick_style(
            ax,
            x_major_ticks=x_major_ticks,
            x_label_ticks=x_label_ticks,
            y_major_ticks=y_ndot_ticks,
            y_formatter=edge_suppressed_log_formatter(y_ndot_ticks, show_only=ATLAS_NDOT_LABEL_TICKS),
            hide_first_x=icol > 0,
            hide_last_x=icol < ncols - 1,
        )

    axes[1, 0].plot([], [], color="black", lw=1.25, label="Intrinsic")
    axes[1, 0].plot([], [], color="#0057ff", lw=1.25, label="Escaped (dust-free)")
    axes[1, 0].plot([], [], color="0.15", lw=0.82, ls="--", label=r"$\pm\sigma$")
    axes[1, 0].plot([], [], color="#d62728", lw=0.85, ls=":", label="With dust")
    axes[1, 0].legend(loc="lower right", fontsize=6.4, handlelength=1.8, labelspacing=0.18)

    for ax in axes[-1, :]:
        ax.set_xlabel(r"$M_\star\ [{\rm M}_\odot]$")
    axes[0, 0].set_ylabel(r"Halo $f_{\mathrm{esc}}$")
    axes[1, 0].set_ylabel(r"Halo $\dot{N}\ [{\rm s}^{-1}]$")
    for ax in axes[:, 1:].ravel():
        ax.set_yticklabels([])

    axes[0, 0].yaxis.set_major_formatter(
        FixedFormatter([r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$", r"$0.18$"])
    )
    for ax in axes[0, 1:]:
        ax.set_yticklabels([])

    fig.subplots_adjust(left=0.072, right=0.800, bottom=0.12, top=0.945, wspace=0.0, hspace=0.0)
    cb_x = axes[0, -1].get_position().x1
    cb_w = 0.008
    if fesc_mesh is not None:
        bbox = axes[0, -1].get_position()
        cax = fig.add_axes([cb_x, bbox.y0, cb_w, bbox.height])
        cb = fig.colorbar(fesc_mesh, cax=cax)
        cb.set_ticks([1e-2, 1e-1, 1.0])
        cb.set_ticklabels([r"$10^{-2}$", r"$10^{-1}$", r"$1$"])
        cb.set_label(r"Frequency (dex$^{-1}$)")
    if int_mesh is not None:
        bbox = axes[1, -1].get_position()
        cax = fig.add_axes([cb_x, bbox.y0, cb_w, bbox.height])
        cb = fig.colorbar(int_mesh, cax=cax)
        cb.set_ticks([])
    if esc_mesh is not None:
        bbox = axes[1, -1].get_position()
        cax = fig.add_axes([cb_x + cb_w, bbox.y0, cb_w, bbox.height])
        cb = fig.colorbar(esc_mesh, cax=cax)
        cb.ax.yaxis.set_ticks_position("right")
        cb.ax.tick_params(labelleft=False, labelright=True)
        cb.set_label(r"Frequency (dex$^{-1}$)")

    out = OUT_DIR / "fig08b_mstar_ndot_density_atlas.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    plot(force=False)
    plot_density_atlas(force=False)


if __name__ == "__main__":
    main()
