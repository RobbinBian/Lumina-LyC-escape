#!/usr/bin/env python3
"""
Question-driven exploratory figures for the Lumina LyC paper.

These figures deliberately keep close to the existing atlas/density style, but
each one is organized around a scientific question rather than a single
correlation.  They are meant as candidates for turning distribution plots into
diagnostic or discovery figures.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm, Normalize


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "discovery_exploration"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "discovery_exploration"
PROP_CACHE = (
    ROOT
    / "figures"
    / "_intermediate_cache"
    / "modern_astrophysics_series"
    / "property_escape_sweep_grid_no086_parttype4mstar_no074_102_106_111_v1.npz"
)
GEOM_CACHE = (
    ROOT
    / "figures"
    / "_intermediate_cache"
    / "geometry_effects"
    / "geometry_metrics_no086_v1.npz"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

F_ESC_CLOUD = 0.18
SNAPS = (36, 57, 80, 121)
CHUNK_SIZE = 900_000
MIN_COUNT = 50

LOGM_EDGES = np.arange(8.0, 12.85, 0.12)
LOGM_CENTERS = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])
LOGF_EDGES = np.linspace(-4.0, np.log10(F_ESC_CLOUD), 55)
LOGF_CENTERS = 0.5 * (LOGF_EDGES[:-1] + LOGF_EDGES[1:])
RESID_EDGES = np.linspace(-1.25, 0.30, 53)
RESID_CENTERS = 0.5 * (RESID_EDGES[:-1] + RESID_EDGES[1:])

PHASE_CACHE = CACHE_DIR / "phase_space_budget_dust_selected4_v1.npz"
SUMMARY_PATH = OUT_DIR / "discovery_exploration_notes.md"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.8,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.8,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int, variant: str) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def axis_log_labels(ax: plt.Axes, *, xlabel: bool = True, ylabel: bool = True) -> None:
    ax.set_xlim(LOGM_EDGES[0], LOGM_EDGES[-1])
    ax.set_ylim(-2.0, LOGF_EDGES[-1])
    ax.xaxis.set_major_locator(mticker.FixedLocator([8, 9, 10, 11, 12]))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([r"$10^8$", r"$10^9$", r"$10^{10}$", r"$10^{11}$", r"$10^{12}$"]))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_locator(mticker.FixedLocator([-2, -1, np.log10(F_ESC_CLOUD)]))
    ax.yaxis.set_major_formatter(
        mticker.FixedFormatter([r"$10^{-2}$", r"$10^{-1}$", r"$0.18$"])
    )
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.2))
    if xlabel:
        ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel(r"Halo $f_{\rm esc}$")
        ax.tick_params(labelleft=True)
    else:
        ax.tick_params(labelleft=False)


def axis_resid_labels(ax: plt.Axes, *, xlabel: bool = True, ylabel: bool = True) -> None:
    ax.set_xlim(LOGM_EDGES[0], LOGM_EDGES[-1])
    ax.set_ylim(RESID_EDGES[0], RESID_EDGES[-1])
    ax.xaxis.set_major_locator(mticker.FixedLocator([8, 9, 10, 11, 12]))
    ax.xaxis.set_major_formatter(mticker.FixedFormatter([r"$10^8$", r"$10^9$", r"$10^{10}$", r"$10^{11}$", r"$10^{12}$"]))
    ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_locator(mticker.FixedLocator([-1.0, -0.5, 0.0, 0.25]))
    ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.1))
    if xlabel:
        ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel(r"$\Delta\log f_{\rm esc}$")
        ax.tick_params(labelleft=True)
    else:
        ax.tick_params(labelleft=False)


def percentile_curve_from_hist(hist: np.ndarray, y_centers: np.ndarray, q: float = 0.5) -> np.ndarray:
    out = np.full(hist.shape[0], np.nan, dtype=float)
    for i, row in enumerate(hist):
        total = float(np.nansum(row))
        if total < MIN_COUNT:
            continue
        cdf = np.cumsum(row) / total
        out[i] = np.interp(q, cdf, y_centers)
    return out


def weighted_median_from_1d(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if np.count_nonzero(ok) == 0:
        return np.nan
    x = x[ok]
    w = w[ok]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(0.5, cdf, x))


def build_phase_cache() -> dict[str, np.ndarray]:
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logm_edges": LOGM_EDGES,
        "logf_edges": LOGF_EDGES,
    }

    for snap in SNAPS:
        dtm_path = catalog_path(snap, "dtm")
        df_path = catalog_path(snap, "dustfree")
        print(f"[read] snap{snap:03d}: {dtm_path.name} + {df_path.name}", flush=True)

        hist_count = np.zeros((len(LOGM_CENTERS), len(LOGF_CENTERS)), dtype=np.float64)
        hist_int = np.zeros_like(hist_count)
        hist_esc = np.zeros_like(hist_count)
        hist_loss = np.zeros_like(hist_count)
        hist_df_esc = np.zeros_like(hist_count)
        hist_dtm_on_df = np.zeros_like(hist_count)
        hist_count_df = np.zeros_like(hist_count)

        total_int = 0.0
        total_esc = 0.0
        total_df_esc = 0.0
        total_loss = 0.0

        with h5py.File(dtm_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(
            df_path, "r", rdcc_nbytes=256 * 1024 * 1024
        ) as ff:
            z = float(fd.attrs["Redshift"])
            h = float(fd.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(fd["gid"].shape[0])
            n_df_total = int(ff["gid"].shape[0])
            direct_pair_rows = n_df_total == n_total
            gid_df_all = None
            if not direct_pair_rows:
                gid_df_all = np.asarray(ff["gid"][:], dtype=np.int64)
                if np.any(gid_df_all[1:] < gid_df_all[:-1]):
                    raise RuntimeError(f"snap{snap:03d}: dustfree gid is not sorted, cannot align cheaply")

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                gid_d = np.asarray(fd["gid"][start:stop], dtype=np.int64)
                ndot = np.asarray(fd["Ndot_int"][start:stop], dtype=np.float64)
                mhalo = np.asarray(fd["M_200"][start:stop], dtype=np.float64) * mass_unit
                f_dtm = np.asarray(fd["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                if direct_pair_rows:
                    gid_f = np.asarray(ff["gid"][start:stop], dtype=np.int64)
                    if gid_d.shape != gid_f.shape or not np.array_equal(gid_d, gid_f):
                        direct_pair_rows = False
                        gid_df_all = np.asarray(ff["gid"][:], dtype=np.int64)

                if direct_pair_rows:
                    f_df = np.asarray(ff["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                    pair_ok = np.ones_like(gid_d, dtype=bool)
                else:
                    assert gid_df_all is not None
                    idx = np.searchsorted(gid_df_all, gid_d)
                    pair_ok = (idx < n_df_total) & (gid_df_all[np.minimum(idx, n_df_total - 1)] == gid_d)
                    f_df = np.full(gid_d.shape, np.nan, dtype=np.float64)
                    if np.any(pair_ok):
                        f_df[pair_ok] = np.asarray(ff["f_esc"][idx[pair_ok]], dtype=np.float64) * F_ESC_CLOUD

                f_dtm = np.clip(f_dtm, 0.0, F_ESC_CLOUD)
                f_df = np.clip(f_df, 0.0, F_ESC_CLOUD)
                nesc = ndot * f_dtm
                nesc_df = ndot * f_df
                loss = np.clip(nesc_df - nesc, 0.0, None)

                base = (
                    np.isfinite(ndot)
                    & (ndot > 0)
                    & np.isfinite(mhalo)
                    & (mhalo > 0)
                    & np.isfinite(f_dtm)
                    & (f_dtm > 0)
                )
                if np.any(base):
                    logm = np.log10(mhalo[base])
                    logf = np.log10(np.clip(f_dtm[base], 10.0 ** LOGF_EDGES[0], F_ESC_CLOUD))
                    in_range = (
                        (logm >= LOGM_EDGES[0])
                        & (logm < LOGM_EDGES[-1])
                        & (logf >= LOGF_EDGES[0])
                        & (logf < LOGF_EDGES[-1])
                    )
                    logm = logm[in_range]
                    logf = logf[in_range]
                    hist_count += np.histogram2d(logm, logf, bins=[LOGM_EDGES, LOGF_EDGES])[0]
                    hist_int += np.histogram2d(logm, logf, bins=[LOGM_EDGES, LOGF_EDGES], weights=ndot[base][in_range])[0]
                    hist_esc += np.histogram2d(logm, logf, bins=[LOGM_EDGES, LOGF_EDGES], weights=nesc[base][in_range])[0]
                    total_int += float(np.sum(ndot[base]))
                    total_esc += float(np.sum(nesc[base]))

                base_df = (
                    np.isfinite(ndot)
                    & (ndot > 0)
                    & np.isfinite(mhalo)
                    & (mhalo > 0)
                    & pair_ok
                    & np.isfinite(f_df)
                    & (f_df > 0)
                )
                if np.any(base_df):
                    logm_df = np.log10(mhalo[base_df])
                    logf_df = np.log10(np.clip(f_df[base_df], 10.0 ** LOGF_EDGES[0], F_ESC_CLOUD))
                    in_range_df = (
                        (logm_df >= LOGM_EDGES[0])
                        & (logm_df < LOGM_EDGES[-1])
                        & (logf_df >= LOGF_EDGES[0])
                        & (logf_df < LOGF_EDGES[-1])
                    )
                    logm_df = logm_df[in_range_df]
                    logf_df = logf_df[in_range_df]
                    hist_count_df += np.histogram2d(logm_df, logf_df, bins=[LOGM_EDGES, LOGF_EDGES])[0]
                    hist_loss += np.histogram2d(logm_df, logf_df, bins=[LOGM_EDGES, LOGF_EDGES], weights=loss[base_df][in_range_df])[0]
                    hist_df_esc += np.histogram2d(logm_df, logf_df, bins=[LOGM_EDGES, LOGF_EDGES], weights=nesc_df[base_df][in_range_df])[0]
                    hist_dtm_on_df += np.histogram2d(logm_df, logf_df, bins=[LOGM_EDGES, LOGF_EDGES], weights=nesc[base_df][in_range_df])[0]
                    total_df_esc += float(np.sum(nesc_df[base_df]))
                    total_loss += float(np.sum(loss[base_df]))

        prefix = f"snap{snap:03d}"
        payload[f"{prefix}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"{prefix}_hist_count"] = hist_count
        payload[f"{prefix}_hist_int"] = hist_int
        payload[f"{prefix}_hist_esc"] = hist_esc
        payload[f"{prefix}_hist_count_df"] = hist_count_df
        payload[f"{prefix}_hist_loss"] = hist_loss
        payload[f"{prefix}_hist_df_esc"] = hist_df_esc
        payload[f"{prefix}_hist_dtm_on_df"] = hist_dtm_on_df
        payload[f"{prefix}_total_int"] = np.asarray(total_int, dtype=np.float64)
        payload[f"{prefix}_total_esc"] = np.asarray(total_esc, dtype=np.float64)
        payload[f"{prefix}_total_df_esc"] = np.asarray(total_df_esc, dtype=np.float64)
        payload[f"{prefix}_total_loss"] = np.asarray(total_loss, dtype=np.float64)

    np.savez_compressed(PHASE_CACHE, **payload)
    print(f"[write] {PHASE_CACHE}", flush=True)
    return payload


def load_phase_cache() -> dict[str, np.ndarray]:
    if not PHASE_CACHE.exists():
        return build_phase_cache()
    data = np.load(PHASE_CACHE)
    return {key: data[key] for key in data.files}


def peak_from_grid(grid: np.ndarray) -> tuple[float, float, float]:
    if not np.any(np.isfinite(grid)) or np.nanmax(grid) <= 0:
        return np.nan, np.nan, np.nan
    i, j = np.unravel_index(np.nanargmax(grid), grid.shape)
    return float(LOGM_CENTERS[i]), float(10.0 ** LOGF_CENTERS[j]), float(grid[i, j])


def residual_grid(weight_grid: np.ndarray, count_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = percentile_curve_from_hist(count_grid, LOGF_CENTERS, 0.5)
    out = np.zeros((len(LOGM_CENTERS), len(RESID_CENTERS)), dtype=float)
    for i in range(weight_grid.shape[0]):
        if not np.isfinite(med[i]):
            continue
        for j in range(weight_grid.shape[1]):
            w = float(weight_grid[i, j])
            if not np.isfinite(w) or w <= 0.0:
                continue
            r = LOGF_CENTERS[j] - med[i]
            k = int(np.searchsorted(RESID_EDGES, r, side="right") - 1)
            if 0 <= k < len(RESID_CENTERS):
                out[i, k] += w
    return out, med


def plot_escaped_budget_phase_space(stats: dict[str, np.ndarray]) -> list[str]:
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.32), sharex=True, sharey=True)
    mesh = None
    notes = []
    for col, snap in enumerate(SNAPS):
        ax = axes[col]
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        hist_esc = np.asarray(stats[f"{prefix}_hist_esc"], dtype=float)
        hist_count = np.asarray(stats[f"{prefix}_hist_count"], dtype=float)
        total_esc = float(stats[f"{prefix}_total_esc"])
        share = hist_esc / total_esc if total_esc > 0 else np.zeros_like(hist_esc)
        masked = np.ma.masked_where(share.T <= 1.0e-7, share.T)
        mesh = ax.pcolormesh(
            LOGM_EDGES,
            LOGF_EDGES,
            masked,
            cmap="inferno",
            norm=LogNorm(vmin=1.0e-7, vmax=max(2.0e-2, float(np.nanmax(share)))),
            shading="auto",
            rasterized=True,
        )
        med = percentile_curve_from_hist(hist_count, LOGF_CENTERS, 0.5)
        ok = np.isfinite(med)
        ax.plot(LOGM_CENTERS[ok], med[ok], color="white", lw=0.92)
        ax.plot(LOGM_CENTERS[ok], percentile_curve_from_hist(hist_count, LOGF_CENTERS, 0.16)[ok], color="white", lw=0.55, ls="--")
        ax.plot(LOGM_CENTERS[ok], percentile_curve_from_hist(hist_count, LOGF_CENTERS, 0.84)[ok], color="white", lw=0.55, ls="--")
        ax.text(0.93, 0.92, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8.2)
        axis_log_labels(ax, xlabel=True, ylabel=(col == 0))
        peak_m, peak_f, peak_share = peak_from_grid(share)
        notes.append(
            f"snap{snap:03d} z={z:.2f}: escaped-budget peak at logM={peak_m:.2f}, "
            f"fesc={peak_f:.3g}, bin share={peak_share:.3g}."
        )

    fig.subplots_adjust(left=0.085, right=0.895, bottom=0.19, top=0.96, wspace=0.0)
    cax = fig.add_axes([0.902, 0.19, 0.018, 0.77])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("escaped-photon share")
    out = OUT_DIR / "trial01_escaped_budget_phase_space.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def plot_escaped_budget_residual_phase_space(stats: dict[str, np.ndarray]) -> list[str]:
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.32), sharex=True, sharey=True)
    mesh = None
    notes = []
    for col, snap in enumerate(SNAPS):
        ax = axes[col]
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        hist_esc = np.asarray(stats[f"{prefix}_hist_esc"], dtype=float)
        hist_count = np.asarray(stats[f"{prefix}_hist_count"], dtype=float)
        total_esc = float(stats[f"{prefix}_total_esc"])
        grid, _med = residual_grid(hist_esc, hist_count)
        share = grid / total_esc if total_esc > 0 else np.zeros_like(grid)
        masked = np.ma.masked_where(share.T <= 1.0e-7, share.T)
        mesh = ax.pcolormesh(
            LOGM_EDGES,
            RESID_EDGES,
            masked,
            cmap="inferno",
            norm=LogNorm(vmin=1.0e-7, vmax=max(2.0e-2, float(np.nanmax(share)))),
            shading="auto",
            rasterized=True,
        )
        ax.axhline(0.0, color="white", lw=0.7, ls=":")
        ax.text(0.93, 0.92, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8.2)
        axis_resid_labels(ax, xlabel=True, ylabel=(col == 0))
        if np.any(share > 0):
            i, j = np.unravel_index(np.nanargmax(share), share.shape)
            notes.append(
                f"snap{snap:03d} z={z:.2f}: escaped-budget residual peak at "
                f"logM={LOGM_CENTERS[i]:.2f}, Delta log fesc={RESID_CENTERS[j]:.2f}, "
                f"bin share={share[i, j]:.3g}."
            )

    fig.subplots_adjust(left=0.085, right=0.895, bottom=0.19, top=0.96, wspace=0.0)
    cax = fig.add_axes([0.902, 0.19, 0.018, 0.77])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("escaped-photon share")
    out = OUT_DIR / "trial01b_escaped_budget_residual_phase_space.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def plot_dust_loss_phase_space(stats: dict[str, np.ndarray]) -> list[str]:
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.32), sharex=True, sharey=True)
    mesh = None
    notes = []
    for col, snap in enumerate(SNAPS):
        ax = axes[col]
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        hist_loss = np.asarray(stats[f"{prefix}_hist_loss"], dtype=float)
        hist_count = np.asarray(stats[f"{prefix}_hist_count_df"], dtype=float)
        total_loss = float(stats[f"{prefix}_total_loss"])
        share = hist_loss / total_loss if total_loss > 0 else np.zeros_like(hist_loss)
        masked = np.ma.masked_where(share.T <= 1.0e-7, share.T)
        vmax = max(2.0e-2, float(np.nanmax(share)) if np.any(share > 0) else 2.0e-2)
        mesh = ax.pcolormesh(
            LOGM_EDGES,
            LOGF_EDGES,
            masked,
            cmap="magma",
            norm=LogNorm(vmin=1.0e-7, vmax=vmax),
            shading="auto",
            rasterized=True,
        )
        med = percentile_curve_from_hist(hist_count, LOGF_CENTERS, 0.5)
        ok = np.isfinite(med)
        ax.plot(LOGM_CENTERS[ok], med[ok], color="white", lw=0.92)
        ax.plot(LOGM_CENTERS[ok], percentile_curve_from_hist(hist_count, LOGF_CENTERS, 0.16)[ok], color="white", lw=0.55, ls="--")
        ax.plot(LOGM_CENTERS[ok], percentile_curve_from_hist(hist_count, LOGF_CENTERS, 0.84)[ok], color="white", lw=0.55, ls="--")
        ax.text(0.93, 0.92, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8.2)
        axis_log_labels(ax, xlabel=True, ylabel=(col == 0))
        peak_m, peak_f, peak_share = peak_from_grid(share)
        global_loss = total_loss / float(stats[f"{prefix}_total_df_esc"]) if float(stats[f"{prefix}_total_df_esc"]) > 0 else np.nan
        notes.append(
            f"snap{snap:03d} z={z:.2f}: dust-loss peak at logM={peak_m:.2f}, "
            f"dustfree fesc={peak_f:.3g}, bin share={peak_share:.3g}; "
            f"box-integrated dust loss={global_loss:.3g}."
        )

    fig.subplots_adjust(left=0.085, right=0.895, bottom=0.19, top=0.96, wspace=0.0)
    cax = fig.add_axes([0.902, 0.19, 0.018, 0.77])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("dust-lost photon share")
    out = OUT_DIR / "trial02_dust_loss_phase_space.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def plot_dust_loss_residual_phase_space(stats: dict[str, np.ndarray]) -> list[str]:
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.32), sharex=True, sharey=True)
    mesh = None
    notes = []
    for col, snap in enumerate(SNAPS):
        ax = axes[col]
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        hist_loss = np.asarray(stats[f"{prefix}_hist_loss"], dtype=float)
        hist_count = np.asarray(stats[f"{prefix}_hist_count_df"], dtype=float)
        total_loss = float(stats[f"{prefix}_total_loss"])
        grid, _med = residual_grid(hist_loss, hist_count)
        share = grid / total_loss if total_loss > 0 else np.zeros_like(grid)
        masked = np.ma.masked_where(share.T <= 1.0e-7, share.T)
        vmax = max(2.0e-2, float(np.nanmax(share)) if np.any(share > 0) else 2.0e-2)
        mesh = ax.pcolormesh(
            LOGM_EDGES,
            RESID_EDGES,
            masked,
            cmap="magma",
            norm=LogNorm(vmin=1.0e-7, vmax=vmax),
            shading="auto",
            rasterized=True,
        )
        ax.axhline(0.0, color="white", lw=0.7, ls=":")
        ax.text(0.93, 0.92, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8.2)
        axis_resid_labels(ax, xlabel=True, ylabel=(col == 0))
        if np.any(share > 0):
            i, j = np.unravel_index(np.nanargmax(share), share.shape)
            notes.append(
                f"snap{snap:03d} z={z:.2f}: dust-loss residual peak at "
                f"logM={LOGM_CENTERS[i]:.2f}, Delta log fesc={RESID_CENTERS[j]:.2f}, "
                f"bin share={share[i, j]:.3g}."
            )

    fig.subplots_adjust(left=0.085, right=0.895, bottom=0.19, top=0.96, wspace=0.0)
    cax = fig.add_axes([0.902, 0.19, 0.018, 0.77])
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("dust-lost photon share")
    out = OUT_DIR / "trial02b_dust_loss_residual_phase_space.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def median_from_linear_fesc_hist(fesc_edges: np.ndarray, hist: np.ndarray) -> np.ndarray:
    centers = 0.5 * (fesc_edges[:-1] + fesc_edges[1:])
    out = np.full(hist.shape[0], np.nan, dtype=float)
    for i, row in enumerate(hist):
        total = float(np.sum(row))
        if total < MIN_COUNT:
            continue
        cdf = np.cumsum(row) / total
        out[i] = np.interp(0.5, cdf, centers)
    return out


def plot_mass_scale_mismatch() -> list[str]:
    stats = np.load(PROP_CACHE)
    snaps = [int(s) for s in stats["snaps"] if f"snap{int(s):03d}_mhalo_sum_esc" in stats.files]
    z = np.array([float(stats[f"snap{s:03d}_z"]) for s in snaps])
    order = np.argsort(z)[::-1]
    snaps = [snaps[i] for i in order]
    z = z[order]

    m_centers = np.asarray(stats["mhalo_centers"], dtype=float)
    logm_centers = np.log10(m_centers)
    fesc_edges = np.asarray(stats["fesc_edges"], dtype=float)

    peak_fesc_logm = []
    peak_esc_logm = []
    median_esc_logm = []
    peak_fesc_value = []
    peak_esc_fesc = []
    notes = []

    for snap in snaps:
        prefix = f"snap{snap:03d}_mhalo"
        count = np.asarray(stats[f"{prefix}_count"], dtype=float)
        sum_esc = np.asarray(stats[f"{prefix}_sum_esc"], dtype=float)
        med_fesc = median_from_linear_fesc_hist(fesc_edges, np.asarray(stats[f"{prefix}_hist_fesc"], dtype=float))
        ok = (count >= MIN_COUNT) & np.isfinite(med_fesc)
        if np.any(ok):
            i_f = np.nanargmax(np.where(ok, med_fesc, np.nan))
            i_e = np.nanargmax(sum_esc)
            peak_fesc_logm.append(logm_centers[i_f])
            peak_esc_logm.append(logm_centers[i_e])
            median_esc_logm.append(weighted_median_from_1d(logm_centers, sum_esc))
            peak_fesc_value.append(med_fesc[i_f])
            peak_esc_fesc.append(med_fesc[i_e])
            notes.append(
                f"snap{snap:03d} z={float(stats[f'snap{snap:03d}_z']):.2f}: "
                f"max median fesc at logM={logm_centers[i_f]:.2f}, "
                f"escaped-budget peak at logM={logm_centers[i_e]:.2f}."
            )
        else:
            peak_fesc_logm.append(np.nan)
            peak_esc_logm.append(np.nan)
            median_esc_logm.append(np.nan)
            peak_fesc_value.append(np.nan)
            peak_esc_fesc.append(np.nan)

    fig, axes = plt.subplots(2, 1, figsize=(3.65, 4.45), sharex=True)
    ax0, ax1 = axes
    ax0.plot(z, peak_fesc_logm, color="#2563eb", marker="o", lw=1.55, label="max median fesc")
    ax0.plot(z, peak_esc_logm, color="#be123c", marker="s", lw=1.55, label="escaped-budget peak")
    ax0.plot(z, median_esc_logm, color="0.25", marker="^", lw=1.35, ls="--", label="escaped-budget median")
    ax0.set_ylabel(r"$\log M_{\rm halo}$")
    ax0.set_ylim(8.0, 12.5)
    ax0.legend(loc="upper right", fontsize=6.7, handlelength=1.5)

    ax1.plot(z, peak_fesc_value, color="#2563eb", marker="o", lw=1.55, label="at max-fesc mass")
    ax1.plot(z, peak_esc_fesc, color="#be123c", marker="s", lw=1.55, label="at escaped peak")
    ax1.set_ylabel(r"median $f_{\rm esc}$")
    ax1.set_xlabel("Redshift")
    ax1.set_ylim(0.0, F_ESC_CLOUD * 1.06)
    ax1.yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.05, 0.10, 0.15, 0.18]))
    ax1.legend(loc="upper right", fontsize=6.7, handlelength=1.5)

    for ax in axes:
        ax.set_xlim(float(np.nanmax(z)) + 0.4, float(np.nanmin(z)) - 0.4)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())

    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.11, top=0.985, hspace=0.0)
    out = OUT_DIR / "trial03_fesc_emissivity_mass_mismatch.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def binned_line(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full_like(centers, np.nan, dtype=float)
    p16 = np.full_like(centers, np.nan, dtype=float)
    p84 = np.full_like(centers, np.nan, dtype=float)
    for i in range(len(centers)):
        sel = (x >= edges[i]) & (x < edges[i + 1]) & np.isfinite(y)
        if np.count_nonzero(sel) >= min_count:
            med[i] = np.nanmedian(y[sel])
            p16[i], p84[i] = np.nanpercentile(y[sel], [16, 84])
    return centers, med, p16, p84


def plot_geometry_residual_bridge() -> list[str]:
    if not GEOM_CACHE.exists():
        return ["geometry cache is not available, skipped geometry residual bridge."]
    data = np.load(GEOM_CACHE)
    snaps = [int(s) for s in data["snaps"] if f"snap{int(s):03d}_z" in data.files]
    snaps = sorted(snaps, key=lambda s: float(data[f"snap{s:03d}_z"]), reverse=True)
    variables = [
        ("a50_df", r"$A_{50}^{\rm dustfree}$", (0.24, 0.50), "#2563eb"),
        ("gini_df", "Gini", (0.0, 0.45), "#be123c"),
        ("dust_supp", r"$1-f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$", (-0.02, 0.75), "#f59e0b"),
    ]

    fig, axes = plt.subplots(len(variables), len(snaps), figsize=(6.5, 4.65), sharey=True)
    if len(snaps) == 1:
        axes = axes[:, None]
    notes = []

    for col, snap in enumerate(snaps):
        prefix = f"snap{snap:03d}_"
        z = float(data[prefix + "z"])
        y = np.asarray(data[prefix + "fesc_resid_dtm"], dtype=float)
        logm = np.asarray(data[prefix + "log_mhalo"], dtype=float)
        for row, (key, label, vrange, color) in enumerate(variables):
            ax = axes[row, col]
            x = np.asarray(data[prefix + key], dtype=float)
            valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(logm)
            sc = ax.scatter(
                x[valid],
                y[valid],
                c=logm[valid],
                s=9,
                cmap="viridis",
                vmin=11.0,
                vmax=12.8,
                linewidths=0,
                alpha=0.82,
                rasterized=True,
            )
            edges = np.linspace(vrange[0], vrange[1], 8)
            cx, med, p16, p84 = binned_line(x[valid], y[valid], edges)
            ok = np.isfinite(med)
            ax.plot(cx[ok], med[ok], color="black", lw=1.0)
            ax.plot(cx[ok], p16[ok], color="black", lw=0.65, ls="--")
            ax.plot(cx[ok], p84[ok], color="black", lw=0.65, ls="--")
            ax.axhline(0.0, color="0.70", lw=0.6, ls=":")
            ax.set_xlim(*vrange)
            ax.set_ylim(-0.42, 0.42)
            if col == 0:
                ax.set_ylabel(r"$\Delta \log f_{\rm esc}$")
            else:
                ax.set_yticklabels([])
            if row == len(variables) - 1:
                ax.set_xlabel(label)
            else:
                ax.set_xticklabels([])
            if row == 0:
                ax.text(0.92, 0.90, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.8)
            if np.count_nonzero(valid) > 5:
                corr = np.corrcoef(x[valid], y[valid])[0, 1]
                notes.append(f"snap{snap:03d} z={z:.2f}: corr({key}, DTM fesc residual)={corr:.2f}.")

    fig.subplots_adjust(left=0.105, right=0.895, bottom=0.115, top=0.965, wspace=0.0, hspace=0.0)
    cax = fig.add_axes([0.902, 0.115, 0.018, 0.85])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label(r"$\log M_{\rm halo}$")
    out = OUT_DIR / "trial04_geometry_residual_bridge.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def plot_geometry_direct_conditionals() -> list[str]:
    if not GEOM_CACHE.exists():
        return ["geometry cache is not available, skipped direct geometry conditionals."]
    data = np.load(GEOM_CACHE)
    snaps = [int(s) for s in data["snaps"] if f"snap{int(s):03d}_z" in data.files]
    snaps = sorted(snaps, key=lambda s: float(data[f"snap{s:03d}_z"]), reverse=True)
    variables = [
        ("a50_df", r"$A_{50}^{\rm dustfree}$", (0.24, 0.50)),
        ("gini_df", "Gini", (0.0, 0.45)),
        ("dust_supp", r"$1-f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$", (-0.02, 0.75)),
    ]
    mass_bins = [
        (11.0, 11.5, r"$11.0-11.5$", "#2563eb"),
        (11.5, 12.0, r"$11.5-12.0$", "#be123c"),
        (12.0, 13.5, r"$>12.0$", "#059669"),
    ]

    fig, axes = plt.subplots(len(snaps), len(variables), figsize=(6.55, 4.75), sharey=True)
    if len(snaps) == 1:
        axes = axes[None, :]
    notes = []

    for row_snap, snap in enumerate(snaps):
        prefix = f"snap{snap:03d}_"
        z = float(data[prefix + "z"])
        logm = np.asarray(data[prefix + "log_mhalo"], dtype=float)
        fesc = np.asarray(data[prefix + "fesc_dtm"], dtype=float)
        base = np.isfinite(logm) & np.isfinite(fesc) & (fesc >= 0.0)
        for col, (key, label, vrange) in enumerate(variables):
            ax = axes[row_snap, col]
            x = np.asarray(data[prefix + key], dtype=float)
            valid = base & np.isfinite(x)
            ax.scatter(
                x[valid],
                fesc[valid],
                s=4.0,
                color="0.70",
                alpha=0.22,
                linewidths=0,
                rasterized=True,
            )
            for lo, hi, mlabel, color in mass_bins:
                sel = valid & (logm >= lo) & (logm < hi)
                if np.count_nonzero(sel) < 8:
                    continue
                edges = np.linspace(vrange[0], vrange[1], 8)
                min_count = 6 if np.count_nonzero(sel) < 80 else 20
                cx, med, p16, p84 = binned_line(x[sel], fesc[sel], edges, min_count=min_count)
                ok = np.isfinite(med)
                if np.count_nonzero(ok) < 2:
                    continue
                ax.plot(cx[ok], med[ok], color=color, lw=1.25, label=mlabel if row_snap == 0 and col == 0 else None)
                ax.fill_between(cx[ok], p16[ok], p84[ok], color=color, alpha=0.10, lw=0)

                if np.count_nonzero(sel) >= 10:
                    corr = np.corrcoef(x[sel], fesc[sel])[0, 1]
                    notes.append(
                        f"snap{snap:03d} z={z:.2f}, logM={lo:.1f}-{hi:.1f}: "
                        f"corr({key}, fesc)={corr:.2f}, N={np.count_nonzero(sel)}."
                    )

            ax.set_xlim(*vrange)
            ax.set_ylim(0.0, F_ESC_CLOUD * 1.02)
            ax.yaxis.set_major_locator(mticker.FixedLocator([0.0, 0.05, 0.10, 0.15, 0.18]))
            ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.025))
            if col == 0:
                ax.set_ylabel(r"Halo $f_{\rm esc}^{\rm DTM}$")
            else:
                ax.tick_params(labelleft=False)
            if row_snap == len(snaps) - 1:
                ax.set_xlabel(label)
            else:
                ax.tick_params(labelbottom=False)
            if row_snap == 0:
                ax.set_title(label, fontsize=8.2, pad=3.0)
            if col == 0:
                ax.text(0.06, 0.90, rf"$z={z:.1f}$", transform=ax.transAxes, ha="left", va="top", fontsize=7.8)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    axes[0, 0].legend(loc="lower right", fontsize=6.4, handlelength=1.5)
    fig.subplots_adjust(left=0.105, right=0.985, bottom=0.12, top=0.945, wspace=0.0, hspace=0.06)
    out = OUT_DIR / "trial04b_geometry_direct_conditionals.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return notes


def write_summary(all_notes: dict[str, list[str]]) -> None:
    lines = [
        "# Discovery Exploration Notes",
        "",
        "These are exploratory figures made to test whether each panel can answer a scientific question rather than only show a correlation.",
        "",
        "## trial01_escaped_budget_phase_space",
        "",
        "Question: Which combinations of halo mass and escape efficiency actually dominate the escaped LyC budget?",
        "",
        "Observation:",
    ]
    lines.extend([f"- {note}" for note in all_notes.get("trial01", [])])
    lines.extend(
        [
            "",
            "Interpretation: If the escaped-photon peak is offset from the highest-fesc locus, the key result is a production-efficiency trade-off rather than a monotonic fesc trend.",
            "",
            "## trial02_dust_loss_phase_space",
            "",
            "Question: Does dust act as a nearly uniform correction, or does it preferentially remove photons from specific leaker populations?",
            "",
            "Observation:",
        ]
    )
    lines.extend([f"- {note}" for note in all_notes.get("trial02", [])])
    lines.extend(
        [
            "",
            "Interpretation: A concentrated dust-loss peak would justify discussing dust as a selective attenuation of otherwise escaping channels.",
            "",
            "## trial03_fesc_emissivity_mass_mismatch",
            "",
            "Question: Are the haloes with the highest typical fesc the same haloes that dominate the escaped emissivity?",
            "",
            "Observation:",
        ]
    )
    lines.extend([f"- {note}" for note in all_notes.get("trial03", [])])
    lines.extend(
        [
            "",
            "Interpretation: This is the compact version of the non-trivial result: escaped emissivity is set by the balance between photon production and transmission.",
            "",
            "## trial04b_geometry_direct_conditionals",
            "",
            "Question: At fixed massive-halo mass, do angular escape-channel metrics directly track halo fesc?",
            "",
            "Observation:",
        ]
    )
    lines.extend([f"- {note}" for note in all_notes.get("trial04b", [])])
    lines.extend(
        [
            "",
            "Interpretation: This direct conditional view is preferred over residual plots because each coloured curve is a fixed halo-mass bin; the trend can be read directly from the axes.",
            "",
        ]
    )
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[write] {SUMMARY_PATH}", flush=True)


def main() -> None:
    setup_style()
    stats = load_phase_cache()
    notes = {
        "trial01": plot_escaped_budget_phase_space(stats),
        "trial02": plot_dust_loss_phase_space(stats),
        "trial03": plot_mass_scale_mismatch(),
        "trial04b": plot_geometry_direct_conditionals(),
    }
    write_summary(notes)


if __name__ == "__main__":
    main()
