#!/usr/bin/env python3
"""Massive-halo angular morphology as a function of leaker strength.

Only halos with stored angular maps enter this figure.  The aim is not to
explain all rare leakers, but to test whether the massive halos that dominate
the late-time bright end escape through broad solid angles or narrow channels.
"""

from __future__ import annotations

from pathlib import Path
import shutil

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FixedLocator, MaxNLocator, NullFormatter

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE_PATH = CACHE_DIR / "massive_leaker_morphology_lines_v1.npz"

F_ESC_CLOUD = 0.18
N_SIDE_MAP = 10
N_PIX_MAP = 12 * N_SIDE_MAP * N_SIDE_MAP
MAP_CHUNK = 4096

# Representative map snapshots.  snap086 is intentionally omitted because we
# have treated it as suspect in several current figures.
# Every snapshot whose catalog carries a massive map, not the six that were
# listed when the figure only drew three. 048 is left out: it has 3 mapped
# haloes. 066/086 are included once their geometry caches exist.
SNAPSHOTS = (57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
PERCENTILE_EDGES = np.asarray([0, 35, 55, 70, 82, 90, 95, 98, 100], dtype=float)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.82,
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


def catalog_path(snap: int, model: str) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{model}.hdf5"


def ring_pixel_vectors(nside: int = N_SIDE_MAP) -> np.ndarray:
    lon: list[float] = []
    lat: list[float] = []
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)
    for ipix in range(1, npix + 1):
        if ipix <= ncap:
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ipix)))
            iphi = ipix - 2 * iring * (iring - 1)
            z_coord = 1.0 - iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        elif ipix <= npix - ncap:
            ip = ipix - ncap - 1
            iring = ip // (4 * nside) + nside
            iphi = ip % (4 * nside) + 1
            z_coord = (2 * nside - iring) * 2.0 / (3.0 * nside)
            shift = 0.5 if ((iring + nside) % 2 == 0) else 0.0
            phi = (iphi - shift) * np.pi / (2.0 * nside)
        else:
            ip = npix - ipix + 1
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ip)))
            iphi = ip - 2 * iring * (iring - 1)
            z_coord = -1.0 + iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        lon.append(((phi + np.pi) % (2.0 * np.pi)) - np.pi)
        lat.append(np.arcsin(np.clip(z_coord, -1.0, 1.0)))
    lon_arr = np.asarray(lon)
    lat_arr = np.asarray(lat)
    cos_lat = np.cos(lat_arr)
    return np.column_stack((cos_lat * np.cos(lon_arr), cos_lat * np.sin(lon_arr), np.sin(lat_arr)))


PIXEL_VECTORS = ring_pixel_vectors()


def scalar_indices_for_gids(gid: np.ndarray, target_gid: np.ndarray) -> np.ndarray:
    order = np.argsort(gid)
    sorted_gid = gid[order]
    loc = np.searchsorted(sorted_gid, target_gid)
    ok = (loc < sorted_gid.size) & (sorted_gid[loc] == target_gid)
    out = np.full(target_gid.size, -1, dtype=np.int64)
    out[ok] = order[loc[ok]]
    return out


def gini_rows(arr: np.ndarray) -> np.ndarray:
    x = np.sort(np.clip(arr, 0.0, None), axis=1)
    total = np.sum(x, axis=1)
    idx = np.arange(1, arr.shape[1] + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = 2.0 * np.sum(x * idx, axis=1) / (arr.shape[1] * total) - (arr.shape[1] + 1.0) / arr.shape[1]
    return np.where(total > 0.0, val, np.nan)


def a50_rows(arr: np.ndarray) -> np.ndarray:
    x = np.sort(np.clip(arr, 0.0, None), axis=1)[:, ::-1]
    total = np.sum(x, axis=1)
    csum = np.cumsum(x, axis=1)
    hit = csum >= 0.5 * total[:, None]
    idx = np.argmax(hit, axis=1) + 1
    return np.where(total > 0.0, idx / arr.shape[1], np.nan)


def top10_rows(arr: np.ndarray) -> np.ndarray:
    n_top = max(1, int(np.ceil(0.10 * arr.shape[1])))
    x = np.clip(arr, 0.0, None)
    top = np.partition(x, -n_top, axis=1)[:, -n_top:]
    total = np.sum(x, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0.0, np.sum(top, axis=1) / total, np.nan)


def dipole_rows(arr: np.ndarray) -> np.ndarray:
    x = np.clip(arr, 0.0, None).astype(np.float64, copy=False)
    total = np.sum(x, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = np.divide(x, total[:, None], out=np.zeros_like(x), where=total[:, None] > 0.0)
    vec = weights @ PIXEL_VECTORS
    return np.where(total > 0.0, np.linalg.norm(vec, axis=1), np.nan)


def load_common_ids(fd: h5py.File, ff: h5py.File) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mg_d = np.asarray(fd["massive_gid"][:], dtype=np.int64)
    mg_f = np.asarray(ff["massive_gid"][:], dtype=np.int64)
    common, idx_d, idx_f = np.intersect1d(mg_d, mg_f, return_indices=True)
    scalar_d = scalar_indices_for_gids(np.asarray(fd["gid"][:], dtype=np.int64), common)
    scalar_f = scalar_indices_for_gids(np.asarray(ff["gid"][:], dtype=np.int64), common)
    ok = (scalar_d >= 0) & (scalar_f >= 0)
    return common[ok], idx_d[ok], idx_f[ok], scalar_d[ok], scalar_f[ok]


def compute_map_metrics(map_ds: h5py.Dataset, row_idx: np.ndarray) -> dict[str, np.ndarray]:
    n = row_idx.size
    out = {
        "a50": np.full(n, np.nan, dtype=np.float64),
        "gini": np.full(n, np.nan, dtype=np.float64),
        "top10": np.full(n, np.nan, dtype=np.float64),
        "dipole": np.full(n, np.nan, dtype=np.float64),
    }
    for start in range(0, n, MAP_CHUNK):
        stop = min(start + MAP_CHUNK, n)
        maps = F_ESC_CLOUD * np.asarray(map_ds[row_idx[start:stop]], dtype=np.float64)
        out["a50"][start:stop] = a50_rows(maps)
        out["gini"][start:stop] = gini_rows(maps)
        out["top10"][start:stop] = top10_rows(maps)
        out["dipole"][start:stop] = dipole_rows(maps)
    return out


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE_PATH.exists() and not force:
        with np.load(CACHE_PATH, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    payload: dict[str, np.ndarray] = {"snaps": np.asarray([], dtype=np.int32)}
    snaps_ok: list[int] = []

    for snap in SNAPSHOTS:
        p_d = catalog_path(snap, "dtm")
        p_f = catalog_path(snap, "dustfree")
        if not p_d.exists() or not p_f.exists():
            continue
        with h5py.File(p_d, "r") as fd, h5py.File(p_f, "r") as ff:
            if "map" not in fd or "map" not in ff or "massive_gid" not in fd or "massive_gid" not in ff:
                continue
            z = float(fd.attrs["Redshift"])
            h = float(fd.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            gid, idx_d, idx_f, scalar_d, scalar_f = load_common_ids(fd, ff)
            if gid.size == 0:
                continue
            mhalo = np.asarray(fd["M_200"][scalar_d], dtype=np.float64) * mass_unit
            ndot = np.asarray(fd["Ndot_int"][scalar_d], dtype=np.float64)
            fesc_d = F_ESC_CLOUD * np.clip(np.asarray(fd["f_esc"][scalar_d], dtype=np.float64), 0.0, None)
            fesc_f = F_ESC_CLOUD * np.clip(np.asarray(ff["f_esc"][scalar_f], dtype=np.float64), 0.0, None)
            valid = (
                np.isfinite(mhalo)
                & (mhalo > 0.0)
                & np.isfinite(ndot)
                & (ndot > 0.0)
                & np.isfinite(fesc_d)
                & np.isfinite(fesc_f)
            )
            gid = gid[valid]
            idx_d = idx_d[valid]
            idx_f = idx_f[valid]
            mhalo = mhalo[valid]
            ndot = ndot[valid]
            fesc_d = fesc_d[valid]
            fesc_f = fesc_f[valid]

            print(f"[read] snap{snap:03d} z={z:.3f} maps={gid.size}", flush=True)
            metrics_d = compute_map_metrics(fd["map"], idx_d)
            metrics_f = compute_map_metrics(ff["map"], idx_f)

        prefix = f"snap{snap:03d}"
        snaps_ok.append(snap)
        payload[f"{prefix}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"{prefix}_gid"] = gid
        payload[f"{prefix}_log_mhalo"] = np.log10(mhalo)
        payload[f"{prefix}_ndot_int"] = ndot
        payload[f"{prefix}_fesc_dtm"] = fesc_d
        payload[f"{prefix}_fesc_dustfree"] = fesc_f
        payload[f"{prefix}_nesc_dtm"] = ndot * fesc_d
        payload[f"{prefix}_nesc_dustfree"] = ndot * fesc_f
        for key, value in metrics_d.items():
            payload[f"{prefix}_{key}_dtm"] = value
        for key, value in metrics_f.items():
            payload[f"{prefix}_{key}_dustfree"] = value

    payload["snaps"] = np.asarray(snaps_ok, dtype=np.int32)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE_PATH.with_name(f"{CACHE_PATH.stem}.tmp{CACHE_PATH.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE_PATH)
    print(f"[write] {CACHE_PATH}", flush=True)
    return payload


def percentile_rank(values: np.ndarray) -> np.ndarray:
    out = np.full(values.size, np.nan, dtype=np.float64)
    ok = np.isfinite(values)
    if np.count_nonzero(ok) < 2:
        return out
    order = np.argsort(values[ok])
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 100.0, order.size, endpoint=True)
    out[ok] = ranks
    return out


def binned_median_by_percentile(rank: np.ndarray, y: np.ndarray, min_count: int = 8) -> tuple[np.ndarray, np.ndarray]:
    centers = 0.5 * (PERCENTILE_EDGES[:-1] + PERCENTILE_EDGES[1:])
    med = np.full(centers.size, np.nan, dtype=np.float64)
    for i, (lo, hi) in enumerate(zip(PERCENTILE_EDGES[:-1], PERCENTILE_EDGES[1:])):
        if hi == 100.0:
            mask = (rank >= lo) & (rank <= hi)
        else:
            mask = (rank >= lo) & (rank < hi)
        mask &= np.isfinite(y)
        if np.count_nonzero(mask) >= min_count:
            med[i] = np.nanmedian(y[mask])
    return centers, med


def plot_lines(stats: dict[str, np.ndarray], x_mode: str) -> Path:
    setup_style()
    metric_rows = (
        ("a50", r"$A_{50}$", (0.36, 0.52)),
        ("gini", "Gini", (0.0, 0.20)),
        ("top10", "Top 10% flux fraction", (0.095, 0.150)),
        ("dipole", r"$D_{\rm esc}$", (0.0, 0.080)),
    )
    model_styles = {
        "dtm": ("-", "DTM"),
        "dustfree": ("--", "Dust-free"),
    }
    cmap, norm = redshift_cmap_norm()
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int)]

    fig, axes = plt.subplots(len(metric_rows), 1, figsize=(3.25, 5.55), sharex=True)
    for ax, (metric, ylabel, ylim) in zip(axes, metric_rows):
        for snap in snaps:
            prefix = f"snap{snap:03d}"
            z = float(stats[f"{prefix}_z"])
            for model, (ls, _label) in model_styles.items():
                x_key = f"{prefix}_{x_mode}_{model}"
                y_key = f"{prefix}_{metric}_{model}"
                if x_key not in stats or y_key not in stats:
                    continue
                rank = percentile_rank(np.log10(np.clip(np.asarray(stats[x_key], dtype=float), 1.0e-99, None)))
                centers, med = binned_median_by_percentile(rank, np.asarray(stats[y_key], dtype=float))
                ok = np.isfinite(med)
                if np.count_nonzero(ok) >= 2:
                    ax.plot(centers[ok], med[ok], color=cmap(norm(z)), ls=ls, lw=1.25, alpha=0.95)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.axvspan(90.0, 100.0, color="0.90", lw=0, zorder=-5)

    axes[-1].set_xlabel(
        r"Within-snapshot percentile of $\dot{N}_{\rm esc}$"
        if x_mode == "nesc"
        else r"Within-snapshot percentile of $f_{\rm esc}$"
    )
    axes[-1].set_xlim(PERCENTILE_EDGES[0], PERCENTILE_EDGES[-1])
    axes[-1].xaxis.set_major_locator(FixedLocator([0, 50, 80, 90, 100]))
    axes[-1].set_xticklabels(["0", "50", "80", "90", "100"])
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    style_handles = [
        Line2D([0], [0], color="0.15", lw=1.35, ls="-", label="DTM"),
        Line2D([0], [0], color="0.15", lw=1.35, ls="--", label="Dust-free"),
    ]
    axes[0].legend(handles=style_handles, loc="upper left", fontsize=6.9, handlelength=1.8)
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.20, 0.935, 0.73, 0.018])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)

    fig.subplots_adjust(left=0.20, right=0.97, bottom=0.105, top=0.900, hspace=0.0)
    stem = f"fig_massive_leaker_morphology_vs_{x_mode}_percentile"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{stem}.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)

    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, TEXT_FIG_DIR / out.name)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    stats = build_cache(force=False)
    plot_lines(stats, "nesc")
    plot_lines(stats, "fesc")


if __name__ == "__main__":
    main()
