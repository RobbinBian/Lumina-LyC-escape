#!/usr/bin/env python3
"""Miralda-Escude-style halo environment dependence for LyC escape.

For each snapshot, all FoF halo mass is deposited on a periodic grid and
smoothed with a spherical top-hat.  The resulting halo overdensity field is
sampled at LyC catalog halo positions, then used to split halos into low,
middle, and high density groups. Legacy tertiles remain the default;
Figure 22 uses the outer quartiles, with the middle half retained separately.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from scipy.fft import irfftn, rfftn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import get_simpath  # noqa: E402


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# Overridable with --catalog-dir. CATALOG_TAG is appended to every cache
# filename whenever a non-default directory is used, so a run against the
# backfilled catalogs_newgc set cannot silently overwrite the production
# caches (the two disagree by ~10M halos at snap 102/106).
CATALOG_TAG = ""
NEWGC_CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")


def resolve_catalog_dir(snap: int, variant: str | None = None) -> tuple[Path, str]:
    """Per-snapshot catalog directory, preferring the newer newgc rebuild.

    2026-08-11: only part of catalogs_newgc has been promoted to production
    (snaps 097-dtm/102/106 are hardlinked into CATALOG_DIR; 024/036/048/057/
    074/080/086/097-dustfree/116 are NOT -- production there still serves
    the pre-newgc file). Callers that want "whatever is most correct right
    now" should route every ion_*.hdf5 lookup through this instead of
    catalog_path(), snapshot by snapshot -- a blanket CATALOG_DIR swap would
    break the four snaps (092/111/121/126) that catalogs_newgc has never
    touched, since the file just isn't there.
    """
    variant = VARIANT if variant is None else variant
    newgc_file = NEWGC_CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    if newgc_file.exists():
        return NEWGC_CATALOG_DIR, "_newgc"
    return CATALOG_DIR, CATALOG_TAG
# Module-level so a variant sweep cannot miss it (the previous migration did,
# because the path used to be buried inside catalog_path()).  The variant is
# part of every cache filename below, so dtm and dust-free caches cannot
# silently overwrite each other.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"

DEFAULT_SNAPS = (36, 57, 74, 80, 97, 121)
# snap 136 (z~4.0) is EXCLUDED: its backfill is still running (ps136 tasks in
# squeue) and the on-disk ion_136_dtm.hdf5 predates the Jul22-24 backfill
# campaign -- swap it in for 121 only after a finished_snap136 merge lands.
F_ESC_CLOUD = 0.18
MASS_EDGES = np.arange(7.0, 13.5 + 0.25, 0.25)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
FESC_EDGES = np.linspace(0.0, F_ESC_CLOUD, 181)
FESC_CENTERS = 0.5 * (FESC_EDGES[:-1] + FESC_EDGES[1:])
ENV_COLORS = ("#2c7fb8", "#636363", "#d95f0e")
ENV_LABELS = (r"low $\Delta_{10}$", r"mid $\Delta_{10}$", r"high $\Delta_{10}$")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.4,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.8,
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


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def fof_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def environment_quantiles(grouping: str) -> np.ndarray:
    if grouping == "tertiles":
        return np.array([1.0 / 3.0, 2.0 / 3.0])
    if grouping == "quartiles":
        return np.array([0.25, 0.75])
    raise ValueError(f"Unknown environment grouping: {grouping}")


def environment_groups(values: np.ndarray, cuts: np.ndarray, grouping: str) -> np.ndarray:
    environment_quantiles(grouping)
    if grouping == "quartiles":
        # Strict outer selections leave ties at either threshold in the middle.
        return np.where(values < cuts[0], 0, np.where(values > cuts[1], 2, 1))
    return np.searchsorted(cuts, values, side="right")


def cache_path(
    snap: int, radius_cmpc: float, grid_size: int, grouping: str = "tertiles"
) -> Path:
    environment_quantiles(grouping)
    radius_tag = f"r{radius_cmpc:g}".replace(".", "p")
    group_tag = "_quartiles" if grouping == "quartiles" else ""
    return CACHE_DIR / (f"miralda_env_density_snap{snap:03d}_{radius_tag}"
                        f"_grid{grid_size}_{VARIANT}{group_tag}{CATALOG_TAG}.npz")


def validate_inputs(snap: int) -> tuple[Path, Path]:
    cat = catalog_path(snap)
    fof = fof_path(snap)
    if not cat.exists():
        raise FileNotFoundError(f"Missing LyC catalog: {cat}")
    if not fof.exists():
        raise FileNotFoundError(f"Missing FoF catalog: {fof}")

    with h5py.File(cat, "r") as handle:
        required = ("gid", "M_200", "Ndot_int", "f_esc")
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"{cat} missing required datasets: {missing}")
        lengths = {key: int(handle[key].shape[0]) for key in required}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{cat} dataset lengths disagree: {lengths}")

    with h5py.File(fof, "r") as handle:
        required = ("Group/GroupPos", "Group/Group_M_Crit200")
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"{fof} missing required datasets: {missing}")
    return cat, fof


def read_sorted_rows_by_runs(ds: h5py.Dataset, indices: np.ndarray, max_gap: int = 4096) -> np.ndarray:
    """Read sorted integer rows using a small number of contiguous slices."""
    if indices.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    out = np.empty((indices.size,) + ds.shape[1:], dtype=ds.dtype)
    breaks = np.flatnonzero(np.diff(indices) > max_gap) + 1
    starts = np.concatenate([[0], breaks])
    stops = np.concatenate([breaks, [indices.size]])
    for a, b in zip(starts, stops):
        lo = int(indices[a])
        hi = int(indices[b - 1])
        block = ds[lo : hi + 1]
        out[a:b] = block[indices[a:b] - lo]
    return out


def read_group_positions(pos_ds: h5py.Dataset, gid: np.ndarray) -> np.ndarray:
    if gid.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    if np.any(gid < 0) or np.any(gid >= pos_ds.shape[0]):
        raise IndexError("Catalog gid is outside GroupPos range.")
    if gid.size == 1 or np.all(gid[1:] >= gid[:-1]):
        return np.asarray(read_sorted_rows_by_runs(pos_ds, gid), dtype=np.float64)
    order = np.argsort(gid)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return np.asarray(read_sorted_rows_by_runs(pos_ds, gid[order])[inv], dtype=np.float64)


def positions_to_cells(pos: np.ndarray, cell_ckpc_h: float, grid_size: int) -> np.ndarray:
    ijk = np.floor(pos / cell_ckpc_h).astype(np.int64)
    ijk = np.clip(ijk, 0, grid_size - 1)
    return ijk[:, 0] + grid_size * ijk[:, 1] + grid_size * grid_size * ijk[:, 2]


def build_mass_grid(
    fof_handle: h5py.File,
    grid_size: int,
    fof_chunk: int,
) -> tuple[np.ndarray, dict[str, float]]:
    group = fof_handle["Group"]
    pos_ds = group["GroupPos"]
    mass_ds = group["Group_M_Crit200"]
    box_ckpc_h = float(fof_handle["Header"].attrs["BoxSize"])
    cell_ckpc_h = box_ckpc_h / grid_size
    n_cell = grid_size**3
    grid = np.zeros(n_cell, dtype=np.float64)
    total_mass = 0.0
    n_total = int(pos_ds.shape[0])

    for start in range(0, n_total, fof_chunk):
        stop = min(start + fof_chunk, n_total)
        if start and start % max(fof_chunk * 10, 1) == 0:
            print(f"  FoF grid: {start:,}/{n_total:,}", flush=True)
        mass = np.asarray(mass_ds[start:stop], dtype=np.float64)
        valid = np.isfinite(mass) & (mass > 0.0)
        if not np.any(valid):
            continue
        pos = np.asarray(pos_ds[start:stop], dtype=np.float64)[valid]
        mass = mass[valid]
        cell = positions_to_cells(pos, cell_ckpc_h, grid_size)
        grid += np.bincount(cell, weights=mass, minlength=n_cell)
        total_mass += float(np.sum(mass, dtype=np.float64))

    deposited_mass = float(np.sum(grid, dtype=np.float64))
    info = {
        "box_ckpc_h": box_ckpc_h,
        "cell_ckpc_h": cell_ckpc_h,
        "fof_mass_total": total_mass,
        "grid_mass_sum": deposited_mass,
        "mass_conservation_frac": abs(deposited_mass - total_mass) / max(total_mass, 1.0),
        "n_fof": float(n_total),
    }
    return grid.reshape((grid_size, grid_size, grid_size)), info


def spherical_tophat_kernel(grid_size: int, cell_ckpc_h: float, radius_ckpc_h: float) -> np.ndarray:
    coord = np.arange(grid_size, dtype=np.float64)
    coord = np.minimum(coord, grid_size - coord) * cell_ckpc_h
    coord2 = coord * coord
    kernel = (
        coord2[:, None, None] + coord2[None, :, None] + coord2[None, None, :]
        <= radius_ckpc_h * radius_ckpc_h
    )
    if not np.any(kernel):
        raise ValueError("Top-hat kernel is empty; increase radius or grid resolution.")
    return kernel.astype(np.float32)


def smooth_periodic_tophat(
    grid: np.ndarray,
    cell_ckpc_h: float,
    radius_ckpc_h: float,
    workers: int,
) -> tuple[np.ndarray, int]:
    kernel = spherical_tophat_kernel(grid.shape[0], cell_ckpc_h, radius_ckpc_h)
    kernel_cells = int(np.sum(kernel))
    print(f"  FFT smooth: kernel cells={kernel_cells:,}", flush=True)
    grid_fft = rfftn(grid.astype(np.float32, copy=False), workers=workers)
    kernel_fft = rfftn(kernel, workers=workers)
    grid_fft *= kernel_fft
    local_mass = irfftn(grid_fft, s=grid.shape, workers=workers).astype(np.float32, copy=False)
    return np.maximum(local_mass, 0.0), kernel_cells


def log_delta_for_chunk(
    cat_handle: h5py.File,
    fof_handle: h5py.File,
    delta_grid_flat: np.ndarray,
    start: int,
    stop: int,
    grid_size: int,
    cell_ckpc_h: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h = float(cat_handle.attrs["HubbleParam"])
    mass_unit = 1.0e10 / h
    gid = np.asarray(cat_handle["gid"][start:stop], dtype=np.int64)
    mhalo = np.asarray(cat_handle["M_200"][start:stop], dtype=np.float64) * mass_unit
    ndot = np.asarray(cat_handle["Ndot_int"][start:stop], dtype=np.float64)
    fesc = F_ESC_CLOUD * np.clip(np.asarray(cat_handle["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)

    base = (
        np.isfinite(mhalo)
        & (mhalo > 0.0)
        & np.isfinite(ndot)
        & (ndot > 0.0)
        & np.isfinite(fesc)
        & (gid >= 0)
        & (gid < fof_handle["Group/GroupPos"].shape[0])
    )
    if not np.any(base):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty

    gid_valid = gid[base]
    pos = read_group_positions(fof_handle["Group/GroupPos"], gid_valid)
    cell = positions_to_cells(pos, cell_ckpc_h, grid_size)
    delta = np.asarray(delta_grid_flat[cell], dtype=np.float64)
    good = np.isfinite(delta) & (delta > 0.0)
    if not np.any(good):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty, empty

    log_delta = np.log10(delta[good])
    log_mhalo = np.log10(mhalo[base][good])
    fesc_eff = fesc[base][good]
    ndot_valid = ndot[base][good]
    ndot_esc = ndot_valid * fesc_eff
    return log_delta, log_mhalo, fesc_eff, ndot_valid, ndot_esc


def hist_quantile_from_edges(edges: np.ndarray, hist: np.ndarray, q: float, min_count: int) -> np.ndarray:
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = np.full(hist.shape[:-1], np.nan, dtype=np.float64)
    for idx in np.ndindex(hist.shape[:-1]):
        weights = np.asarray(hist[idx], dtype=np.float64)
        total = float(np.sum(weights))
        if total < min_count:
            continue
        cdf = np.cumsum(weights)
        out[idx] = float(np.interp(q * total, cdf, centers))
    return out


def bootstrap_ratio_band(
    fesc_hist: np.ndarray,
    fesc_edges: np.ndarray,
    count: np.ndarray,
    min_count: int,
    n_boot: int = 300,
    seed: int = 20260727,
) -> tuple[np.ndarray, np.ndarray]:
    """Poisson-bootstrap 16/84 percentile band for the high/low median-f_esc ratio.

    Perturbs the binned f_esc histogram counts (Poisson draw per bin) rather
    than re-reading per-halo data, so this stays cheap on the already-cached
    fesc_hist and reflects the finite-count uncertainty of the binned median.
    """
    rng = np.random.default_rng(seed)
    pair_hist = fesc_hist[(0, 2), ...]
    n_mass = fesc_hist.shape[1]
    ok = (count[0] >= min_count) & (count[2] >= min_count)
    boot_ratio = np.full((n_boot, n_mass), np.nan, dtype=np.float64)
    for b in range(n_boot):
        resampled = rng.poisson(pair_hist)
        q = hist_quantile_from_edges(fesc_edges, resampled, 0.5, min_count=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(ok & np.isfinite(q[0]) & np.isfinite(q[1]) & (q[0] > 0), q[1] / q[0], np.nan)
        boot_ratio[b] = r
    lo = np.nanpercentile(boot_ratio, 16.0, axis=0)
    hi = np.nanpercentile(boot_ratio, 84.0, axis=0)
    return lo, hi


def compute_snapshot(
    snap: int,
    radius_cmpc: float,
    grid_size: int,
    cat_chunk: int,
    fof_chunk: int,
    min_count: int,
    workers: int,
    force: bool,
    grouping: str = "tertiles",
) -> dict[str, np.ndarray | float | int]:
    quantiles = environment_quantiles(grouping)
    path = cache_path(snap, radius_cmpc, grid_size, grouping=grouping)
    if path.exists() and not force:
        print(f"[cache] snap{snap:03d}: {path}", flush=True)
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    cat, fof = validate_inputs(snap)
    print(f"[compute] snap{snap:03d}", flush=True)
    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        radius_ckpc_h = radius_cmpc * 1000.0 * h

        mass_grid, grid_info = build_mass_grid(ff, grid_size=grid_size, fof_chunk=fof_chunk)
        if grid_info["mass_conservation_frac"] > 5.0e-6:
            raise RuntimeError(f"snap{snap:03d}: mass grid failed conservation check: {grid_info}")

        local_mass, kernel_cells = smooth_periodic_tophat(
            mass_grid,
            cell_ckpc_h=float(grid_info["cell_ckpc_h"]),
            radius_ckpc_h=radius_ckpc_h,
            workers=workers,
        )
        expected_mean = float(grid_info["grid_mass_sum"]) * kernel_cells / grid_size**3
        smooth_mean = float(np.mean(local_mass, dtype=np.float64))
        smooth_mean_frac = abs(smooth_mean - expected_mean) / max(expected_mean, 1.0)
        if smooth_mean_frac > 2.0e-4:
            raise RuntimeError(
                f"snap{snap:03d}: smoothed field mean check failed "
                f"({smooth_mean:.6e} vs {expected_mean:.6e})"
            )
        delta_grid = local_mass / smooth_mean
        delta_flat = delta_grid.reshape(-1)
        del mass_grid, local_mass, delta_grid

        n_total = int(fc["gid"].shape[0])
        log_delta_chunks: list[np.ndarray] = []
        for start in range(0, n_total, cat_chunk):
            stop = min(start + cat_chunk, n_total)
            if start and start % max(cat_chunk * 5, 1) == 0:
                print(f"  env {grouping}: {start:,}/{n_total:,}", flush=True)
            log_delta, _logm, _fesc, _ndot, _nesc = log_delta_for_chunk(
                fc,
                ff,
                delta_flat,
                start,
                stop,
                grid_size=grid_size,
                cell_ckpc_h=float(grid_info["cell_ckpc_h"]),
            )
            if log_delta.size:
                dtype = np.float64 if grouping == "quartiles" else np.float32
                log_delta_chunks.append(log_delta.astype(dtype))
        if not log_delta_chunks:
            raise RuntimeError(f"snap{snap:03d}: no valid halos for environment groups.")
        all_log_delta = np.concatenate(log_delta_chunks)
        delta_cuts = np.nanquantile(all_log_delta, quantiles)
        valid_count = int(all_log_delta.size)
        del all_log_delta, log_delta_chunks

        n_env = 3
        n_mass = MASS_CENTERS.size
        n_fesc = FESC_CENTERS.size
        fesc_hist = np.zeros((n_env, n_mass, n_fesc), dtype=np.float64)
        count = np.zeros((n_env, n_mass), dtype=np.float64)
        ndot_int_sum = np.zeros((n_env, n_mass), dtype=np.float64)
        ndot_esc_sum = np.zeros((n_env, n_mass), dtype=np.float64)

        for start in range(0, n_total, cat_chunk):
            stop = min(start + cat_chunk, n_total)
            if start and start % max(cat_chunk * 5, 1) == 0:
                print(f"  binned stats: {start:,}/{n_total:,}", flush=True)
            log_delta, logm, fesc, ndot, nesc = log_delta_for_chunk(
                fc,
                ff,
                delta_flat,
                start,
                stop,
                grid_size=grid_size,
                cell_ckpc_h=float(grid_info["cell_ckpc_h"]),
            )
            if log_delta.size == 0:
                continue
            env_bin = environment_groups(log_delta, delta_cuts, grouping)
            mass_bin = np.searchsorted(MASS_EDGES, logm, side="right") - 1
            fesc_bin = np.searchsorted(FESC_EDGES, np.clip(fesc, FESC_EDGES[0], FESC_EDGES[-1]), side="right") - 1
            fesc_bin = np.clip(fesc_bin, 0, n_fesc - 1)
            valid = (
                (env_bin >= 0)
                & (env_bin < n_env)
                & (mass_bin >= 0)
                & (mass_bin < n_mass)
                & np.isfinite(nesc)
                & (nesc >= 0.0)
            )
            if not np.any(valid):
                continue
            flat2 = env_bin[valid] * n_mass + mass_bin[valid]
            count += np.bincount(flat2, minlength=n_env * n_mass).reshape(n_env, n_mass)
            ndot_int_sum += np.bincount(flat2, weights=ndot[valid], minlength=n_env * n_mass).reshape(n_env, n_mass)
            ndot_esc_sum += np.bincount(flat2, weights=nesc[valid], minlength=n_env * n_mass).reshape(n_env, n_mass)
            flat3 = flat2 * n_fesc + fesc_bin[valid]
            fesc_hist += np.bincount(flat3, minlength=n_env * n_mass * n_fesc).reshape(n_env, n_mass, n_fesc)

    median_fesc = hist_quantile_from_edges(FESC_EDGES, fesc_hist, 0.5, min_count=min_count)
    total_ndot_esc = float(np.sum(ndot_esc_sum, dtype=np.float64))
    payload: dict[str, np.ndarray | float | int] = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "h": np.asarray(h, dtype=np.float64),
        "radius_cmpc": np.asarray(radius_cmpc, dtype=np.float64),
        "radius_ckpc_h": np.asarray(radius_ckpc_h, dtype=np.float64),
        "grid_size": np.asarray(grid_size, dtype=np.int32),
        "kernel_cells": np.asarray(kernel_cells, dtype=np.int64),
        "mass_edges": MASS_EDGES,
        "mass_centers": MASS_CENTERS,
        "fesc_edges": FESC_EDGES,
        "fesc_centers": FESC_CENTERS,
        ("delta_quartiles" if grouping == "quartiles" else "delta_tertiles"):
            np.asarray(delta_cuts, dtype=np.float64),
        "group_quantiles": quantiles,
        "catalog_path": np.asarray(str(cat.resolve())),
        "fof_path": np.asarray(str(fof.resolve())),
        "valid_count": np.asarray(valid_count, dtype=np.int64),
        "fesc_hist": fesc_hist,
        "median_fesc": median_fesc,
        "count": count,
        "ndot_int_sum": ndot_int_sum,
        "ndot_esc_sum": ndot_esc_sum,
        "total_ndot_esc": np.asarray(total_ndot_esc, dtype=np.float64),
        "smooth_mean": np.asarray(smooth_mean, dtype=np.float64),
        "smooth_expected_mean": np.asarray(expected_mean, dtype=np.float64),
        "smooth_mean_frac": np.asarray(smooth_mean_frac, dtype=np.float64),
        **{key: np.asarray(value) for key, value in grid_info.items()},
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(path)
    print(f"[write] {path}", flush=True)
    return payload


def load_or_compute_all(args: argparse.Namespace) -> list[dict[str, np.ndarray | float | int]]:
    rows = [
        compute_snapshot(
            snap=snap,
            radius_cmpc=args.radius_cmpc,
            grid_size=args.grid,
            cat_chunk=args.cat_chunk,
            fof_chunk=args.fof_chunk,
            min_count=args.min_count,
            workers=args.workers,
            force=args.force,
        )
        for snap in args.snaps
    ]
    return sorted(rows, key=lambda row: float(np.asarray(row["z"])), reverse=True)


def plot(rows: list[dict[str, np.ndarray | float | int]], min_count: int) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_col = len(rows)
    fig, axes = plt.subplots(3, n_col, figsize=(2.65 * n_col, 6.9), sharex=True, constrained_layout=True)
    if n_col == 1:
        axes = np.asarray(axes).reshape(3, 1)

    for col, row in enumerate(rows):
        z = float(np.asarray(row["z"]))
        radius_cmpc = float(np.asarray(row["radius_cmpc"]))
        mass_centers = np.asarray(row["mass_centers"], dtype=np.float64)
        median_fesc = np.asarray(row["median_fesc"], dtype=np.float64)
        count = np.asarray(row["count"], dtype=np.float64)
        ndot_esc_sum = np.asarray(row["ndot_esc_sum"], dtype=np.float64)
        total_ndot_esc = float(np.asarray(row["total_ndot_esc"]))
        share = np.divide(ndot_esc_sum, total_ndot_esc, out=np.full_like(ndot_esc_sum, np.nan), where=total_ndot_esc > 0)

        ax_top = axes[0, col]
        ax_mid = axes[1, col]
        ax_bottom = axes[2, col]
        for env_idx, (color, label) in enumerate(zip(ENV_COLORS, ENV_LABELS)):
            ok = np.isfinite(median_fesc[env_idx]) & (count[env_idx] >= min_count)
            if np.any(ok):
                ax_top.plot(mass_centers[ok], median_fesc[env_idx, ok], color=color, lw=1.65, label=label)
            ok_share = np.isfinite(share[env_idx]) & (share[env_idx] > 0.0) & (count[env_idx] >= min_count)
            if np.any(ok_share):
                ax_bottom.plot(mass_centers[ok_share], share[env_idx, ok_share], color=color, lw=1.65)

        # High/low ratio, made explicit rather than left for the reader to
        # eyeball off the top row: this is the panel that actually shows the
        # z ~ 7 environmental effect (up to 1.26, single digits % everywhere
        # else) instead of requiring a by-eye comparison of near-overlapping
        # curves.
        ok_ratio = (
            np.isfinite(median_fesc[0]) & np.isfinite(median_fesc[2])
            & (count[0] >= min_count) & (count[2] >= min_count) & (median_fesc[0] > 0)
        )
        if np.any(ok_ratio):
            ratio = median_fesc[2, ok_ratio] / median_fesc[0, ok_ratio]
            boot_lo, boot_hi = bootstrap_ratio_band(
                np.asarray(row["fesc_hist"], dtype=np.float64),
                np.asarray(row["fesc_edges"], dtype=np.float64),
                count,
                min_count=min_count,
            )
            ax_mid.fill_between(
                mass_centers[ok_ratio], boot_lo[ok_ratio], boot_hi[ok_ratio],
                color="0.15", alpha=0.18, lw=0.0,
            )
            ax_mid.plot(mass_centers[ok_ratio], ratio, color="0.15", lw=1.65)
        ax_mid.axhline(1.0, color="0.6", lw=0.8, ls="--")

        ax_top.set_title(rf"$z={z:.2f}$")
        # Linear, zoomed to where the data actually lives. On the previous
        # 5-decade log axis (1e-5 to 0.22) every curve sat in the top decade
        # and the three tertiles looked identical -- which is how a real 26%
        # environmental enhancement at z ~ 7 went unnoticed and got written up
        # as a null result.
        ax_top.set_ylim(0.05, F_ESC_CLOUD * 1.12)
        ax_top.axhline(F_ESC_CLOUD, color="0.75", lw=0.7, ls=":")
        ax_top.text(
            0.03,
            0.05,
            rf"$R={radius_cmpc:g}\,$cMpc",
            transform=ax_top.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.2,
            color="0.35",
        )
        ax_mid.set_ylim(0.92, 1.47)
        ax_bottom.set_yscale("log")
        ax_bottom.set_ylim(1.0e-5, 0.8)
        ax_bottom.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")

    axes[0, 0].set_ylabel(r"median $f_{\rm esc}$")
    axes[1, 0].set_ylabel(r"high/low $\Delta_{10}$ ratio")
    axes[2, 0].set_ylabel(r"escaped photon share per 0.25 dex")
    axes[0, 0].legend(loc="upper right")
    for ax in axes.ravel():
        ax.set_xlim(MASS_EDGES[0], MASS_EDGES[-1])
        ax.grid(color="0.9", lw=0.45, alpha=0.65)

    out = OUT_DIR / "fig_miralda_environment_fesc_mass.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    return out


def print_summary(rows: list[dict[str, np.ndarray | float | int]], min_count: int) -> None:
    print("\nMiralda environment summary:", flush=True)
    for row in rows:
        snap = int(np.asarray(row["snap"]))
        z = float(np.asarray(row["z"]))
        delta_tertiles = np.asarray(row["delta_tertiles"], dtype=np.float64)
        count = np.asarray(row["count"], dtype=np.float64)
        nonempty = int(np.count_nonzero(count >= min_count))
        print(
            f"  snap{snap:03d} z={z:.3f}: "
            f"logDelta tertiles=({delta_tertiles[0]:.3f}, {delta_tertiles[1]:.3f}), "
            f"valid={int(np.asarray(row['valid_count'])):,}, "
            f"plotted bins={nonempty}",
            flush=True,
        )
        print(
            f"    mass conservation={float(np.asarray(row['mass_conservation_frac'])):.3e}, "
            f"smooth mean error={float(np.asarray(row['smooth_mean_frac'])):.3e}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS), help="snapshots to process")
    parser.add_argument("--radius-cmpc", type=float, default=10.0, help="top-hat radius in comoving Mpc")
    parser.add_argument("--grid", type=int, default=256, help="periodic grid size along one dimension")
    parser.add_argument("--cat-chunk", type=int, default=1_000_000, help="LyC catalog chunk size")
    parser.add_argument("--fof-chunk", type=int, default=2_000_000, help="FoF catalog chunk size")
    parser.add_argument("--min-count", type=int, default=50, help="minimum halos for plotted median fesc bin")
    parser.add_argument("--workers", type=int, default=1, help="FFT worker count")
    parser.add_argument("--force", action="store_true", help="recompute existing caches")
    parser.add_argument("--catalog-dir", type=Path, default=None,
                        help="override the ion_*.hdf5 directory (e.g. catalogs_newgc). "
                             "Caches get a suffix derived from the directory name.")
    return parser.parse_args()


def main() -> None:
    global CATALOG_DIR, CATALOG_TAG
    args = parse_args()
    if args.catalog_dir is not None:
        CATALOG_DIR = args.catalog_dir
        CATALOG_TAG = "_" + args.catalog_dir.name.replace("catalogs_", "")
        print(f"[catalog] {CATALOG_DIR}  (cache suffix '{CATALOG_TAG}')", flush=True)
    rows = load_or_compute_all(args)
    print_summary(rows, min_count=args.min_count)
    plot(rows, min_count=args.min_count)


if __name__ == "__main__":
    main()
