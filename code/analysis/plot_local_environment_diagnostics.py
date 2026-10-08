#!/usr/bin/env python3
"""Local/group environment diagnostics for corrected LyC source catalogs.

This script moves beyond large-scale top-hat overdensity and measures a few
more local environment proxies: nearest massive FoF neighbour, FoF group
richness, distance to a smoothed halo-density peak, and an optional T-web
classification.  The source definition follows the corrected-all convention:
top-level LyC rows plus ``outside_only`` rows where available.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from matplotlib import cm
from matplotlib.lines import Line2D
from scipy.fft import irfftn, rfftn
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
ANALYSIS_DIR = ROOT / "code" / "analysis"
for path in (PIPELINE_DIR, ANALYSIS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import get_simpath  # noqa: E402
from lyc_plot_style import (  # noqa: E402
    REDSHIFT_TICK_LABELS,
    REDSHIFT_TICKS,
    redshift_cmap_norm,
)


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"

DEFAULT_SNAPS = (36, 57, 80, 121)
F_ESC_CLOUD = 0.18
DEFAULT_H = 0.6766

MASS_EDGES = np.arange(7.0, 13.5 + 0.25, 0.25)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
ENV_Q_EDGES = np.linspace(0.0, 1.0, 6)
ENV_Q_CENTERS = 0.5 * (ENV_Q_EDGES[:-1] + ENV_Q_EDGES[1:])
RESID_EDGES = np.arange(-3.0, 3.0 + 0.05, 0.05)
RESID_CENTERS = 0.5 * (RESID_EDGES[:-1] + RESID_EDGES[1:])
LOCAL_ENV_KEYS = ("near10", "richness", "peak")
LOCAL_ENV_LABELS = {
    "near10": r"neighbor proximity",
    "richness": r"group richness",
    "peak": r"density-peak proximity",
}
TERTILE_COLORS = ("#2c7fb8", "#737373", "#d95f0e")
TERTILE_LABELS = ("low", "mid", "high")
WEB_CLASS_LABELS = ("void", "sheet", "filament", "knot")
WEB_CLASS_COLORS = ("#7b8fa1", "#4daf4a", "#377eb8", "#e41a1c")


@dataclass
class SourceData:
    gid: np.ndarray
    logm: np.ndarray
    fesc: np.ndarray
    ndot_esc: np.ndarray
    ndot_int: np.ndarray
    top_count: int
    outside_count: int
    total_ndot_esc: float
    total_ndot_int: float


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.82,
            "lines.linewidth": 1.35,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 340,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def fof_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def cache_path(snap: int, grid: int) -> Path:
    return CACHE_DIR / f"local_env_snap{snap:03d}_grid{grid}.npz"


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
        if "outside_only" in handle:
            outside_required = ("gid", "M_200", "Ndot_int_corr", "Ndot_esc_corr")
            missing = [key for key in outside_required if key not in handle["outside_only"]]
            if missing:
                raise KeyError(f"{cat}/outside_only missing required datasets: {missing}")
    with h5py.File(fof, "r") as handle:
        required = (
            "Group/GroupPos",
            "Group/Group_M_Crit200",
            "Group/Group_R_Crit200",
            "Group/GroupNsubs",
            "Group/GroupFirstSub",
        )
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"{fof} missing required datasets: {missing}")
    return cat, fof


def read_sorted_rows_by_runs(ds: h5py.Dataset, indices: np.ndarray, max_gap: int = 4096) -> np.ndarray:
    """Read sorted integer rows with contiguous slices where possible."""
    if indices.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    out = np.empty((indices.size,) + ds.shape[1:], dtype=ds.dtype)
    breaks = np.flatnonzero(np.diff(indices) > max_gap) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [indices.size]))
    for start, stop in zip(starts, stops):
        lo = int(indices[start])
        hi = int(indices[stop - 1])
        block = ds[lo : hi + 1]
        out[start:stop] = block[indices[start:stop] - lo]
    return out


def read_rows_by_index(ds: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
    if indices.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    order = np.argsort(indices)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return read_sorted_rows_by_runs(ds, indices[order])[inv]


def read_group_field_for_gid(group: h5py.Group, field: str, gid: np.ndarray) -> np.ndarray:
    ds = group[field]
    if np.any(gid < 0) or np.any(gid >= ds.shape[0]):
        raise IndexError(f"gid outside FoF {field} range.")
    return read_rows_by_index(ds, gid)


def positions_to_cells(pos: np.ndarray, cell_ckpc_h: float, grid_size: int) -> np.ndarray:
    ijk = np.floor(pos / cell_ckpc_h).astype(np.int64)
    ijk %= grid_size
    return ijk[:, 0] + grid_size * ijk[:, 1] + grid_size * grid_size * ijk[:, 2]


def cell_indices_to_positions(cell: np.ndarray, grid_size: int, cell_ckpc_h: float) -> np.ndarray:
    cell = np.asarray(cell, dtype=np.int64)
    iz = cell // (grid_size * grid_size)
    rem = cell - iz * grid_size * grid_size
    iy = rem // grid_size
    ix = rem - iy * grid_size
    return (np.column_stack((ix, iy, iz)).astype(np.float64) + 0.5) * cell_ckpc_h


def weighted_percentile_from_hist(hist: np.ndarray, centers: np.ndarray, q: float) -> np.ndarray:
    out = np.full(hist.shape[0], np.nan, dtype=np.float64)
    totals = hist.sum(axis=1)
    valid = totals > 0
    if not np.any(valid):
        return out
    cdf = np.cumsum(hist[valid], axis=1)
    target = q * totals[valid, None]
    idx = np.argmax(cdf >= target, axis=1)
    out[np.flatnonzero(valid)] = centers[idx]
    return out


def binned_weighted_median(x: np.ndarray, y: np.ndarray, bins: np.ndarray, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.full(len(bins) - 1, np.nan, dtype=np.float64)
    counts = np.zeros(len(bins) - 1, dtype=np.int64)
    digit = np.searchsorted(bins, x, side="right") - 1
    for i in range(len(bins) - 1):
        mask = (digit == i) & np.isfinite(y)
        counts[i] = int(np.count_nonzero(mask))
        if counts[i] >= min_count:
            values[i] = float(np.median(y[mask]))
    return values, counts


def load_corrected_sources(cat: h5py.File, h: float, n_fof: int) -> SourceData:
    print("  reading corrected source rows", flush=True)
    gid_top = np.asarray(cat["gid"][:], dtype=np.int64)
    m200_top = np.asarray(cat["M_200"][:], dtype=np.float64) * 1.0e10 / h
    ndot_int_raw = np.asarray(cat["Ndot_int"][:], dtype=np.float64)
    fesc_raw = np.asarray(cat["f_esc"][:], dtype=np.float64)
    ndot_outside = np.asarray(cat["Ndot_outside"][:], dtype=np.float64) if "Ndot_outside" in cat else 0.0
    ndot_int_top = ndot_int_raw + ndot_outside
    ndot_esc_top = F_ESC_CLOUD * (ndot_int_raw * np.clip(fesc_raw, 0.0, 1.0) + ndot_outside)
    valid_top = (
        np.isfinite(gid_top)
        & (gid_top >= 0)
        & (gid_top < n_fof)
        & np.isfinite(m200_top)
        & (m200_top > 0.0)
        & np.isfinite(ndot_int_top)
        & (ndot_int_top > 0.0)
        & np.isfinite(ndot_esc_top)
        & (ndot_esc_top >= 0.0)
    )
    gid_parts = [gid_top[valid_top]]
    m_parts = [m200_top[valid_top]]
    int_parts = [ndot_int_top[valid_top]]
    esc_parts = [ndot_esc_top[valid_top]]
    top_count = int(np.count_nonzero(valid_top))
    outside_count = 0

    if "outside_only" in cat:
        print("  reading outside_only corrected rows", flush=True)
        outside = cat["outside_only"]
        gid_out = np.asarray(outside["gid"][:], dtype=np.int64)
        m_out = np.asarray(outside["M_200"][:], dtype=np.float64) * 1.0e10 / h
        int_out = np.asarray(outside["Ndot_int_corr"][:], dtype=np.float64)
        esc_out = np.asarray(outside["Ndot_esc_corr"][:], dtype=np.float64)
        valid_out = (
            np.isfinite(gid_out)
            & (gid_out >= 0)
            & (gid_out < n_fof)
            & np.isfinite(m_out)
            & (m_out > 0.0)
            & np.isfinite(int_out)
            & (int_out > 0.0)
            & np.isfinite(esc_out)
            & (esc_out >= 0.0)
        )
        if np.any(valid_out):
            gid_parts.append(gid_out[valid_out])
            m_parts.append(m_out[valid_out])
            int_parts.append(int_out[valid_out])
            esc_parts.append(esc_out[valid_out])
        outside_count = int(np.count_nonzero(valid_out))

    gid = np.concatenate(gid_parts).astype(np.int64, copy=False)
    mass = np.concatenate(m_parts).astype(np.float64, copy=False)
    ndot_int = np.concatenate(int_parts).astype(np.float64, copy=False)
    ndot_esc = np.concatenate(esc_parts).astype(np.float64, copy=False)
    fesc = np.divide(ndot_esc, ndot_int, out=np.zeros_like(ndot_esc), where=ndot_int > 0.0)
    print(f"  corrected source rows loaded: {gid.size:,}", flush=True)
    return SourceData(
        gid=gid,
        logm=np.log10(mass).astype(np.float32),
        fesc=fesc.astype(np.float32),
        ndot_esc=ndot_esc,
        ndot_int=ndot_int,
        top_count=top_count,
        outside_count=outside_count,
        total_ndot_esc=float(np.sum(ndot_esc, dtype=np.float64)),
        total_ndot_int=float(np.sum(ndot_int, dtype=np.float64)),
    )


def build_mass_grid(fof: h5py.File, grid_size: int, chunk: int) -> tuple[np.ndarray, float, float, float]:
    group = fof["Group"]
    pos_ds = group["GroupPos"]
    mass_ds = group["Group_M_Crit200"]
    box_ckpc_h = float(fof["Header"].attrs["BoxSize"])
    cell_ckpc_h = box_ckpc_h / grid_size
    grid = np.zeros(grid_size**3, dtype=np.float64)
    total = 0.0
    n_fof = int(pos_ds.shape[0])
    for start in range(0, n_fof, chunk):
        stop = min(start + chunk, n_fof)
        pos = np.asarray(pos_ds[start:stop], dtype=np.float64)
        mass = np.asarray(mass_ds[start:stop], dtype=np.float64)
        valid = np.isfinite(mass) & (mass > 0.0)
        if not np.any(valid):
            continue
        cells = positions_to_cells(pos[valid], cell_ckpc_h, grid_size)
        grid += np.bincount(cells, weights=mass[valid], minlength=grid.size)
        total += float(np.sum(mass[valid], dtype=np.float64))
    deposited = float(np.sum(grid, dtype=np.float64))
    err = abs(deposited - total) / max(total, 1.0)
    return grid.reshape((grid_size, grid_size, grid_size)), box_ckpc_h, cell_ckpc_h, err


def spherical_tophat_kernel(grid_size: int, radius_cells: float) -> np.ndarray:
    coords = np.fft.fftfreq(grid_size) * grid_size
    dx, dy, dz = np.meshgrid(coords, coords, coords, indexing="ij")
    rr = np.sqrt(dx * dx + dy * dy + dz * dz)
    kernel = (rr <= radius_cells).astype(np.float64)
    total = float(kernel.sum())
    if total <= 0.0:
        raise ValueError("Top-hat kernel has no cells. Increase radius or grid resolution.")
    return kernel / total


def smooth_periodic_tophat(grid: np.ndarray, radius_ckpc_h: float, cell_ckpc_h: float) -> tuple[np.ndarray, float]:
    kernel = spherical_tophat_kernel(grid.shape[0], radius_ckpc_h / cell_ckpc_h)
    smoothed = irfftn(rfftn(grid) * rfftn(kernel), s=grid.shape).real
    mean_err = abs(float(smoothed.mean()) - float(grid.mean())) / max(abs(float(grid.mean())), 1.0)
    return smoothed, mean_err


def build_massive_neighbor_catalog(
    fof: h5py.File,
    h: float,
    threshold_msun: float,
    chunk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group = fof["Group"]
    pos_ds = group["GroupPos"]
    mass_ds = group["Group_M_Crit200"]
    raw_threshold = threshold_msun * h / 1.0e10
    pos_parts: list[np.ndarray] = []
    mass_parts: list[np.ndarray] = []
    gid_parts: list[np.ndarray] = []
    n_fof = int(pos_ds.shape[0])
    for start in range(0, n_fof, chunk):
        stop = min(start + chunk, n_fof)
        mass_raw = np.asarray(mass_ds[start:stop], dtype=np.float64)
        valid = np.isfinite(mass_raw) & (mass_raw > raw_threshold)
        if not np.any(valid):
            continue
        pos_parts.append(np.asarray(pos_ds[start:stop][valid], dtype=np.float64))
        mass_parts.append((mass_raw[valid] * 1.0e10 / h).astype(np.float64))
        gid_parts.append(np.arange(start, stop, dtype=np.int64)[valid])
    if not pos_parts:
        return np.empty((0, 3)), np.empty(0), np.empty(0, dtype=np.int64)
    return np.vstack(pos_parts), np.concatenate(mass_parts), np.concatenate(gid_parts)


def query_nearest_neighbors(
    fof: h5py.File,
    source_gid: np.ndarray,
    source_mass: np.ndarray,
    source_r200: np.ndarray,
    threshold_msun: float,
    box_ckpc_h: float,
    h: float,
    chunk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = source_gid.size
    d_cmpc = np.full(n, np.nan, dtype=np.float32)
    d_r200 = np.full(n, np.nan, dtype=np.float32)
    ratio = np.full(n, np.nan, dtype=np.float32)
    pos, mass, gid = build_massive_neighbor_catalog(fof, h, threshold_msun, chunk)
    if pos.size == 0:
        return d_cmpc, d_r200, ratio, 0
    tree = cKDTree(pos, boxsize=box_ckpc_h)
    pos_ds = fof["Group"]["GroupPos"]
    self_excluded = 0
    k_query = 2 if pos.shape[0] > 1 else 1
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        src_pos = np.asarray(read_rows_by_index(pos_ds, source_gid[start:stop]), dtype=np.float64)
        dist, ind = tree.query(src_pos, k=k_query)
        if k_query == 1:
            dist = dist[:, None]
            ind = ind[:, None]
        use = np.zeros(stop - start, dtype=np.int64)
        is_self = gid[ind[:, 0]] == source_gid[start:stop]
        self_excluded += int(np.count_nonzero(is_self))
        use[is_self] = 1
        good = np.isfinite(dist[np.arange(stop - start), use])
        idx = np.arange(stop - start)[good]
        chosen_dist = dist[idx, use[idx]]
        chosen_ind = ind[idx, use[idx]]
        out = slice(start, stop)
        local_d_cmpc = np.full(stop - start, np.nan, dtype=np.float32)
        local_d_r200 = np.full(stop - start, np.nan, dtype=np.float32)
        local_ratio = np.full(stop - start, np.nan, dtype=np.float32)
        local_d_cmpc[idx] = (chosen_dist / (1000.0 * h)).astype(np.float32)
        local_d_r200[idx] = np.divide(
            chosen_dist,
            source_r200[out][idx],
            out=np.full(idx.size, np.nan, dtype=np.float64),
            where=source_r200[out][idx] > 0.0,
        ).astype(np.float32)
        local_ratio[idx] = np.divide(
            mass[chosen_ind],
            source_mass[out][idx],
            out=np.full(idx.size, np.nan, dtype=np.float64),
            where=source_mass[out][idx] > 0.0,
        ).astype(np.float32)
        d_cmpc[out] = local_d_cmpc
        d_r200[out] = local_d_r200
        ratio[out] = local_ratio
    return d_cmpc, d_r200, ratio, self_excluded


def find_density_peaks(smoothed: np.ndarray, cell_ckpc_h: float, box_ckpc_h: float) -> tuple[np.ndarray, np.ndarray, float]:
    local_max = smoothed >= maximum_filter(smoothed, size=3, mode="wrap")
    threshold = float(np.nanpercentile(smoothed, 95.0))
    mask = local_max & (smoothed >= threshold) & np.isfinite(smoothed)
    if np.count_nonzero(mask) < 16:
        threshold = float(np.nanpercentile(smoothed, 90.0))
        mask = local_max & (smoothed >= threshold) & np.isfinite(smoothed)
    cells = np.flatnonzero(mask.ravel())
    if cells.size == 0:
        argmax = int(np.nanargmax(smoothed))
        cells = np.asarray([argmax], dtype=np.int64)
    pos = cell_indices_to_positions(cells, smoothed.shape[0], cell_ckpc_h)
    values = smoothed.ravel()[cells]
    pos %= box_ckpc_h
    return pos, values.astype(np.float64), threshold


def query_peak_distance(
    fof: h5py.File,
    source_gid: np.ndarray,
    peak_pos: np.ndarray,
    peak_values: np.ndarray,
    box_ckpc_h: float,
    h: float,
    chunk: int,
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(peak_pos, boxsize=box_ckpc_h)
    pos_ds = fof["Group"]["GroupPos"]
    n = source_gid.size
    dist_cmpc = np.full(n, np.nan, dtype=np.float32)
    strength = np.full(n, np.nan, dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        src_pos = np.asarray(read_rows_by_index(pos_ds, source_gid[start:stop]), dtype=np.float64)
        dist, ind = tree.query(src_pos, k=1)
        dist_cmpc[start:stop] = (dist / (1000.0 * h)).astype(np.float32)
        denom = np.maximum(dist / (1000.0 * h), 0.05)
        strength[start:stop] = (peak_values[ind] / denom).astype(np.float32)
    return dist_cmpc, strength


def sample_source_cells(
    fof: h5py.File,
    source_gid: np.ndarray,
    grid_size: int,
    cell_ckpc_h: float,
    chunk: int,
) -> np.ndarray:
    pos_ds = fof["Group"]["GroupPos"]
    out = np.empty(source_gid.size, dtype=np.uint32)
    for start in range(0, source_gid.size, chunk):
        stop = min(start + chunk, source_gid.size)
        pos = np.asarray(read_rows_by_index(pos_ds, source_gid[start:stop]), dtype=np.float64)
        out[start:stop] = positions_to_cells(pos, cell_ckpc_h, grid_size).astype(np.uint32)
    return out


def compute_tweb_classes(
    smoothed: np.ndarray,
    source_cells: np.ndarray,
    box_ckpc_h: float,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    grid_size = smoothed.shape[0]
    delta = smoothed / max(float(smoothed.mean()), 1.0e-300) - 1.0
    delta_k = rfftn(delta)
    cell_ckpc_h = box_ckpc_h / grid_size
    kx = 2.0 * np.pi * np.fft.fftfreq(grid_size, d=cell_ckpc_h)
    ky = kx.copy()
    kz = 2.0 * np.pi * np.fft.rfftfreq(grid_size, d=cell_ckpc_h)
    kx3, ky3, kz3 = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = kx3 * kx3 + ky3 * ky3 + kz3 * kz3
    k2[0, 0, 0] = np.inf
    components = []
    for a, b in ((kx3, kx3), (ky3, ky3), (kz3, kz3), (kx3, ky3), (kx3, kz3), (ky3, kz3)):
        field = irfftn(delta_k * (a * b / k2), s=smoothed.shape).real.astype(np.float32, copy=False)
        components.append(field.ravel()[source_cells])
    comp = np.vstack(components)
    classes = np.empty(source_cells.size, dtype=np.int8)
    chunk = 1_000_000
    for start in range(0, source_cells.size, chunk):
        stop = min(start + chunk, source_cells.size)
        mats = np.empty((stop - start, 3, 3), dtype=np.float32)
        mats[:, 0, 0] = comp[0, start:stop]
        mats[:, 1, 1] = comp[1, start:stop]
        mats[:, 2, 2] = comp[2, start:stop]
        mats[:, 0, 1] = mats[:, 1, 0] = comp[3, start:stop]
        mats[:, 0, 2] = mats[:, 2, 0] = comp[4, start:stop]
        mats[:, 1, 2] = mats[:, 2, 1] = comp[5, start:stop]
        eig = np.linalg.eigvalsh(mats)
        classes[start:stop] = np.sum(eig > threshold, axis=1).astype(np.int8)
    fractions = np.bincount(classes, minlength=4).astype(np.float64) / max(classes.size, 1)
    return classes, fractions


def mass_controlled_residual(values: np.ndarray, logm: np.ndarray, min_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    resid = np.full(values.size, np.nan, dtype=np.float32)
    centers = np.full(len(MASS_CENTERS), np.nan, dtype=np.float64)
    counts = np.zeros(len(MASS_CENTERS), dtype=np.int64)
    digit = np.searchsorted(MASS_EDGES, logm, side="right") - 1
    for i in range(len(MASS_CENTERS)):
        mask = (digit == i) & np.isfinite(values)
        counts[i] = int(np.count_nonzero(mask))
        if counts[i] < min_count:
            continue
        med = float(np.median(values[mask]))
        centers[i] = med
        resid[mask] = (values[mask] - med).astype(np.float32)
    return resid, centers, counts


def quantile_bins(values: np.ndarray, nbin: int = 5) -> np.ndarray:
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.full(nbin + 1, np.nan)
    edges = np.nanquantile(valid, np.linspace(0.0, 1.0, nbin + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = np.nextafter(edges[i - 1], np.inf)
    return edges


def tertile_edges(values: np.ndarray) -> np.ndarray:
    valid = values[np.isfinite(values)]
    if valid.size == 0:
        return np.asarray([-np.inf, np.inf, np.inf, np.inf])
    edges = np.nanquantile(valid, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    edges[0] = -np.inf
    edges[-1] = np.inf
    for i in range(1, len(edges)):
        if edges[i] <= edges[i - 1]:
            edges[i] = np.nextafter(edges[i - 1], np.inf)
    return edges


def make_env_axis_values(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "near10": -np.log10(np.clip(raw["d_near_1e10_cmpc"], 1.0e-4, None)),
        "richness": np.log10(1.0 + np.clip(raw["group_nsubs"].astype(np.float64), 0.0, None)),
        "peak": -np.log10(np.clip(raw["d_peak_cmpc"], 1.0e-4, None)),
    }


def summarize_env_residuals(
    env_values: dict[str, np.ndarray],
    resid_fesc: np.ndarray,
    resid_ndot: np.ndarray,
    min_count: int,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key, x in env_values.items():
        edges = quantile_bins(x, 5)
        out[f"{key}_q_edges"] = edges
        digit = np.searchsorted(edges, x, side="right") - 1
        for label, resid in (("fesc", resid_fesc), ("ndot", resid_ndot)):
            med = np.full(5, np.nan, dtype=np.float64)
            p16 = np.full(5, np.nan, dtype=np.float64)
            p84 = np.full(5, np.nan, dtype=np.float64)
            counts = np.zeros(5, dtype=np.int64)
            for i in range(5):
                mask = (digit == i) & np.isfinite(resid)
                counts[i] = int(np.count_nonzero(mask))
                if counts[i] >= min_count:
                    vals = resid[mask]
                    med[i] = float(np.median(vals))
                    p16[i], p84[i] = np.percentile(vals, [16.0, 84.0])
            out[f"{key}_{label}_med"] = med
            out[f"{key}_{label}_p16"] = p16
            out[f"{key}_{label}_p84"] = p84
            out[f"{key}_{label}_count"] = counts
    return out


def summarize_photon_share(env_values: dict[str, np.ndarray], logm: np.ndarray, ndot_esc: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    total = float(np.sum(ndot_esc[np.isfinite(ndot_esc) & (ndot_esc >= 0.0)], dtype=np.float64))
    for key, x in env_values.items():
        edges = tertile_edges(x)
        out[f"{key}_tertile_edges"] = edges
        share = np.full((3, len(MASS_CENTERS)), np.nan, dtype=np.float64)
        count = np.zeros((3, len(MASS_CENTERS)), dtype=np.int64)
        edigit = np.searchsorted(edges, x, side="right") - 1
        mdigit = np.searchsorted(MASS_EDGES, logm, side="right") - 1
        for ebin in range(3):
            for mbin in range(len(MASS_CENTERS)):
                mask = (edigit == ebin) & (mdigit == mbin) & np.isfinite(ndot_esc) & (ndot_esc > 0.0)
                count[ebin, mbin] = int(np.count_nonzero(mask))
                val = float(np.sum(ndot_esc[mask], dtype=np.float64))
                share[ebin, mbin] = val / total if total > 0.0 else np.nan
        out[f"{key}_photon_share"] = share
        out[f"{key}_photon_count"] = count
    return out


def summarize_web(
    web_class: np.ndarray,
    logm: np.ndarray,
    ndot_esc: np.ndarray,
    resid_fesc: np.ndarray,
    resid_ndot: np.ndarray,
    min_count: int,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    total = float(np.sum(ndot_esc[np.isfinite(ndot_esc) & (ndot_esc >= 0.0)], dtype=np.float64))
    for label, resid in (("fesc", resid_fesc), ("ndot", resid_ndot)):
        med = np.full(4, np.nan)
        counts = np.zeros(4, dtype=np.int64)
        for klass in range(4):
            mask = (web_class == klass) & np.isfinite(resid)
            counts[klass] = int(np.count_nonzero(mask))
            if counts[klass] >= min_count:
                med[klass] = float(np.median(resid[mask]))
        out[f"web_{label}_med"] = med
        out[f"web_{label}_count"] = counts
    share = np.zeros((4, len(MASS_CENTERS)), dtype=np.float64)
    count = np.zeros((4, len(MASS_CENTERS)), dtype=np.int64)
    mdigit = np.searchsorted(MASS_EDGES, logm, side="right") - 1
    for klass in range(4):
        for mbin in range(len(MASS_CENTERS)):
            mask = (web_class == klass) & (mdigit == mbin) & np.isfinite(ndot_esc) & (ndot_esc > 0.0)
            count[klass, mbin] = int(np.count_nonzero(mask))
            share[klass, mbin] = float(np.sum(ndot_esc[mask], dtype=np.float64)) / total if total > 0.0 else np.nan
    out["web_photon_share"] = share
    out["web_photon_count"] = count
    out["web_class_count"] = np.bincount(web_class, minlength=4).astype(np.int64)
    return out


def process_snapshot(args: argparse.Namespace, snap: int) -> dict[str, np.ndarray | float | int | str | bool]:
    cat_path, fof_file = validate_inputs(snap)
    print(f"Processing snap{snap:03d}", flush=True)
    with h5py.File(fof_file, "r") as fof, h5py.File(cat_path, "r") as cat:
        header = fof["Header"].attrs
        h = float(header.get("HubbleParam", DEFAULT_H))
        redshift = float(header["Redshift"])
        n_fof = int(fof["Group"]["GroupPos"].shape[0])
        sources = load_corrected_sources(cat, h, n_fof)
        source_mass = np.power(10.0, sources.logm.astype(np.float64))
        group = fof["Group"]
        r200 = np.asarray(read_group_field_for_gid(group, "Group_R_Crit200", sources.gid), dtype=np.float64)
        group_nsubs = np.asarray(read_group_field_for_gid(group, "GroupNsubs", sources.gid), dtype=np.int64)
        group_firstsub = np.asarray(read_group_field_for_gid(group, "GroupFirstSub", sources.gid), dtype=np.int64)

        print(f"  valid corrected sources: {sources.gid.size:,}", flush=True)
        grid, box_ckpc_h, cell_ckpc_h, mass_err = build_mass_grid(fof, args.grid, args.fof_chunk)
        smooth, smooth_mean_err = smooth_periodic_tophat(grid, args.peak_smoothing_cmpc * h * 1000.0, cell_ckpc_h)
        peak_pos, peak_values, peak_threshold = find_density_peaks(smooth, cell_ckpc_h, box_ckpc_h)
        peak_dist, peak_strength = query_peak_distance(
            fof, sources.gid, peak_pos, peak_values, box_ckpc_h, h, args.chunk_sources
        )
        d10, dr10, mr10, self10 = query_nearest_neighbors(
            fof, sources.gid, source_mass, r200, 1.0e10, box_ckpc_h, h, args.chunk_sources
        )
        d11, dr11, mr11, self11 = query_nearest_neighbors(
            fof, sources.gid, source_mass, r200, 1.0e11, box_ckpc_h, h, args.chunk_sources
        )

        raw_env = {
            "d_near_1e10_cmpc": d10,
            "d_near_1e10_r200": dr10,
            "mratio_near_1e10": mr10,
            "d_near_1e11_cmpc": d11,
            "d_near_1e11_r200": dr11,
            "mratio_near_1e11": mr11,
            "group_nsubs": group_nsubs,
            "d_peak_cmpc": peak_dist,
            "peak_strength": peak_strength,
        }
        env_values = make_env_axis_values(raw_env)

        logfesc = np.log10(np.clip(sources.fesc.astype(np.float64), args.fesc_floor, None))
        logndot = np.log10(np.clip(sources.ndot_esc, 1.0e-300, None))
        resid_fesc, fesc_mass_med, fesc_mass_count = mass_controlled_residual(
            logfesc, sources.logm.astype(np.float64), args.mass_control_min
        )
        resid_ndot, ndot_mass_med, ndot_mass_count = mass_controlled_residual(
            logndot, sources.logm.astype(np.float64), args.mass_control_min
        )
        env_summary = summarize_env_residuals(env_values, resid_fesc, resid_ndot, args.min_count)
        photon_summary = summarize_photon_share(env_values, sources.logm.astype(np.float64), sources.ndot_esc)

        source_cells = None
        web_summary: dict[str, np.ndarray] = {}
        web_enabled = not args.skip_tweb
        if web_enabled:
            print("  computing optional T-web classes", flush=True)
            source_cells = sample_source_cells(fof, sources.gid, args.grid, cell_ckpc_h, args.chunk_sources)
            web_class, web_fraction = compute_tweb_classes(smooth, source_cells, box_ckpc_h, args.tweb_threshold)
            web_summary = summarize_web(
                web_class, sources.logm.astype(np.float64), sources.ndot_esc, resid_fesc, resid_ndot, args.min_count
            )
            web_summary["web_fraction"] = web_fraction
        else:
            web_summary["web_fraction"] = np.full(4, np.nan)
            web_summary["web_class_count"] = np.zeros(4, dtype=np.int64)

        finite_near = int(np.count_nonzero(np.isfinite(d10)))
        finite_peak = int(np.count_nonzero(np.isfinite(peak_dist)))
        center_check_fesc = []
        center_check_ndot = []
        mdigit = np.searchsorted(MASS_EDGES, sources.logm, side="right") - 1
        for i in range(len(MASS_CENTERS)):
            mask_f = (mdigit == i) & np.isfinite(resid_fesc)
            mask_n = (mdigit == i) & np.isfinite(resid_ndot)
            if np.count_nonzero(mask_f) >= args.mass_control_min:
                center_check_fesc.append(float(np.median(resid_fesc[mask_f])))
            if np.count_nonzero(mask_n) >= args.mass_control_min:
                center_check_ndot.append(float(np.median(resid_ndot[mask_n])))

        result: dict[str, np.ndarray | float | int | str | bool] = {
            "snap": snap,
            "redshift": redshift,
            "h": h,
            "grid": args.grid,
            "source_count": sources.gid.size,
            "top_count": sources.top_count,
            "outside_count": sources.outside_count,
            "total_ndot_esc": sources.total_ndot_esc,
            "total_ndot_int": sources.total_ndot_int,
            "mass_grid_error": mass_err,
            "smooth_mean_error": smooth_mean_err,
            "peak_count": peak_pos.shape[0],
            "peak_threshold": peak_threshold,
            "finite_near_1e10": finite_near,
            "finite_peak": finite_peak,
            "self_excluded_1e10": self10,
            "self_excluded_1e11": self11,
            "group_richness_finite": int(np.count_nonzero(np.isfinite(group_nsubs))),
            "group_firstsub_nonnegative": int(np.count_nonzero(group_firstsub >= 0)),
            "mass_center_median_fesc_resid_absmax": float(np.max(np.abs(center_check_fesc))) if center_check_fesc else np.nan,
            "mass_center_median_ndot_resid_absmax": float(np.max(np.abs(center_check_ndot))) if center_check_ndot else np.nan,
            "web_enabled": web_enabled,
            "fesc_mass_median": fesc_mass_med,
            "fesc_mass_count": fesc_mass_count,
            "ndot_mass_median": ndot_mass_med,
            "ndot_mass_count": ndot_mass_count,
        }
        if args.save_raw:
            result.update(
                {
                    "logm": sources.logm,
                    "ndot_esc": sources.ndot_esc.astype(np.float64),
                    "fesc": sources.fesc.astype(np.float32),
                    "group_nsubs": group_nsubs.astype(np.int32),
                    "d_near_1e10_cmpc": d10,
                    "d_near_1e10_r200": dr10,
                    "mratio_near_1e10": mr10,
                    "d_near_1e11_cmpc": d11,
                    "d_near_1e11_r200": dr11,
                    "mratio_near_1e11": mr11,
                    "d_peak_cmpc": peak_dist,
                    "peak_strength": peak_strength,
                }
            )
        result.update(env_summary)
        result.update(photon_summary)
        result.update(web_summary)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path(snap, args.grid), **result)
    print(f"  wrote {cache_path(snap, args.grid)}", flush=True)
    return result


def load_or_build(args: argparse.Namespace, snap: int) -> dict[str, np.ndarray | float | int | str | bool]:
    path = cache_path(snap, args.grid)
    if path.exists() and not args.recompute:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    return process_snapshot(args, snap)


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / f"{stem}.png"
    pdf = OUT_DIR / f"{stem}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {png}", flush=True)
    print(f"wrote {pdf}", flush=True)


def plot_mass_controlled_residuals(results: list[dict[str, np.ndarray | float | int | str | bool]]) -> None:
    cmap, norm = redshift_cmap_norm()
    fig, axes = plt.subplots(2, 3, figsize=(7.25, 4.35), sharex=True, sharey="row", constrained_layout=True)
    for result in results:
        z = float(np.asarray(result["redshift"]))
        color = cmap(norm(z))
        label = rf"$z={z:.2f}$"
        for col, key in enumerate(LOCAL_ENV_KEYS):
            for row, metric in enumerate(("fesc", "ndot")):
                ax = axes[row, col]
                med = np.asarray(result[f"{key}_{metric}_med"], dtype=np.float64)
                p16 = np.asarray(result[f"{key}_{metric}_p16"], dtype=np.float64)
                p84 = np.asarray(result[f"{key}_{metric}_p84"], dtype=np.float64)
                count = np.asarray(result[f"{key}_{metric}_count"], dtype=np.int64)
                valid = np.isfinite(med) & (count >= 50)
                if not np.any(valid):
                    continue
                x = np.arange(1, 6)
                ax.plot(x[valid], med[valid], color=color, lw=1.45, label=label)
                ax.fill_between(x[valid], p16[valid], p84[valid], color=color, alpha=0.12, lw=0)
    for col, key in enumerate(LOCAL_ENV_KEYS):
        axes[0, col].set_title(LOCAL_ENV_LABELS[key])
        axes[1, col].set_xlabel("environment quintile")
        axes[1, col].set_xticks(np.arange(1, 6))
    axes[0, 0].set_ylabel(r"$\Delta \log f_{\rm esc,corr}$")
    axes[1, 0].set_ylabel(r"$\Delta \log \dot N_{\rm esc,corr}$")
    for ax in axes.ravel():
        ax.axhline(0.0, color="0.35", lw=0.75, ls=":")
        ax.set_xlim(0.7, 5.3)
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, location="right", pad=0.015, fraction=0.035)
    cbar.set_label("redshift")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    save_figure(fig, "fig_local_environment_mass_controlled_residuals")


def plot_photon_budget_share(results: list[dict[str, np.ndarray | float | int | str | bool]]) -> None:
    nrow = len(results)
    fig, axes = plt.subplots(
        nrow,
        3,
        figsize=(7.45, 1.75 * nrow),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    for row, result in enumerate(results):
        z = float(np.asarray(result["redshift"]))
        for col, key in enumerate(LOCAL_ENV_KEYS):
            ax = axes[row, col]
            share = np.asarray(result[f"{key}_photon_share"], dtype=np.float64)
            count = np.asarray(result[f"{key}_photon_count"], dtype=np.int64)
            for i in range(3):
                valid = np.isfinite(share[i]) & (share[i] > 0.0) & (count[i] > 0)
                if np.any(valid):
                    ax.plot(
                        MASS_CENTERS[valid],
                        share[i, valid],
                        color=TERTILE_COLORS[i],
                        lw=1.35,
                        label=TERTILE_LABELS[i],
                    )
            if row == 0:
                ax.set_title(LOCAL_ENV_LABELS[key])
            if col == 0:
                ax.set_ylabel(rf"$z={z:.2f}$" + "\n" + r"$\dot N_{\rm esc}$ share")
            if row == nrow - 1:
                ax.set_xlabel(r"$\log_{10}(M_{200}/{\rm M_\odot})$")
            ax.set_xlim(7.0, 13.5)
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 1.0)
    handles = [Line2D([0], [0], color=TERTILE_COLORS[i], lw=1.6, label=TERTILE_LABELS[i]) for i in range(3)]
    axes[0, -1].legend(handles=handles, loc="upper right", title="tertile")
    save_figure(fig, "fig_local_environment_photon_budget_share")


def plot_web_appendix(results: list[dict[str, np.ndarray | float | int | str | bool]]) -> None:
    enabled = [res for res in results if bool(np.asarray(res.get("web_enabled", False)))]
    if not enabled:
        print("T-web skipped; appendix figure not generated.", flush=True)
        return
    cmap, norm = redshift_cmap_norm()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), constrained_layout=True)
    x = np.arange(4)
    width = 0.13
    for i, result in enumerate(enabled):
        z = float(np.asarray(result["redshift"]))
        color = cmap(norm(z))
        offset = (i - (len(enabled) - 1) / 2.0) * width
        for ax, metric in zip(axes[0], ("fesc", "ndot")):
            med = np.asarray(result[f"web_{metric}_med"], dtype=np.float64)
            count = np.asarray(result[f"web_{metric}_count"], dtype=np.int64)
            valid = np.isfinite(med) & (count >= 50)
            ax.scatter(x[valid] + offset, med[valid], s=16, color=color)
        share = np.asarray(result["web_photon_share"], dtype=np.float64)
        for klass in range(4):
            valid = np.isfinite(share[klass]) & (share[klass] > 0.0)
            if np.any(valid):
                axes[1, 0].plot(MASS_CENTERS[valid], share[klass, valid], color=WEB_CLASS_COLORS[klass], lw=1.2, alpha=0.7)
        frac = np.asarray(result["web_fraction"], dtype=np.float64)
        axes[1, 1].plot(x, frac, color=color, marker="o", ms=3.2, lw=1.2)
    axes[0, 0].set_ylabel(r"$\Delta \log f_{\rm esc,corr}$")
    axes[0, 1].set_ylabel(r"$\Delta \log \dot N_{\rm esc,corr}$")
    for ax in axes[0]:
        ax.axhline(0.0, color="0.35", lw=0.75, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(WEB_CLASS_LABELS, rotation=20)
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(1e-5, 1.0)
    axes[1, 0].set_xlabel(r"$\log_{10}(M_{200}/{\rm M_\odot})$")
    axes[1, 0].set_ylabel(r"$\dot N_{\rm esc}$ share")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(WEB_CLASS_LABELS, rotation=20)
    axes[1, 1].set_ylabel("source fraction")
    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes, location="right", pad=0.015, fraction=0.035)
    cbar.set_label("redshift")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    save_figure(fig, "fig_local_environment_webclass_appendix")


def write_summary(results: list[dict[str, np.ndarray | float | int | str | bool]], args: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "local_environment_diagnostics_summary.txt"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("LyC local environment diagnostics summary\n")
        handle.write(f"snaps {' '.join(str(s) for s in args.snaps)}\n")
        handle.write(f"grid {args.grid}\n")
        handle.write(f"skip_tweb {args.skip_tweb}\n")
        handle.write(f"mass_control_min {args.mass_control_min}\n")
        handle.write(f"plot_min_count {args.min_count}\n")
        handle.write(f"fesc_floor {args.fesc_floor}\n\n")
        for result in results:
            snap = int(np.asarray(result["snap"]))
            z = float(np.asarray(result["redshift"]))
            handle.write(f"snap{snap:03d} z {z:.6f}\n")
            for key in (
                "source_count",
                "top_count",
                "outside_count",
                "total_ndot_esc",
                "total_ndot_int",
                "mass_grid_error",
                "smooth_mean_error",
                "peak_count",
                "finite_near_1e10",
                "finite_peak",
                "self_excluded_1e10",
                "self_excluded_1e11",
                "group_richness_finite",
                "group_firstsub_nonnegative",
                "mass_center_median_fesc_resid_absmax",
                "mass_center_median_ndot_resid_absmax",
                "web_enabled",
            ):
                value = result.get(key, "NA")
                if isinstance(value, np.ndarray):
                    value = value.item() if value.shape == () else value.tolist()
                handle.write(f"  {key} {value}\n")
            if bool(np.asarray(result.get("web_enabled", False))):
                handle.write(f"  web_class_count {np.asarray(result['web_class_count']).tolist()}\n")
                handle.write(f"  web_fraction {np.asarray(result['web_fraction']).tolist()}\n")
            for key in LOCAL_ENV_KEYS:
                fmed = np.asarray(result[f"{key}_fesc_med"], dtype=np.float64)
                nmed = np.asarray(result[f"{key}_ndot_med"], dtype=np.float64)
                handle.write(f"  {key}_fesc_residual_median {np.array2string(fmed, precision=4)}\n")
                handle.write(f"  {key}_ndot_residual_median {np.array2string(nmed, precision=4)}\n")
            handle.write("\n")
    print(f"wrote {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS))
    parser.add_argument("--grid", type=int, default=256)
    parser.add_argument("--fof-chunk", type=int, default=1_000_000)
    parser.add_argument("--chunk-sources", type=int, default=1_000_000)
    parser.add_argument("--peak-smoothing-cmpc", type=float, default=5.0)
    parser.add_argument("--skip-tweb", action="store_true")
    parser.add_argument("--tweb-threshold", type=float, default=0.0)
    parser.add_argument("--mass-control-min", type=int, default=100)
    parser.add_argument("--min-count", type=int, default=50)
    parser.add_argument("--fesc-floor", type=float, default=1.0e-6)
    parser.add_argument("--save-raw", action="store_true", help="Store per-source raw local-environment arrays in cache.")
    parser.add_argument("--recompute", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = [load_or_build(args, snap) for snap in args.snaps]
    results.sort(key=lambda item: float(np.asarray(item["redshift"])))
    plot_mass_controlled_residuals(results)
    plot_photon_budget_share(results)
    plot_web_appendix(results)
    write_summary(results, args)


if __name__ == "__main__":
    main()
