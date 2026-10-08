#!/usr/bin/env python3
"""Source-side LyC follow-up diagnostics in Miralda-style environments.

This script builds corrected escaped-photon source summaries for Lumina LyC
catalogs, including both the top-level halo rows and the ``outside_only``
rows.  The same source definition is used for Lorenz/Gini diagnostics,
environment heatmaps, radius sensitivity, and a hybrid source-sink photon
accounting figure.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
from scipy.fft import irfftn, rfftn

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import get_simpath  # noqa: E402


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
GLOBAL_CACHE = CACHE_DIR / "global_emissivity_overview_v7.npz"
SADAIN_SINK_CSV = CACHE_DIR / "sadain_recombination_budget_lumina.csv"

DEFAULT_SNAPS = (36, 57, 80, 121)
DEFAULT_RADII = (3.125, 5.0, 10.0, 20.0)
F_ESC_CLOUD = 0.18

MASS_EDGES = np.arange(7.0, 13.5 + 0.25, 0.25)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
DELTA_EDGES = np.arange(-1.5, 2.0 + 0.1, 0.1)
DELTA_CENTERS = 0.5 * (DELTA_EDGES[:-1] + DELTA_EDGES[1:])
FESC_EDGES = np.linspace(0.0, F_ESC_CLOUD, 181)
FESC_CENTERS = 0.5 * (FESC_EDGES[:-1] + FESC_EDGES[1:])

ENV_COLORS = ("#2c7fb8", "#636363", "#d95f0e")
ENV_LABELS = (r"low $\Delta_R$", r"mid $\Delta_R$", r"high $\Delta_R$")

DEFAULT_H = 0.6766
DEFAULT_OMEGA_BARYON = 0.04897468161
DEFAULT_X_H = 0.76
DEFAULT_Y_HE = 0.24
DEFAULT_ALPHA_B = 2.6e-13
CLUMPING_FACTORS = (3.0, 10.0, 30.0)

G_CGS = 6.67430e-8
M_PROTON_CGS = 1.67262192369e-24
MPC_CM = 3.0856775814913673e24
KM_CM = 1.0e5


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


def radius_tag(radius_cmpc: float) -> str:
    return f"r{radius_cmpc:g}".replace(".", "p")


def source_cache_path(snap: int, grid_size: int) -> Path:
    return CACHE_DIR / f"source_env_corrected_snap{snap:03d}_grid{grid_size}.npz"


def validate_inputs(snap: int) -> tuple[Path, Path]:
    cat = catalog_path(snap)
    fof = fof_path(snap)
    if not cat.exists():
        raise FileNotFoundError(f"Missing LyC catalog: {cat}")
    if not fof.exists():
        raise FileNotFoundError(f"Missing FoF catalog: {fof}")

    required_top = ("gid", "M_200", "Ndot_int", "f_esc")
    required_outside = ("gid", "M_200", "Ndot_int_corr", "Ndot_esc_corr")
    with h5py.File(cat, "r") as handle:
        missing = [key for key in required_top if key not in handle]
        if missing:
            raise KeyError(f"{cat} missing required top-level datasets: {missing}")
        lengths = {key: int(handle[key].shape[0]) for key in required_top}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{cat} top-level dataset lengths disagree: {lengths}")
        if "outside_only" in handle:
            outside = handle["outside_only"]
            missing = [key for key in required_outside if key not in outside]
            if missing:
                raise KeyError(f"{cat}/outside_only missing corrected datasets: {missing}")
            lengths = {key: int(outside[key].shape[0]) for key in required_outside}
            if len(set(lengths.values())) != 1:
                raise ValueError(f"{cat}/outside_only dataset lengths disagree: {lengths}")

    with h5py.File(fof, "r") as handle:
        required_fof = ("Group/GroupPos", "Group/Group_M_Crit200")
        missing = [key for key in required_fof if key not in handle]
        if missing:
            raise KeyError(f"{fof} missing required datasets: {missing}")
    return cat, fof


def read_sorted_rows_by_runs(ds: h5py.Dataset, indices: np.ndarray, max_gap: int = 4096) -> np.ndarray:
    """Read sorted integer rows using contiguous slices where possible."""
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


def build_mass_grid(fof_handle: h5py.File, grid_size: int, fof_chunk: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    group = fof_handle["Group"]
    pos_ds = group["GroupPos"]
    mass_ds = group["Group_M_Crit200"]
    box_ckpc_h = float(fof_handle["Header"].attrs["BoxSize"])
    cell_ckpc_h = box_ckpc_h / grid_size
    n_cell = grid_size**3
    grid = np.zeros(n_cell, dtype=np.float64)
    total_mass = 0.0
    n_total = int(pos_ds.shape[0])
    group_cell = np.empty(n_total, dtype=np.uint32)

    for start in range(0, n_total, fof_chunk):
        stop = min(start + fof_chunk, n_total)
        if start and start % max(fof_chunk * 10, 1) == 0:
            print(f"  FoF grid: {start:,}/{n_total:,}", flush=True)
        pos = np.asarray(pos_ds[start:stop], dtype=np.float64)
        cell_all = positions_to_cells(pos, cell_ckpc_h, grid_size).astype(np.uint32, copy=False)
        group_cell[start:stop] = cell_all
        mass = np.asarray(mass_ds[start:stop], dtype=np.float64)
        valid = np.isfinite(mass) & (mass > 0.0)
        if not np.any(valid):
            continue
        mass = mass[valid]
        cell = cell_all[valid].astype(np.int64, copy=False)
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
    return grid.reshape((grid_size, grid_size, grid_size)), group_cell, info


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
    print(f"  FFT smooth: R={radius_ckpc_h / 1000.0:.3f} ckpc/h*1e-3, kernel cells={kernel_cells:,}", flush=True)
    grid_fft = rfftn(grid.astype(np.float32, copy=False), workers=workers)
    kernel_fft = rfftn(kernel, workers=workers)
    grid_fft *= kernel_fft
    local_mass = irfftn(grid_fft, s=grid.shape, workers=workers).astype(np.float32, copy=False)
    return np.maximum(local_mass, 0.0), kernel_cells


def source_groups(cat_handle: h5py.File) -> list[tuple[str, h5py.Group | h5py.File]]:
    groups: list[tuple[str, h5py.Group | h5py.File]] = [("catalog", cat_handle)]
    if "outside_only" in cat_handle:
        groups.append(("outside_only", cat_handle["outside_only"]))
    return groups


def load_source_chunk(
    group: h5py.Group | h5py.File,
    start: int,
    stop: int,
    *,
    group_name: str,
    h: float,
    n_fof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    mass_unit = 1.0e10 / h
    gid = np.asarray(group["gid"][start:stop], dtype=np.int64)
    logm = np.log10(np.asarray(group["M_200"][start:stop], dtype=np.float64) * mass_unit)
    if group_name == "outside_only":
        ndot_int = np.asarray(group["Ndot_int_corr"][start:stop], dtype=np.float64)
        ndot_esc = np.asarray(group["Ndot_esc_corr"][start:stop], dtype=np.float64)
    else:
        ndot_inner = np.asarray(group["Ndot_int"][start:stop], dtype=np.float64)
        fesc_cgm = np.clip(np.asarray(group["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
        if "Ndot_outside" in group:
            ndot_out = np.asarray(group["Ndot_outside"][start:stop], dtype=np.float64)
            ndot_out = np.where(np.isfinite(ndot_out) & (ndot_out > 0.0), ndot_out, 0.0)
        else:
            ndot_out = np.zeros_like(ndot_inner)
        ndot_int = ndot_inner + ndot_out
        ndot_esc = F_ESC_CLOUD * (ndot_inner * fesc_cgm + ndot_out)
    fesc = np.divide(ndot_esc, ndot_int, out=np.full_like(ndot_esc, np.nan), where=ndot_int > 0.0)

    base = (
        (gid >= 0)
        & (gid < n_fof)
        & np.isfinite(logm)
        & np.isfinite(ndot_int)
        & (ndot_int > 0.0)
        & np.isfinite(ndot_esc)
        & (ndot_esc >= 0.0)
        & np.isfinite(fesc)
    )
    # Avoid reading the optional f_esc_corr field in the production loop; the
    # authoritative corrected-source sanity check is against the global cache.
    fesc_diff = np.nan

    if not np.any(base):
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f, empty_f, empty_f, fesc_diff

    return gid[base], logm[base], fesc[base], ndot_int[base], ndot_esc[base], fesc_diff


def load_source_group_all(
    group: h5py.Group | h5py.File,
    *,
    group_name: str,
    h: float,
    n_fof: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load one source group using the corrected definition used by the global cache."""
    mass_unit = 1.0e10 / h
    print(f"  load sources ({group_name})", flush=True)
    gid = np.asarray(group["gid"][:], dtype=np.int64)
    mhalo = np.asarray(group["M_200"][:], dtype=np.float32).astype(np.float64) * mass_unit
    logm = np.full(gid.shape, np.nan, dtype=np.float32)
    mass_ok = np.isfinite(mhalo) & (mhalo > 0.0)
    logm[mass_ok] = np.log10(mhalo[mass_ok]).astype(np.float32)
    del mhalo

    if group_name == "outside_only":
        ndot_int = np.asarray(group["Ndot_int_corr"][:], dtype=np.float64)
        ndot_esc = np.asarray(group["Ndot_esc_corr"][:], dtype=np.float64)
    else:
        ndot_inner = np.asarray(group["Ndot_int"][:], dtype=np.float64)
        fesc_cgm = np.clip(np.asarray(group["f_esc"][:], dtype=np.float32), 0.0, 1.0).astype(np.float64)
        if "Ndot_outside" in group:
            ndot_out = np.asarray(group["Ndot_outside"][:], dtype=np.float64)
            ndot_out = np.where(np.isfinite(ndot_out) & (ndot_out > 0.0), ndot_out, 0.0)
        else:
            ndot_out = np.zeros_like(ndot_inner)
        ndot_int = ndot_inner + ndot_out
        ndot_esc = F_ESC_CLOUD * (ndot_inner * fesc_cgm + ndot_out)
        del ndot_inner, fesc_cgm, ndot_out

    fesc = np.divide(ndot_esc, ndot_int, out=np.full_like(ndot_esc, np.nan), where=ndot_int > 0.0)
    valid = (
        (gid >= 0)
        & (gid < n_fof)
        & np.isfinite(logm)
        & np.isfinite(ndot_int)
        & (ndot_int > 0.0)
        & np.isfinite(ndot_esc)
        & (ndot_esc >= 0.0)
        & np.isfinite(fesc)
    )
    if not np.any(valid):
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f.astype(np.float32), empty_f.astype(np.float32), empty_f, empty_f
    return (
        gid[valid],
        logm[valid].astype(np.float32, copy=False),
        fesc[valid].astype(np.float32, copy=False),
        ndot_int[valid],
        ndot_esc[valid],
    )


def load_all_sources(
    cat_handle: h5py.File,
    *,
    h: float,
    n_fof: int,
) -> dict[str, np.ndarray | float | int]:
    gid_parts: list[np.ndarray] = []
    logm_parts: list[np.ndarray] = []
    fesc_parts: list[np.ndarray] = []
    ndot_int_parts: list[np.ndarray] = []
    ndot_esc_parts: list[np.ndarray] = []
    for group_name, group in source_groups(cat_handle):
        gid, logm, fesc, ndot_int, ndot_esc = load_source_group_all(group, group_name=group_name, h=h, n_fof=n_fof)
        if gid.size == 0:
            continue
        gid_parts.append(gid)
        logm_parts.append(logm)
        fesc_parts.append(fesc)
        ndot_int_parts.append(ndot_int)
        ndot_esc_parts.append(ndot_esc)

    if not gid_parts:
        raise RuntimeError("No valid corrected source rows.")
    gid = np.concatenate(gid_parts)
    logm = np.concatenate(logm_parts)
    fesc = np.concatenate(fesc_parts)
    ndot_int = np.concatenate(ndot_int_parts)
    ndot_esc = np.concatenate(ndot_esc_parts)
    return {
        "gid": gid,
        "logm": logm,
        "fesc": fesc,
        "ndot_int": ndot_int,
        "ndot_esc": ndot_esc,
        "source_count": int(gid.size),
        "total_int_corr": float(np.sum(ndot_int, dtype=np.float64)),
        "total_esc_corr": float(np.sum(ndot_esc, dtype=np.float64)),
    }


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


def compute_lorenz_metrics(weights: np.ndarray) -> dict[str, np.ndarray | float]:
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights[np.isfinite(weights) & (weights >= 0.0)]
    n = int(weights.size)
    total = float(np.sum(weights, dtype=np.float64))
    if n == 0 or total <= 0.0:
        raise RuntimeError("No positive corrected escaped-photon weights for Lorenz metrics.")

    desc = np.sort(weights)[::-1]
    cum = np.cumsum(desc, dtype=np.float64)
    x_all = np.arange(1, n + 1, dtype=np.float64) / n
    y_all = cum / total
    sample = np.unique(
        np.concatenate(
            [
                np.arange(min(n, 32), dtype=np.int64),
                np.geomspace(1, n, num=min(2500, max(2, n))).astype(np.int64) - 1,
                np.linspace(0, n - 1, num=min(1500, n), dtype=np.int64),
            ]
        )
    )
    sample = sample[(sample >= 0) & (sample < n)]

    asc = desc[::-1]
    rank = np.arange(1, n + 1, dtype=np.float64)
    gini = float((2.0 * np.sum(rank * asc, dtype=np.float64)) / (n * total) - (n + 1.0) / n)
    gini = min(max(gini, 0.0), 1.0)

    def top_share(frac: float) -> float:
        k = max(1, int(np.ceil(frac * n)))
        return float(cum[k - 1] / total)

    def source_fraction_for_share(frac: float) -> float:
        k = int(np.searchsorted(cum, frac * total, side="left")) + 1
        return float(k / n)

    return {
        "lorenz_x": x_all[sample].astype(np.float64),
        "lorenz_y": y_all[sample].astype(np.float64),
        "gini": gini,
        "top01_share": top_share(0.01),
        "top05_share": top_share(0.05),
        "top10_share": top_share(0.10),
        "frac_for_50": source_fraction_for_share(0.50),
        "frac_for_80": source_fraction_for_share(0.80),
        "frac_for_90": source_fraction_for_share(0.90),
    }


def clipped_bins(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.clip(idx, 0, edges.size - 2)


def compute_snapshot(
    *,
    snap: int,
    radii_cmpc: np.ndarray,
    grid_size: int,
    cat_chunk: int,
    fof_chunk: int,
    min_count: int,
    workers: int,
    force: bool,
    global_cache: Path,
) -> dict[str, np.ndarray | float | int]:
    path = source_cache_path(snap, grid_size)
    requested_radii = np.asarray(radii_cmpc, dtype=np.float64)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            cached_radii = np.asarray(data["radii_cmpc"], dtype=np.float64) if "radii_cmpc" in data.files else np.array([])
            if cached_radii.shape == requested_radii.shape and np.allclose(cached_radii, requested_radii, rtol=0.0, atol=1.0e-8):
                print(f"[cache] snap{snap:03d}: {path}", flush=True)
                return {key: data[key] for key in data.files}
            print(f"[stale cache] snap{snap:03d}: radii differ; recomputing", flush=True)

    cat, fof = validate_inputs(snap)
    print(f"[compute] snap{snap:03d}", flush=True)
    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        n_fof = int(ff["Group/GroupPos"].shape[0])
        radius_ckpc_h = requested_radii * 1000.0 * h

        mass_grid, group_cell, grid_info = build_mass_grid(ff, grid_size=grid_size, fof_chunk=fof_chunk)
        if grid_info["mass_conservation_frac"] > 5.0e-6:
            raise RuntimeError(f"snap{snap:03d}: mass grid failed conservation check: {grid_info}")

        delta_flats: list[np.ndarray] = []
        kernel_cells: list[int] = []
        smooth_mean: list[float] = []
        smooth_expected_mean: list[float] = []
        smooth_mean_frac: list[float] = []
        for radius in radius_ckpc_h:
            local_mass, n_kernel = smooth_periodic_tophat(
                mass_grid,
                cell_ckpc_h=float(grid_info["cell_ckpc_h"]),
                radius_ckpc_h=float(radius),
                workers=workers,
            )
            expected_mean = float(grid_info["grid_mass_sum"]) * n_kernel / grid_size**3
            mean_value = float(np.mean(local_mass, dtype=np.float64))
            frac = abs(mean_value - expected_mean) / max(expected_mean, 1.0)
            if frac > 2.0e-4:
                raise RuntimeError(
                    f"snap{snap:03d}: smoothed field mean check failed "
                    f"({mean_value:.6e} vs {expected_mean:.6e})"
                )
            delta_flats.append((local_mass / mean_value).reshape(-1).astype(np.float32, copy=False))
            kernel_cells.append(n_kernel)
            smooth_mean.append(mean_value)
            smooth_expected_mean.append(expected_mean)
            smooth_mean_frac.append(frac)
            del local_mass
        del mass_grid

        n_r = requested_radii.size
        source = load_all_sources(fc, h=h, n_fof=n_fof)
        gid = np.asarray(source.pop("gid"), dtype=np.int64)
        cell_all = group_cell[gid]
        del group_cell, gid
        logm = np.asarray(source.pop("logm"), dtype=np.float32)
        fesc = np.asarray(source.pop("fesc"), dtype=np.float32)
        ndot_int = np.asarray(source.pop("ndot_int"), dtype=np.float64)
        ndot_esc = np.asarray(source.pop("ndot_esc"), dtype=np.float64)
        source_count = int(source["source_count"])
        total_int_corr = float(source["total_int_corr"])
        total_esc_corr = float(source["total_esc_corr"])
        source.clear()
        max_fesc_corr_diff = np.nan
        if source_count == 0:
            raise RuntimeError(f"snap{snap:03d}: no valid corrected source rows.")

        lorenz = compute_lorenz_metrics(ndot_esc)

        n_env = 3
        n_mass = MASS_CENTERS.size
        n_delta = DELTA_CENTERS.size
        n_fesc = FESC_CENTERS.size
        delta_tertiles = np.zeros((n_r, 2), dtype=np.float64)
        valid_count_by_radius = np.zeros(n_r, dtype=np.int64)
        env_count = np.zeros((n_r, n_env, n_mass), dtype=np.float64)
        env_fesc_hist = np.zeros((n_r, n_env, n_mass, n_fesc), dtype=np.float64)
        env_ndot_int_sum = np.zeros((n_r, n_env, n_mass), dtype=np.float64)
        env_ndot_esc_sum = np.zeros((n_r, n_env, n_mass), dtype=np.float64)
        env_total_esc = np.zeros((n_r, n_env), dtype=np.float64)
        heat_count = np.zeros((n_r, n_delta, n_mass), dtype=np.float64)
        heat_fesc_hist = np.zeros((n_r, n_delta, n_mass, n_fesc), dtype=np.float64)
        heat_ndot_esc_sum = np.zeros((n_r, n_delta, n_mass), dtype=np.float64)

        mass_bin = clipped_bins(logm, MASS_EDGES)
        fesc_plot = np.clip(fesc, FESC_EDGES[0], FESC_EDGES[-1])
        fesc_bin = clipped_bins(fesc_plot, FESC_EDGES)
        del logm, fesc

        for ri, delta_flat in enumerate(delta_flats):
            print(f"  aggregate radius R={requested_radii[ri]:g} cMpc", flush=True)
            delta = np.asarray(delta_flat[cell_all], dtype=np.float32)
            good_delta = np.isfinite(delta) & (delta > 0.0)
            if not np.any(good_delta):
                raise RuntimeError(f"snap{snap:03d}: no valid Delta samples for R={requested_radii[ri]:g}.")
            log_delta = np.log10(delta[good_delta].astype(np.float64))
            delta_tertiles[ri] = np.nanquantile(log_delta, [1.0 / 3.0, 2.0 / 3.0])
            valid_count_by_radius[ri] = int(log_delta.size)

            mb = mass_bin[good_delta]
            fb = fesc_bin[good_delta]
            fesc_good = fesc_plot[good_delta]
            ndot_int_good = ndot_int[good_delta]
            ndot_esc_good = ndot_esc[good_delta]

            env_bin = np.searchsorted(delta_tertiles[ri], log_delta, side="right")
            valid_env = (env_bin >= 0) & (env_bin < n_env) & np.isfinite(fesc_good)
            if np.any(valid_env):
                flat2 = env_bin[valid_env] * n_mass + mb[valid_env]
                env_count[ri] += np.bincount(flat2, minlength=n_env * n_mass).reshape(n_env, n_mass)
                env_ndot_int_sum[ri] += np.bincount(
                    flat2, weights=ndot_int_good[valid_env], minlength=n_env * n_mass
                ).reshape(n_env, n_mass)
                env_ndot_esc_sum[ri] += np.bincount(
                    flat2, weights=ndot_esc_good[valid_env], minlength=n_env * n_mass
                ).reshape(n_env, n_mass)
                env_total_esc[ri] += np.bincount(
                    env_bin[valid_env], weights=ndot_esc_good[valid_env], minlength=n_env
                )
                flat3 = flat2 * n_fesc + fb[valid_env]
                env_fesc_hist[ri] += np.bincount(
                    flat3, minlength=n_env * n_mass * n_fesc
                ).reshape(n_env, n_mass, n_fesc)

            delta_bin = clipped_bins(log_delta, DELTA_EDGES)
            valid_heat = np.isfinite(fesc_good)
            if np.any(valid_heat):
                flat2h = delta_bin[valid_heat] * n_mass + mb[valid_heat]
                heat_count[ri] += np.bincount(flat2h, minlength=n_delta * n_mass).reshape(n_delta, n_mass)
                heat_ndot_esc_sum[ri] += np.bincount(
                    flat2h, weights=ndot_esc_good[valid_heat], minlength=n_delta * n_mass
                ).reshape(n_delta, n_mass)
                flat3h = flat2h * n_fesc + fb[valid_heat]
                heat_fesc_hist[ri] += np.bincount(
                    flat3h, minlength=n_delta * n_mass * n_fesc
                ).reshape(n_delta, n_mass, n_fesc)
            del delta, log_delta

        del delta_flats
        del cell_all, mass_bin, fesc_plot, fesc_bin, ndot_int, ndot_esc

    env_median_fesc = hist_quantile_from_edges(FESC_EDGES, env_fesc_hist, 0.5, min_count=min_count)
    heat_median_fesc = hist_quantile_from_edges(FESC_EDGES, heat_fesc_hist, 0.5, min_count=min_count)

    global_esc_diff_frac = np.nan
    global_int_diff_frac = np.nan
    if global_cache.exists():
        with np.load(global_cache, allow_pickle=False) as data:
            if "snap" in data.files and "total_esc" in data.files and "total_int" in data.files:
                matches = np.flatnonzero(np.asarray(data["snap"], dtype=np.int32) == snap)
                if matches.size:
                    idx = int(matches[0])
                    global_esc = float(np.asarray(data["total_esc"], dtype=np.float64)[idx])
                    global_int = float(np.asarray(data["total_int"], dtype=np.float64)[idx])
                    global_esc_diff_frac = abs(total_esc_corr - global_esc) / max(global_esc, 1.0)
                    global_int_diff_frac = abs(total_int_corr - global_int) / max(global_int, 1.0)

    payload: dict[str, np.ndarray | float | int] = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "h": np.asarray(h, dtype=np.float64),
        "source_definition": np.asarray("corrected_all"),
        "radii_cmpc": requested_radii,
        "radius_ckpc_h": radius_ckpc_h,
        "grid_size": np.asarray(grid_size, dtype=np.int32),
        "kernel_cells": np.asarray(kernel_cells, dtype=np.int64),
        "mass_edges": MASS_EDGES,
        "mass_centers": MASS_CENTERS,
        "delta_edges": DELTA_EDGES,
        "delta_centers": DELTA_CENTERS,
        "fesc_edges": FESC_EDGES,
        "fesc_centers": FESC_CENTERS,
        "delta_tertiles": delta_tertiles,
        "valid_count_by_radius": valid_count_by_radius,
        "source_count": np.asarray(source_count, dtype=np.int64),
        "total_int_corr": np.asarray(total_int_corr, dtype=np.float64),
        "total_esc_corr": np.asarray(total_esc_corr, dtype=np.float64),
        "max_fesc_corr_diff": np.asarray(max_fesc_corr_diff, dtype=np.float64),
        "global_esc_diff_frac": np.asarray(global_esc_diff_frac, dtype=np.float64),
        "global_int_diff_frac": np.asarray(global_int_diff_frac, dtype=np.float64),
        "env_count": env_count,
        "env_fesc_hist": env_fesc_hist,
        "env_median_fesc": env_median_fesc,
        "env_ndot_int_sum": env_ndot_int_sum,
        "env_ndot_esc_sum": env_ndot_esc_sum,
        "env_total_esc": env_total_esc,
        "heat_count": heat_count,
        "heat_fesc_hist": heat_fesc_hist,
        "heat_median_fesc": heat_median_fesc,
        "heat_ndot_esc_sum": heat_ndot_esc_sum,
        "smooth_mean": np.asarray(smooth_mean, dtype=np.float64),
        "smooth_expected_mean": np.asarray(smooth_expected_mean, dtype=np.float64),
        "smooth_mean_frac": np.asarray(smooth_mean_frac, dtype=np.float64),
        **{key: np.asarray(value) for key, value in grid_info.items()},
        **{key: np.asarray(value) for key, value in lorenz.items()},
    }

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp{path.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(path)
    print(f"[write] {path}", flush=True)
    return payload


def load_or_compute(args: argparse.Namespace) -> list[dict[str, np.ndarray | float | int]]:
    radii = np.asarray(args.radii_cmpc, dtype=np.float64)
    rows = [
        compute_snapshot(
            snap=snap,
            radii_cmpc=radii,
            grid_size=args.grid,
            cat_chunk=args.cat_chunk,
            fof_chunk=args.fof_chunk,
            min_count=args.min_count,
            workers=args.workers,
            force=args.force,
            global_cache=args.global_cache,
        )
        for snap in args.snaps
    ]
    return sorted(rows, key=lambda row: float(np.asarray(row["z"])), reverse=True)


def save_figure(fig: plt.Figure, stem: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{stem}.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.035)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    return out


def nearest_radius_index(row: dict[str, np.ndarray | float | int], radius_cmpc: float) -> int:
    radii = np.asarray(row["radii_cmpc"], dtype=np.float64)
    idx = int(np.argmin(np.abs(radii - radius_cmpc)))
    if not np.isclose(radii[idx], radius_cmpc, rtol=0.0, atol=1.0e-6):
        raise ValueError(f"Requested radius {radius_cmpc:g} cMpc is not in cache radii {radii}.")
    return idx


def plot_lorenz_gini(rows: list[dict[str, np.ndarray | float | int]]) -> Path:
    setup_style()
    z = np.asarray([float(np.asarray(row["z"])) for row in rows], dtype=np.float64)
    norm = plt.Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(2, 1, figsize=(4.7, 5.55), gridspec_kw={"height_ratios": (1.25, 1.0)})
    ax_lorenz, ax_metric = axes

    for row in rows:
        zval = float(np.asarray(row["z"]))
        x = np.asarray(row["lorenz_x"], dtype=np.float64)
        y = np.asarray(row["lorenz_y"], dtype=np.float64)
        good = np.isfinite(x) & np.isfinite(y) & (x > 0.0)
        ax_lorenz.plot(x[good], y[good], color=cmap(norm(zval)), lw=1.85, label=rf"$z={zval:.2f}$")

    ax_lorenz.plot([1.0e-7, 1.0], [1.0e-7, 1.0], color="0.7", lw=0.8, ls=":")
    ax_lorenz.axhline(0.5, color="0.82", lw=0.7, ls="--")
    ax_lorenz.axhline(0.8, color="0.82", lw=0.7, ls="--")
    ax_lorenz.set_xscale("log")
    ax_lorenz.set_xlim(2.0e-7, 1.0)
    ax_lorenz.set_ylim(0.0, 1.02)
    ax_lorenz.set_ylabel(r"cumulative $\dot N_{\rm esc,corr}$")
    ax_lorenz.set_xlabel(r"source-row fraction, brightest first")
    ax_lorenz.set_title("escaped-photon concentration")
    ax_lorenz.legend(loc="lower right", ncol=2)

    order = np.argsort(z)[::-1]
    z_plot = z[order]
    gini = np.asarray([float(np.asarray(row["gini"])) for row in rows], dtype=np.float64)[order]
    top01 = np.asarray([float(np.asarray(row["top01_share"])) for row in rows], dtype=np.float64)[order]
    top05 = np.asarray([float(np.asarray(row["top05_share"])) for row in rows], dtype=np.float64)[order]
    top10 = np.asarray([float(np.asarray(row["top10_share"])) for row in rows], dtype=np.float64)[order]
    ax_metric.plot(z_plot, gini, color="#111111", marker="o", lw=1.65, label="Gini")
    ax_metric.plot(z_plot, top01, color="#be123c", marker="s", lw=1.45, label="top 1% share")
    ax_metric.plot(z_plot, top05, color="#d95f0e", marker="^", lw=1.45, label="top 5% share")
    ax_metric.plot(z_plot, top10, color="#2c7fb8", marker="D", lw=1.45, label="top 10% share")
    ax_metric.set_xlim(float(np.nanmax(z_plot)) + 0.35, float(np.nanmin(z_plot)) - 0.35)
    ax_metric.set_ylim(0.0, 1.02)
    ax_metric.set_xlabel(r"Redshift $z$")
    ax_metric.set_ylabel("fraction")
    ax_metric.legend(loc="lower right", ncol=2)
    for ax in axes:
        ax.grid(color="0.9", lw=0.45, alpha=0.65)
    return save_figure(fig, "fig_escaped_photon_lorenz_gini_corrected")


def plot_heatmap(rows: list[dict[str, np.ndarray | float | int]], radius_cmpc: float, min_count: int) -> Path:
    setup_style()
    n_col = len(rows)
    fig, axes = plt.subplots(2, n_col, figsize=(2.85 * n_col, 5.3), sharex=True, sharey=True, constrained_layout=True)
    if n_col == 1:
        axes = np.asarray(axes).reshape(2, 1)

    fesc_norm = mcolors.LogNorm(vmin=1.0e-4, vmax=F_ESC_CLOUD)
    share_norm = mcolors.LogNorm(vmin=1.0e-6, vmax=0.25)
    fesc_mesh = None
    share_mesh = None
    for col, row in enumerate(rows):
        ri = nearest_radius_index(row, radius_cmpc)
        z = float(np.asarray(row["z"]))
        count = np.asarray(row["heat_count"], dtype=np.float64)[ri]
        median = np.asarray(row["heat_median_fesc"], dtype=np.float64)[ri]
        esc = np.asarray(row["heat_ndot_esc_sum"], dtype=np.float64)[ri]
        total_esc = float(np.asarray(row["total_esc_corr"]))
        share = np.divide(esc, total_esc, out=np.full_like(esc, np.nan), where=total_esc > 0.0)

        median_plot = np.where((count >= min_count) & np.isfinite(median) & (median > 0.0), median, np.nan)
        share_plot = np.where(np.isfinite(share) & (share > 0.0), share, np.nan)
        ax_top = axes[0, col]
        ax_bottom = axes[1, col]
        fesc_mesh = ax_top.pcolormesh(
            MASS_EDGES,
            DELTA_EDGES,
            np.ma.masked_invalid(median_plot),
            cmap="magma",
            norm=fesc_norm,
            shading="auto",
        )
        share_mesh = ax_bottom.pcolormesh(
            MASS_EDGES,
            DELTA_EDGES,
            np.ma.masked_invalid(share_plot),
            cmap="viridis",
            norm=share_norm,
            shading="auto",
        )
        ax_top.set_title(rf"$z={z:.2f}$")
        ax_top.text(0.03, 0.05, rf"$R={radius_cmpc:g}\,$cMpc", transform=ax_top.transAxes, color="w", fontsize=7.2)
        ax_bottom.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")

    axes[0, 0].set_ylabel(r"$\log_{10}\Delta_R$")
    axes[1, 0].set_ylabel(r"$\log_{10}\Delta_R$")
    for ax in axes.ravel():
        ax.set_xlim(MASS_EDGES[0], MASS_EDGES[-1])
        ax.set_ylim(DELTA_EDGES[0], DELTA_EDGES[-1])
        ax.grid(color="w", lw=0.25, alpha=0.25)
    if fesc_mesh is not None:
        cb = fig.colorbar(fesc_mesh, ax=axes[0, :], shrink=0.86, pad=0.012)
        cb.set_label(r"median $f_{\rm esc,corr}$")
    if share_mesh is not None:
        cb = fig.colorbar(share_mesh, ax=axes[1, :], shrink=0.86, pad=0.012)
        cb.set_label(r"$\dot N_{\rm esc,corr}$ share")
    return save_figure(fig, f"fig_miralda_environment_heatmap_corrected_{radius_tag(radius_cmpc)}")


def plot_env_mass_for_radius(
    rows: list[dict[str, np.ndarray | float | int]],
    radius_cmpc: float,
    min_count: int,
) -> Path:
    setup_style()
    n_col = len(rows)
    fig, axes = plt.subplots(2, n_col, figsize=(2.65 * n_col, 5.1), sharex=True, constrained_layout=True)
    if n_col == 1:
        axes = np.asarray(axes).reshape(2, 1)

    for col, row in enumerate(rows):
        ri = nearest_radius_index(row, radius_cmpc)
        z = float(np.asarray(row["z"]))
        median_fesc = np.asarray(row["env_median_fesc"], dtype=np.float64)[ri]
        count = np.asarray(row["env_count"], dtype=np.float64)[ri]
        ndot_esc_sum = np.asarray(row["env_ndot_esc_sum"], dtype=np.float64)[ri]
        total_ndot_esc = float(np.asarray(row["total_esc_corr"]))
        share = np.divide(ndot_esc_sum, total_ndot_esc, out=np.full_like(ndot_esc_sum, np.nan), where=total_ndot_esc > 0)

        ax_top = axes[0, col]
        ax_bottom = axes[1, col]
        for env_idx, (color, label) in enumerate(zip(ENV_COLORS, ENV_LABELS)):
            ok = np.isfinite(median_fesc[env_idx]) & (median_fesc[env_idx] > 0.0) & (count[env_idx] >= min_count)
            if np.any(ok):
                ax_top.plot(MASS_CENTERS[ok], median_fesc[env_idx, ok], color=color, lw=1.65, label=label)
            ok_share = np.isfinite(share[env_idx]) & (share[env_idx] > 0.0) & (count[env_idx] >= min_count)
            if np.any(ok_share):
                ax_bottom.plot(MASS_CENTERS[ok_share], share[env_idx, ok_share], color=color, lw=1.65)

        ax_top.set_title(rf"$z={z:.2f}$")
        ax_top.set_yscale("log")
        ax_top.set_ylim(1.0e-5, F_ESC_CLOUD * 1.35)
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
        ax_bottom.set_yscale("log")
        ax_bottom.set_ylim(1.0e-5, 0.8)
        ax_bottom.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")

    axes[0, 0].set_ylabel(r"median $f_{\rm esc,corr}$")
    axes[1, 0].set_ylabel(r"escaped photon share per 0.25 dex")
    axes[0, 0].legend(loc="upper right")
    for ax in axes.ravel():
        ax.set_xlim(MASS_EDGES[0], MASS_EDGES[-1])
        ax.grid(color="0.9", lw=0.45, alpha=0.65)
    return save_figure(fig, f"fig_miralda_environment_fesc_mass_corrected_{radius_tag(radius_cmpc)}")


def plot_radius_sensitivity(rows: list[dict[str, np.ndarray | float | int]]) -> Path:
    setup_style()
    n = len(rows)
    n_col = min(2, n)
    n_row = int(np.ceil(n / n_col))
    fig, axes = plt.subplots(n_row, n_col, figsize=(3.2 * n_col, 2.55 * n_row), squeeze=False, constrained_layout=True)

    for ax, row in zip(axes.ravel(), rows):
        z = float(np.asarray(row["z"]))
        radii = np.asarray(row["radii_cmpc"], dtype=np.float64)
        env_total = np.asarray(row["env_total_esc"], dtype=np.float64)
        total = float(np.asarray(row["total_esc_corr"]))
        share = np.divide(env_total, total, out=np.full_like(env_total, np.nan), where=total > 0.0)
        for env_idx, (color, label) in enumerate(zip(ENV_COLORS, ENV_LABELS)):
            ax.plot(radii, share[:, env_idx], color=color, marker="o", lw=1.65, label=label)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mticker.FixedLocator(radii))
        ax.xaxis.set_major_formatter(mticker.FixedFormatter([f"{radius:g}" for radius in radii]))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(0.0, 1.0)
        ax.set_title(rf"$z={z:.2f}$")
        ax.set_xlabel(r"$R_{\rm env}$ [cMpc]")
        ax.set_ylabel(r"$\dot N_{\rm esc,corr}$ share")
        ax.grid(color="0.9", lw=0.45, alpha=0.65)
    for ax in axes.ravel()[len(rows) :]:
        ax.axis("off")
    axes.ravel()[0].legend(loc="best")
    return save_figure(fig, "fig_miralda_environment_radius_sensitivity_corrected")


def mean_hydrogen_density_cm3(h: float, omega_baryon: float, x_h: float) -> float:
    h0 = 100.0 * h * KM_CM / MPC_CM
    rho_crit0 = 3.0 * h0**2 / (8.0 * np.pi * G_CGS)
    return x_h * omega_baryon * rho_crit0 / M_PROTON_CGS


def required_emissivity(
    z: np.ndarray,
    c_hii: float,
    *,
    n_h0_cm3: float,
    alpha_b: float,
    x_h: float,
    y_he: float,
) -> tuple[np.ndarray, np.ndarray]:
    z = np.asarray(z, dtype=np.float64)
    chi = y_he / (4.0 * x_h)
    t_rec = 1.0 / (c_hii * alpha_b * (1.0 + 2.0 * chi) * n_h0_cm3 * (1.0 + z) ** 3)
    dotn_req = n_h0_cm3 * MPC_CM**3 / t_rec
    return dotn_req, t_rec


def read_cosmology_from_first_catalog(snaps: np.ndarray) -> tuple[float, float, str]:
    for snap in np.asarray(snaps, dtype=np.int32):
        path = catalog_path(int(snap))
        if not path.exists():
            continue
        try:
            with h5py.File(path, "r") as handle:
                h = float(handle.attrs.get("HubbleParam", DEFAULT_H))
                omega_b = float(handle.attrs.get("OmegaBaryon", DEFAULT_OMEGA_BARYON))
        except OSError:
            continue
        if np.isfinite(h) and h > 0.0 and np.isfinite(omega_b) and omega_b > 0.0:
            return h, omega_b, str(path)
    return DEFAULT_H, DEFAULT_OMEGA_BARYON, "fallback defaults"


def positive_log_limits(values: list[np.ndarray], pad_dex: float = 0.15) -> tuple[float, float]:
    merged = np.concatenate([np.ravel(np.asarray(value, dtype=np.float64)) for value in values])
    good = merged[np.isfinite(merged) & (merged > 0.0)]
    if good.size == 0:
        return 1.0, 10.0
    logs = np.log10(good)
    return float(10.0 ** (np.nanmin(logs) - pad_dex)), float(10.0 ** (np.nanmax(logs) + pad_dex))


def load_sadain_sink_table(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    data = np.genfromtxt(path, delimiter=",", names=True)
    required = ("z", "ndot_rec_cMpc3_s", "ndot_rec_fixedT_cMpc3_s", "nrec_cumulative", "nrec_fixedT_cumulative")
    missing = [key for key in required if key not in data.dtype.names]
    if missing:
        raise KeyError(f"{path} missing Sadain sink columns: {missing}")
    return {key: np.asarray(data[key], dtype=np.float64) for key in required}


def plot_source_sink_accounting(global_cache: Path, sadain_csv: Path) -> Path:
    setup_style()
    if not global_cache.exists():
        raise FileNotFoundError(f"Missing corrected global emissivity cache: {global_cache}")
    with np.load(global_cache, allow_pickle=False) as payload:
        z = np.asarray(payload["z"], dtype=np.float64)
        snap = np.asarray(payload["snap"], dtype=np.int32) if "snap" in payload.files else np.full(z.shape, -1)
        volume = np.asarray(payload["volume"], dtype=np.float64)
        total_int = np.asarray(payload["total_int"], dtype=np.float64)
        total_esc = np.asarray(payload["total_esc"], dtype=np.float64)

    valid = (
        np.isfinite(z)
        & np.isfinite(volume)
        & (volume > 0.0)
        & np.isfinite(total_int)
        & (total_int > 0.0)
        & np.isfinite(total_esc)
        & (total_esc > 0.0)
    )
    z = z[valid]
    snap = snap[valid]
    volume = volume[valid]
    total_int = total_int[valid]
    total_esc = total_esc[valid]
    order = np.argsort(z)
    z = z[order]
    snap = snap[order]
    volume = volume[order]
    total_int = total_int[order]
    total_esc = total_esc[order]
    ndot_esc = total_esc / volume
    ndot_int = total_int / volume

    h, omega_b, cosmo_source = read_cosmology_from_first_catalog(snap)
    n_h0 = mean_hydrogen_density_cm3(h, omega_b, DEFAULT_X_H)
    req: dict[float, np.ndarray] = {}
    t_rec: dict[float, np.ndarray] = {}
    for c_hii in CLUMPING_FACTORS:
        req[c_hii], t_rec[c_hii] = required_emissivity(
            z,
            c_hii,
            n_h0_cm3=n_h0,
            alpha_b=DEFAULT_ALPHA_B,
            x_h=DEFAULT_X_H,
            y_he=DEFAULT_Y_HE,
        )

    sadain = load_sadain_sink_table(sadain_csv)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(4.45, 5.25),
        sharex=True,
        gridspec_kw={"height_ratios": (1.35, 1.0), "hspace": 0.06},
    )
    ax_top, ax_ratio = axes
    gold = "#E69F00"
    red = "#C71F50"
    blue = "#0072B2"
    fid = "0.08"

    ax_top.fill_between(z, req[3.0], req[30.0], color=gold, alpha=0.20, lw=0.0, label=r"Madau required, $C=3$--$30$")
    ax_top.plot(z, req[10.0], color=gold, lw=1.35, ls="--", label=r"Madau required, $C=10$")
    ax_top.plot(z, ndot_esc, color=red, marker="s", ms=3.4, lw=1.75, label=r"Lumina escaped, corrected")
    ratio_values = [ndot_esc / req[c] for c in CLUMPING_FACTORS]
    if sadain is not None:
        s_order = np.argsort(sadain["z"])
        z_s = sadain["z"][s_order]
        ndot_rec = sadain["ndot_rec_cMpc3_s"][s_order]
        ndot_fixed = sadain["ndot_rec_fixedT_cMpc3_s"][s_order]
        ax_top.plot(z_s, ndot_rec, color="#009E73", lw=1.65, label="Sadain exact sink")
        ax_top.plot(z_s, ndot_fixed, color="#009E73", lw=1.1, ls=":", label="Sadain fixed-T sink")
        interp_rec = np.interp(z, z_s, ndot_rec)
        ratio_values.append(ndot_esc / interp_rec)

    ax_top.set_yscale("log")
    ax_top.set_ylim(positive_log_limits([ndot_esc, req[3.0], req[30.0]] + ([sadain["ndot_rec_cMpc3_s"]] if sadain is not None else [])))
    ax_top.set_ylabel(r"$\dot n\ [{\rm s}^{-1}\,{\rm cMpc}^{-3}]$")
    ax_top.legend(loc="lower right", handlelength=2.0, borderpad=0.2, labelspacing=0.3)

    styles = {
        3.0: dict(color=blue, marker="o", label=r"$C=3$"),
        10.0: dict(color=fid, marker="s", label=r"$C=10$"),
        30.0: dict(color=gold, marker="^", label=r"$C=30$"),
    }
    for c_hii in CLUMPING_FACTORS:
        ax_ratio.plot(z, ndot_esc / req[c_hii], lw=1.35, ms=3.0, **styles[c_hii])
    if sadain is not None:
        interp_rec = np.interp(z, z_s, ndot_rec)
        ax_ratio.plot(z, ndot_esc / interp_rec, color="#009E73", marker="D", ms=3.0, lw=1.45, label="exact sink")
    ax_ratio.axhline(1.0, color="0.45", lw=0.9, ls=":")
    ax_ratio.set_yscale("log")
    ax_ratio.set_ylim(positive_log_limits(ratio_values + [np.asarray([1.0])]))
    ax_ratio.set_ylabel(r"$\dot n_{\rm esc}/\dot n_{\rm sink}$")
    ax_ratio.set_xlabel(r"Redshift $z$")
    ax_ratio.legend(loc="lower right", ncol=2, handlelength=1.55, columnspacing=0.8)

    for ax in axes:
        ax.set_xlim(float(np.nanmax(z)) + 0.35, float(np.nanmin(z)) - 0.35)
        ax.grid(color="0.9", lw=0.45, alpha=0.65)

    out = save_figure(fig, "fig_source_sink_photon_accounting_hybrid")
    lines = [
        "Lumina corrected source-sink photon accounting",
        f"global_cache {global_cache}",
        f"sadain_sink_csv {sadain_csv}",
        f"sadain_exact_sink_table_found {str(sadain is not None).lower()}",
        f"cosmology_h {h:.8f}",
        f"cosmology_omega_baryon {omega_b:.11f}",
        f"cosmology_source {cosmo_source}",
        f"alpha_B_cm3_s {DEFAULT_ALPHA_B:.8e}",
        "snap z log10_ndot_int_corr log10_ndot_esc_corr fesc_global ratio_C3 ratio_C10 ratio_C30",
    ]
    for i in range(z.size):
        fesc_global = total_esc[i] / total_int[i]
        lines.append(
            f"{int(snap[i]):03d} {z[i]:.8f} {np.log10(ndot_int[i]):.8f} {np.log10(ndot_esc[i]):.8f} "
            f"{fesc_global:.8f} {ndot_esc[i] / req[3.0][i]:.8e} {ndot_esc[i] / req[10.0][i]:.8e} "
            f"{ndot_esc[i] / req[30.0][i]:.8e}"
        )
    summary = OUT_DIR / "fig_source_sink_photon_accounting_hybrid_summary.txt"
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {summary}", flush=True)
    return out


def write_summary(rows: list[dict[str, np.ndarray | float | int]], min_count: int) -> None:
    lines = [
        "LyC corrected source environment follow-up summary",
        "source_definition corrected_all: top-level catalog rows + outside_only rows",
        f"minimum_median_count {min_count}",
        (
            "snap z source_count log10_total_int_corr log10_total_esc_corr "
            "gini top01 top05 top10 frac50 frac80 frac90 "
            "global_esc_diff_frac global_int_diff_frac max_smooth_mean_frac"
        ),
    ]
    for row in rows:
        snap = int(np.asarray(row["snap"]))
        z = float(np.asarray(row["z"]))
        total_int = float(np.asarray(row["total_int_corr"]))
        total_esc = float(np.asarray(row["total_esc_corr"]))
        lines.append(
            f"{snap:03d} {z:.8f} {int(np.asarray(row['source_count'])):d} "
            f"{np.log10(total_int):.8f} {np.log10(total_esc):.8f} "
            f"{float(np.asarray(row['gini'])):.8f} "
            f"{float(np.asarray(row['top01_share'])):.8f} "
            f"{float(np.asarray(row['top05_share'])):.8f} "
            f"{float(np.asarray(row['top10_share'])):.8f} "
            f"{float(np.asarray(row['frac_for_50'])):.8e} "
            f"{float(np.asarray(row['frac_for_80'])):.8e} "
            f"{float(np.asarray(row['frac_for_90'])):.8e} "
            f"{float(np.asarray(row['global_esc_diff_frac'])):.8e} "
            f"{float(np.asarray(row['global_int_diff_frac'])):.8e} "
            f"{float(np.nanmax(np.asarray(row['smooth_mean_frac'], dtype=np.float64))):.8e}"
        )
    path = OUT_DIR / "fig_lyc_source_environment_followups_summary.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {path}", flush=True)


def print_summary(rows: list[dict[str, np.ndarray | float | int]], min_count: int) -> None:
    print("\nLyC corrected source follow-up summary:", flush=True)
    for row in rows:
        snap = int(np.asarray(row["snap"]))
        z = float(np.asarray(row["z"]))
        source_count = int(np.asarray(row["source_count"]))
        total_esc = float(np.asarray(row["total_esc_corr"]))
        gini = float(np.asarray(row["gini"]))
        nonempty = int(np.count_nonzero(np.asarray(row["env_count"]) >= min_count))
        print(
            f"  snap{snap:03d} z={z:.3f}: sources={source_count:,}, "
            f"log10 total_esc_corr={np.log10(total_esc):.3f}, gini={gini:.3f}, "
            f"median bins={nonempty}",
            flush=True,
        )
        print(
            f"    mass conservation={float(np.asarray(row['mass_conservation_frac'])):.3e}, "
            f"max smooth mean error={float(np.nanmax(np.asarray(row['smooth_mean_frac'], dtype=np.float64))):.3e}, "
            f"global esc diff={float(np.asarray(row['global_esc_diff_frac'])):.3e}",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS), help="snapshots to process")
    parser.add_argument(
        "--radii-cmpc",
        nargs="+",
        type=float,
        default=list(DEFAULT_RADII),
        help="environment top-hat radii in comoving Mpc",
    )
    parser.add_argument("--grid", type=int, default=256, help="periodic grid size along one dimension")
    parser.add_argument("--cat-chunk", type=int, default=1_000_000, help="LyC catalog chunk size")
    parser.add_argument("--fof-chunk", type=int, default=2_000_000, help="FoF catalog chunk size")
    parser.add_argument("--min-count", type=int, default=50, help="minimum source rows for plotted median fesc bins")
    parser.add_argument("--workers", type=int, default=1, help="FFT worker count")
    parser.add_argument("--source", choices=("corrected",), default="corrected", help="source definition")
    parser.add_argument("--heatmap-radius-cmpc", type=float, default=10.0, help="radius used for main heatmap")
    parser.add_argument("--global-cache", type=Path, default=GLOBAL_CACHE, help="corrected global emissivity cache")
    parser.add_argument("--sadain-sink-csv", type=Path, default=SADAIN_SINK_CSV, help="optional Sadain exact sink table")
    parser.add_argument("--force", action="store_true", help="recompute existing source-environment caches")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_or_compute(args)
    print_summary(rows, min_count=args.min_count)
    write_summary(rows, min_count=args.min_count)
    plot_lorenz_gini(rows)
    plot_heatmap(rows, radius_cmpc=args.heatmap_radius_cmpc, min_count=args.min_count)
    for radius in np.asarray(args.radii_cmpc, dtype=np.float64):
        plot_env_mass_for_radius(rows, radius_cmpc=float(radius), min_count=args.min_count)
    plot_radius_sensitivity(rows)
    plot_source_sink_accounting(args.global_cache, args.sadain_sink_csv)


if __name__ == "__main__":
    main()
