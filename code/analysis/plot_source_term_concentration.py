#!/usr/bin/env python3
"""LyC source-term concentration diagnostics.

The figures built here describe where the intrinsic LyC source term lives
inside each halo before asking whether the photons escape.  For each top-level
catalog halo we summarize the per-star source array by source count, effective
source count, brightest-source share, and Ndot-weighted stellar age.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
import shutil
import sys

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


ROOT = Path(__file__).resolve().parents[2]

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"

DEFAULT_SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 102, 106, 111, 116, 121, 126, 131)
DEFAULT_PARTIAL_DIRS = (
    Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc/partial_snap126_dtm"),
    Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc/partial_snap121_dtm"),
)

CACHE_VERSION = 2
MIN_COUNT_DEFAULT = 50
CHUNK_HALOS_DEFAULT = 5_000_000
MAX_STAR_ROWS_DEFAULT = 20_000_000

MASS_EDGES = np.arange(7.0, 13.5 + 0.25 + 1.0e-9, 0.25)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
NDOT_EDGES = np.arange(46.5, 56.75 + 0.25 + 1.0e-9, 0.25)
NDOT_CENTERS = 0.5 * (NDOT_EDGES[:-1] + NDOT_EDGES[1:])

METRICS = (
    "log_nsrc",
    "log_neff_src",
    "top1_src_share",
    "age_ndot_weighted_myr",
)
METRIC_LABELS = {
    "log_nsrc": r"$N_{\rm src}$",
    "log_neff_src": r"$N^{\rm eff}_{\rm src}$",
    "top1_src_share": r"$\max_i\dot N_i/\sum_i\dot N_i$",
    "age_ndot_weighted_myr": r"$\langle t_\star\rangle$",
}
METRIC_SHORT_LABELS = {
    "log_nsrc": r"$N_{\rm src}$",
    "log_neff_src": r"$N_{\rm eff}$",
    "top1_src_share": "top source share",
    "age_ndot_weighted_myr": "source age",
}
Y_EDGES = {
    "log_nsrc": np.arange(-0.05, 8.0 + 0.05 + 1.0e-9, 0.05),
    "log_neff_src": np.arange(-0.05, 8.0 + 0.05 + 1.0e-9, 0.05),
    "top1_src_share": np.linspace(0.0, 1.0, 201),
    "age_ndot_weighted_myr": np.arange(0.0, 1500.0 + 2.5 + 1.0e-9, 2.5),
}

XAXIS_INFO = {
    "mass": {
        "edges": MASS_EDGES,
        "centers": MASS_CENTERS,
        "label": r"$M_{\rm halo}\ [{\rm M}_\odot]$",
        "filename": "fig_source_term_concentration_vs_mass",
    },
    "ndot": {
        "edges": NDOT_EDGES,
        "centers": NDOT_CENTERS,
        "label": r"$\dot N_{\rm int}\ [{\rm s}^{-1}]$",
        "filename": "fig_source_term_concentration_vs_ndot",
    },
}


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


def catalog_path(snap: int, catalog_dir: Path = CATALOG_DIR) -> Path:
    return catalog_dir / f"ion_{snap:03d}_dtm.hdf5"


def cache_path(snap: int, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"source_term_concentration_snap{snap:03d}.npz"


def as_text(value: np.ndarray | str) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(arr.tolist())


def validate_catalog(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing LyC catalog: {path}")
    with h5py.File(path, "r") as handle:
        required = ("gid", "M_200", "Ndot_int", "stars/offset", "stars/Ndot_int")
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"{path} missing required datasets: {missing}")
        n_halo = int(handle["gid"].shape[0])
        if int(handle["M_200"].shape[0]) != n_halo or int(handle["Ndot_int"].shape[0]) != n_halo:
            raise ValueError(f"{path} top-level halo datasets have inconsistent lengths")
        if int(handle["stars/offset"].shape[0]) != n_halo + 1:
            raise ValueError(f"{path}/stars/offset length must be n_halo + 1")


def age_to_myr(age_raw: np.ndarray) -> np.ndarray:
    """Convert catalog stellar ages to Myr.

    Lumina source catalogs store ``age_star`` in Gyr in the current products
    (values are typically < 1 at these redshifts).  If a future catalog already
    stores Myr-scale values, leave them unchanged.
    """

    age = np.asarray(age_raw, dtype=np.float64)
    finite = np.isfinite(age)
    if not np.any(finite):
        return age
    if float(np.nanmax(age[finite])) <= 20.0:
        return age * 1000.0
    return age


def read_sorted_rows_by_runs(ds: h5py.Dataset, indices: np.ndarray, max_gap: int = 64) -> np.ndarray:
    """Read sorted rows using short contiguous runs.

    h5py point selection can be slow for long index arrays, while reading very
    wide gaps wastes I/O.  A modest gap threshold is a good compromise for the
    top-level one-dimensional catalog fields used here.
    """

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


def read_rows_by_index(ds: h5py.Dataset, indices: np.ndarray) -> np.ndarray:
    if indices.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    if indices.size == 1 or np.all(indices[1:] >= indices[:-1]):
        return read_sorted_rows_by_runs(ds, indices)
    order = np.argsort(indices)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return read_sorted_rows_by_runs(ds, indices[order])[inv]


def choose_halo_chunk(
    offset_ds: h5py.Dataset,
    start: int,
    n_halo: int,
    chunk_halos: int,
    max_star_rows: int,
) -> tuple[int, np.ndarray]:
    stop = min(n_halo, start + chunk_halos)
    offsets = np.asarray(offset_ds[start : stop + 1], dtype=np.int64)
    span = int(offsets[-1] - offsets[0])
    if span <= max_star_rows or stop == start + 1:
        return stop, offsets

    target = int(offsets[0] + max_star_rows)
    local_stop = int(np.searchsorted(offsets, target, side="right") - 1)
    local_stop = max(1, local_stop)
    stop = start + local_stop
    return stop, offsets[: local_stop + 1]


def compute_source_metrics(
    ndot_star: np.ndarray,
    offsets: np.ndarray,
    age_star_raw: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    counts = np.diff(offsets).astype(np.int64, copy=False)
    n_halo = counts.size
    nsrc = counts.astype(np.float64)
    sumw = np.zeros(n_halo, dtype=np.float64)
    sumw2 = np.zeros(n_halo, dtype=np.float64)
    maxw = np.zeros(n_halo, dtype=np.float64)
    age_myr = np.full(n_halo, np.nan, dtype=np.float64)

    if n_halo == 0:
        return {
            "nsrc": nsrc,
            "sumw": sumw,
            "sumw2": sumw2,
            "maxw": maxw,
            "neff": np.full(0, np.nan, dtype=np.float64),
            "top1": np.full(0, np.nan, dtype=np.float64),
            "age_myr": age_myr,
        }

    w = np.asarray(ndot_star, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    nonzero = counts > 0
    if np.any(nonzero):
        flat0 = int(offsets[0])
        starts = (offsets[:-1][nonzero] - flat0).astype(np.int64, copy=False)
        rows = np.flatnonzero(nonzero)
        sumw[rows] = np.add.reduceat(w, starts)
        sumw2[rows] = np.add.reduceat(w * w, starts)
        maxw[rows] = np.maximum.reduceat(w, starts)

        if age_star_raw is not None:
            age = age_to_myr(age_star_raw)
            age_ok = np.isfinite(age) & (age >= 0.0)
            w_age = np.where(age_ok, w, 0.0)
            age_denom = np.add.reduceat(w_age, starts)
            age_num = np.add.reduceat(w_age * np.where(age_ok, age, 0.0), starts)
            good_age = age_denom > 0.0
            age_rows = rows[good_age]
            age_myr[age_rows] = age_num[good_age] / age_denom[good_age]

    neff = np.full(n_halo, np.nan, dtype=np.float64)
    top1 = np.full(n_halo, np.nan, dtype=np.float64)
    good = (sumw > 0.0) & (sumw2 > 0.0)
    neff[good] = sumw[good] * sumw[good] / sumw2[good]
    top1[good] = maxw[good] / sumw[good]
    return {
        "nsrc": nsrc,
        "sumw": sumw,
        "sumw2": sumw2,
        "maxw": maxw,
        "neff": neff,
        "top1": top1,
        "age_myr": age_myr,
    }


def read_age_slice_or_nan(age_ds: h5py.Dataset, flat0: int, flat1: int) -> tuple[np.ndarray, int]:
    n = int(flat1 - flat0)
    if n <= 0:
        return np.empty(0, dtype=np.float64), 0
    age = np.full(n, np.nan, dtype=np.float64)
    available = int(age_ds.shape[0])
    if flat0 < available:
        hi = min(flat1, available)
        part = np.asarray(age_ds[flat0:hi], dtype=np.float64)
        age[: part.size] = part
    missing = int(np.count_nonzero(~np.isfinite(age)))
    return age, missing


def add_metric_histograms(
    hist_unweighted: dict[str, dict[str, np.ndarray]],
    hist_weighted: dict[str, dict[str, np.ndarray]],
    x_values: dict[str, np.ndarray],
    metric_values: dict[str, np.ndarray],
    weights: np.ndarray,
    base_valid: np.ndarray,
) -> None:
    for xaxis, xval in x_values.items():
        x_edges = XAXIS_INFO[xaxis]["edges"]
        nx = len(x_edges) - 1
        x_ok = base_valid & np.isfinite(xval) & (xval >= x_edges[0]) & (xval < x_edges[-1])
        if not np.any(x_ok):
            continue
        x_index = np.searchsorted(x_edges, xval[x_ok], side="right") - 1
        x_index = x_index.astype(np.int64, copy=False)
        x_weights = weights[x_ok]
        for metric, yval in metric_values.items():
            y_edges = Y_EDGES[metric]
            ny = len(y_edges) - 1
            y_subset = yval[x_ok]
            ok = np.isfinite(y_subset) & (y_subset >= y_edges[0]) & (y_subset < y_edges[-1])
            if not np.any(ok):
                continue
            y_index = np.searchsorted(y_edges, y_subset[ok], side="right") - 1
            flat_index = x_index[ok] * ny + y_index.astype(np.int64, copy=False)
            shape = hist_unweighted[xaxis][metric].shape
            hist_unweighted[xaxis][metric] += np.bincount(
                flat_index, minlength=nx * ny
            ).reshape(shape)
            hist_weighted[xaxis][metric] += np.bincount(
                flat_index, weights=x_weights[ok], minlength=nx * ny
            ).reshape(shape)


def hist_quantiles(hist: np.ndarray, edges: np.ndarray, quantiles: Iterable[float]) -> np.ndarray:
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = np.full((hist.shape[0], len(tuple(quantiles))), np.nan, dtype=np.float64)
    quantile_values = tuple(float(q) for q in quantiles)
    for i, row in enumerate(hist):
        total = float(np.sum(row, dtype=np.float64))
        if total <= 0.0:
            continue
        cdf = np.cumsum(row, dtype=np.float64)
        for j, q in enumerate(quantile_values):
            target = np.clip(q, 0.0, 1.0) * total
            idx = int(np.searchsorted(cdf, target, side="left"))
            idx = min(max(idx, 0), centers.size - 1)
            out[i, j] = centers[idx]
    return out


def metric_centers(metric: str) -> np.ndarray:
    return 0.5 * (Y_EDGES[metric][:-1] + Y_EDGES[metric][1:])


def metric_to_plot_values(metric: str, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if metric in {"log_nsrc", "log_neff_src"}:
        return np.where(np.isfinite(values), 10.0**values, np.nan)
    return values


def mean_from_hist(metric: str, hist: np.ndarray) -> np.ndarray:
    centers = metric_centers(metric)
    if metric in {"log_nsrc", "log_neff_src"}:
        centers = 10.0**centers
    denom = np.sum(hist, axis=1, dtype=np.float64)
    numer = np.sum(hist * centers[None, :], axis=1, dtype=np.float64)
    return np.divide(numer, denom, out=np.full_like(denom, np.nan, dtype=np.float64), where=denom > 0.0)


def xaxis_to_plot_values(xaxis: str, centers: np.ndarray) -> np.ndarray:
    if xaxis in {"mass", "ndot"}:
        return 10.0 ** np.asarray(centers, dtype=np.float64)
    return np.asarray(centers, dtype=np.float64)


def build_partial_age_for_snap121(
    final_gid: np.ndarray,
    final_ndot: np.ndarray,
    partial_dirs: tuple[Path, ...],
    max_star_rows: int,
) -> tuple[np.ndarray, dict[str, str | float | int]]:
    n_final = final_gid.size
    age_by_row = np.full(n_final, np.nan, dtype=np.float32)
    best_logdiff = np.full(n_final, np.inf, dtype=np.float32)

    provenance: dict[str, str | float | int] = {
        "partial_candidate_dirs": ";".join(str(path) for path in partial_dirs),
        "partial_dirs_used": "",
        "partial_files_total": 0,
        "partial_files_with_age": 0,
        "partial_overlap_rows": 0,
        "partial_rows_updated": 0,
        "partial_duplicate_candidates": 0,
        "partial_duplicate_replaced": 0,
        "partial_errors": "",
    }
    dirs_used: list[str] = []
    errors: list[str] = []

    print("  snap121 age: scanning partial source catalogs", flush=True)
    for directory in partial_dirs:
        directory = Path(directory)
        files = sorted(directory.glob("*.hdf5"))
        if not files:
            errors.append(f"{directory}: no hdf5 files")
            continue
        dir_seen_age = False
        dir_overlap = 0
        dir_updated = 0

        for file_index, file_path in enumerate(files, start=1):
            provenance["partial_files_total"] = int(provenance["partial_files_total"]) + 1
            if file_index == 1 or file_index % 250 == 0:
                print(
                    f"    {directory.name}: {file_index:,}/{len(files):,} files",
                    flush=True,
                )
            try:
                with h5py.File(file_path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
                    if (
                        "gid" not in handle
                        or "Ndot_int" not in handle
                        or "stars/offset" not in handle
                        or "stars/Ndot_int" not in handle
                        or "stars/age_star" not in handle
                    ):
                        continue

                    dir_seen_age = True
                    provenance["partial_files_with_age"] = int(provenance["partial_files_with_age"]) + 1
                    gid = np.asarray(handle["gid"], dtype=np.int64)
                    if gid.size == 0:
                        continue
                    pos = np.searchsorted(final_gid, gid)
                    matched = (pos < n_final) & (final_gid[pos] == gid)
                    if not np.any(matched):
                        continue

                    offsets = np.asarray(handle["stars/offset"], dtype=np.int64)
                    flat0 = int(offsets[0])
                    flat1 = int(offsets[-1])
                    if flat1 - flat0 > max_star_rows:
                        # This path is rare for the partial catalogs, but keeps
                        # the memory contract explicit if a future file is huge.
                        raise MemoryError(
                            f"{file_path} has {flat1 - flat0:,} star rows; "
                            f"increase --max-star-rows above {max_star_rows:,}"
                        )
                    ndot_star = np.asarray(handle["stars/Ndot_int"][flat0:flat1], dtype=np.float64)
                    age_star = np.asarray(handle["stars/age_star"][flat0:flat1], dtype=np.float64)
                    metrics = compute_source_metrics(ndot_star, offsets, age_star)
                    partial_age = metrics["age_myr"]
                    partial_ndot = np.asarray(handle["Ndot_int"], dtype=np.float64)

                    local_rows = np.flatnonzero(matched)
                    final_rows = pos[matched].astype(np.int64, copy=False)
                    age = partial_age[local_rows]
                    ndot = partial_ndot[local_rows]
                    final = final_ndot[final_rows]
                    ok = (
                        np.isfinite(age)
                        & (age >= 0.0)
                        & np.isfinite(ndot)
                        & (ndot > 0.0)
                        & np.isfinite(final)
                        & (final > 0.0)
                    )
                    if not np.any(ok):
                        continue

                    local_rows = local_rows[ok]
                    final_rows = final_rows[ok]
                    age = age[ok]
                    logdiff = np.abs(np.log10(ndot[ok]) - np.log10(final[ok])).astype(np.float32)
                    already = np.isfinite(best_logdiff[final_rows])
                    provenance["partial_duplicate_candidates"] = (
                        int(provenance["partial_duplicate_candidates"]) + int(np.count_nonzero(already))
                    )
                    update = logdiff < best_logdiff[final_rows]
                    if np.any(update):
                        rows_update = final_rows[update]
                        replaced = np.isfinite(best_logdiff[rows_update])
                        provenance["partial_duplicate_replaced"] = (
                            int(provenance["partial_duplicate_replaced"]) + int(np.count_nonzero(replaced))
                        )
                        age_by_row[rows_update] = age[update].astype(np.float32)
                        best_logdiff[rows_update] = logdiff[update]
                        dir_updated += int(np.count_nonzero(update))
                    dir_overlap += int(np.count_nonzero(matched))
            except Exception as exc:  # keep production robust; provenance records details
                errors.append(f"{file_path}: {exc}")
                continue

        if dir_seen_age:
            dirs_used.append(str(directory))
        provenance[f"{directory.name}_files"] = len(files)
        provenance[f"{directory.name}_overlap_rows"] = dir_overlap
        provenance[f"{directory.name}_updated_rows"] = dir_updated
        provenance["partial_overlap_rows"] = int(provenance["partial_overlap_rows"]) + dir_overlap
        provenance["partial_rows_updated"] = int(provenance["partial_rows_updated"]) + dir_updated

    provenance["partial_dirs_used"] = ";".join(dirs_used)
    provenance["partial_errors"] = " | ".join(errors[:20])
    provenance["partial_error_count"] = len(errors)
    provenance["partial_age_rows_finite"] = int(np.count_nonzero(np.isfinite(age_by_row)))
    if np.any(np.isfinite(best_logdiff)):
        provenance["partial_best_logdiff_median"] = float(np.nanmedian(best_logdiff[np.isfinite(best_logdiff)]))
        provenance["partial_best_logdiff_max"] = float(np.nanmax(best_logdiff[np.isfinite(best_logdiff)]))
    else:
        provenance["partial_best_logdiff_median"] = np.nan
        provenance["partial_best_logdiff_max"] = np.nan
    return age_by_row, provenance


def initialize_histograms() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    hist_unweighted: dict[str, dict[str, np.ndarray]] = {}
    hist_weighted: dict[str, dict[str, np.ndarray]] = {}
    for xaxis, info in XAXIS_INFO.items():
        nx = len(info["edges"]) - 1
        hist_unweighted[xaxis] = {}
        hist_weighted[xaxis] = {}
        for metric in METRICS:
            ny = len(Y_EDGES[metric]) - 1
            hist_unweighted[xaxis][metric] = np.zeros((nx, ny), dtype=np.float64)
            hist_weighted[xaxis][metric] = np.zeros((nx, ny), dtype=np.float64)
    return hist_unweighted, hist_weighted


def finalize_histograms(
    hist_unweighted: dict[str, dict[str, np.ndarray]],
    hist_weighted: dict[str, dict[str, np.ndarray]],
    payload: dict[str, np.ndarray],
) -> None:
    for xaxis, info in XAXIS_INFO.items():
        payload[f"{xaxis}_edges"] = np.asarray(info["edges"], dtype=np.float64)
        payload[f"{xaxis}_centers"] = np.asarray(info["centers"], dtype=np.float64)
        for metric in METRICS:
            h_unw = hist_unweighted[xaxis][metric]
            h_w = hist_weighted[xaxis][metric]
            q = hist_quantiles(h_unw, Y_EDGES[metric], (0.16, 0.50, 0.84))
            wq = hist_quantiles(h_w, Y_EDGES[metric], (0.50,))
            prefix = f"{xaxis}_{metric}"
            payload[f"{prefix}_hist_unweighted"] = h_unw
            payload[f"{prefix}_hist_weighted"] = h_w
            payload[f"{prefix}_count"] = np.sum(h_unw, axis=1, dtype=np.float64)
            payload[f"{prefix}_weight_sum"] = np.sum(h_w, axis=1, dtype=np.float64)
            payload[f"{prefix}_p16"] = q[:, 0]
            payload[f"{prefix}_p50"] = q[:, 1]
            payload[f"{prefix}_p84"] = q[:, 2]
            payload[f"{prefix}_wmed"] = wq[:, 0]
            payload[f"{metric}_y_edges"] = np.asarray(Y_EDGES[metric], dtype=np.float64)


def build_cache_for_snapshot(
    snap: int,
    catalog_dir: Path,
    cache_dir: Path,
    partial_dirs: tuple[Path, ...],
    chunk_halos: int,
    max_star_rows: int,
    skip_partial_age: bool,
) -> dict[str, np.ndarray]:
    path = catalog_path(snap, catalog_dir)
    validate_catalog(path)
    cache_dir.mkdir(parents=True, exist_ok=True)

    hist_unweighted, hist_weighted = initialize_histograms()
    partial_provenance: dict[str, str | float | int] = {}

    print(f"[read] snap{snap:03d} {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        n_halo = int(handle["gid"].shape[0])
        z = float(handle.attrs.get("Redshift", np.nan))
        h = float(handle.attrs.get("HubbleParam", 0.6766))
        mass_unit = 1.0e10 / h
        outside_excluded = int(handle["outside_only/gid"].shape[0]) if "outside_only/gid" in handle else 0
        age_direct = "stars/age_star" in handle
        age_by_row: np.ndarray | None = None
        top_gid = np.asarray(handle["gid"][:], dtype=np.int64)
        m200_all = np.asarray(handle["M_200"][:], dtype=np.float64)
        ndot_all = np.asarray(handle["Ndot_int"][:], dtype=np.float64)
        source_gid_ds = handle["stars/gid"] if "stars/gid" in handle else None
        partial_age_skipped = False
        if not age_direct and snap == 121 and skip_partial_age:
            partial_age_skipped = True
            partial_provenance = {
                "age_note": "snap121 partial age scan skipped by --skip-partial-age",
            }
        elif not age_direct and snap == 121:
            age_by_row, partial_provenance = build_partial_age_for_snap121(
                final_gid=top_gid,
                final_ndot=ndot_all,
                partial_dirs=partial_dirs,
                max_star_rows=max_star_rows,
            )
        elif not age_direct:
            partial_provenance = {"age_note": "merged catalog has no stars/age_star and no partial fallback was used"}

        source_valid_count = 0
        age_valid_count = 0
        source_valid_ndot_sum = 0.0
        age_valid_ndot_sum = 0.0
        neff_low_violations = 0
        neff_high_violations = 0
        top1_violations = 0
        age_negative_violations = 0
        invalid_source_gid_count = 0
        direct_age_missing_star_rows = 0
        ndot_rel_max = 0.0
        ndot_rel_weighted_sum = 0.0
        ndot_rel_weight_sum = 0.0
        max_nsrc = 0

        offset_ds = handle["stars/offset"]
        star_ndot_ds = handle["stars/Ndot_int"]
        star_age_ds = handle["stars/age_star"] if age_direct else None

        start = 0
        next_report = 1_000_000
        while start < n_halo:
            stop, offsets = choose_halo_chunk(offset_ds, start, n_halo, chunk_halos, max_star_rows)
            if start >= next_report:
                print(f"  snap{snap:03d}: {start:,}/{n_halo:,} halos", flush=True)
                while next_report <= start:
                    next_report += 1_000_000

            flat0 = int(offsets[0])
            flat1 = int(offsets[-1])
            ndot_star = np.asarray(star_ndot_ds[flat0:flat1], dtype=np.float64)
            if star_age_ds is not None:
                age_star, missing_age_rows = read_age_slice_or_nan(star_age_ds, flat0, flat1)
                direct_age_missing_star_rows += missing_age_rows
                metrics = compute_source_metrics(ndot_star, offsets, age_star)
                age_myr = metrics["age_myr"]
            else:
                metrics = compute_source_metrics(ndot_star, offsets, None)
                age_myr = np.full(stop - start, np.nan, dtype=np.float64)

            if source_gid_ds is None:
                source_gid = top_gid[start:stop]
            else:
                source_gid = np.asarray(source_gid_ds[start:stop], dtype=np.int64)
            top_rows = np.searchsorted(top_gid, source_gid)
            in_range = top_rows < n_halo
            mapped = np.zeros(source_gid.size, dtype=bool)
            mapped[in_range] = top_gid[top_rows[in_range]] == source_gid[in_range]
            invalid_source_gid_count += int(np.count_nonzero(~mapped))

            m200 = np.full(stop - start, np.nan, dtype=np.float64)
            ndot_top = np.full(stop - start, np.nan, dtype=np.float64)
            if np.any(mapped):
                rows = top_rows[mapped].astype(np.int64, copy=False)
                m200[mapped] = m200_all[rows]
                ndot_top[mapped] = ndot_all[rows]
                if age_by_row is not None:
                    age_myr[mapped] = np.asarray(age_by_row[rows], dtype=np.float64)

            logm = np.full(stop - start, np.nan, dtype=np.float64)
            logndot = np.full(stop - start, np.nan, dtype=np.float64)
            ok_m = np.isfinite(m200) & (m200 > 0.0)
            ok_n = np.isfinite(ndot_top) & (ndot_top > 0.0)
            logm[ok_m] = np.log10(m200[ok_m] * mass_unit)
            logndot[ok_n] = np.log10(ndot_top[ok_n])

            nsrc = metrics["nsrc"]
            neff = metrics["neff"]
            top1 = metrics["top1"]
            sumw = metrics["sumw"]

            base_valid = (
                ok_m
                & ok_n
                & np.isfinite(nsrc)
                & (nsrc > 0.0)
                & np.isfinite(sumw)
                & (sumw > 0.0)
            )
            source_valid_count += int(np.count_nonzero(base_valid))
            source_valid_ndot_sum += float(np.sum(ndot_top[base_valid], dtype=np.float64))
            if np.any(base_valid):
                max_nsrc = max(max_nsrc, int(np.nanmax(nsrc[base_valid])))
                rel = np.abs(sumw[base_valid] - ndot_top[base_valid]) / np.maximum(
                    np.abs(ndot_top[base_valid]), 1.0e-300
                )
                if rel.size:
                    ndot_rel_max = max(ndot_rel_max, float(np.nanmax(rel)))
                    ndot_rel_weighted_sum += float(np.sum(rel * ndot_top[base_valid], dtype=np.float64))
                    ndot_rel_weight_sum += float(np.sum(ndot_top[base_valid], dtype=np.float64))

            neff_good = base_valid & np.isfinite(neff)
            neff_low_violations += int(np.count_nonzero(neff_good & (neff < 1.0 - 1.0e-6)))
            neff_high_violations += int(np.count_nonzero(neff_good & (neff > nsrc + 1.0e-5)))
            top1_good = base_valid & np.isfinite(top1)
            top1_violations += int(np.count_nonzero(top1_good & ((top1 < -1.0e-8) | (top1 > 1.0 + 1.0e-8))))
            age_negative_violations += int(np.count_nonzero(np.isfinite(age_myr) & (age_myr < 0.0)))

            age_ok = base_valid & np.isfinite(age_myr) & (age_myr >= 0.0)
            age_valid_count += int(np.count_nonzero(age_ok))
            age_valid_ndot_sum += float(np.sum(ndot_top[age_ok], dtype=np.float64))

            metric_values = {
                "log_nsrc": np.log10(np.where(nsrc > 0.0, nsrc, np.nan)),
                "log_neff_src": np.log10(np.where(neff > 0.0, neff, np.nan)),
                "top1_src_share": top1,
                "age_ndot_weighted_myr": age_myr,
            }
            x_values = {"mass": logm, "ndot": logndot}
            add_metric_histograms(
                hist_unweighted,
                hist_weighted,
                x_values=x_values,
                metric_values=metric_values,
                weights=ndot_top,
                base_valid=base_valid,
            )
            start = stop

        payload: dict[str, np.ndarray] = {
            "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
            "snap": np.asarray(snap, dtype=np.int32),
            "z": np.asarray(z, dtype=np.float64),
            "hubble_param": np.asarray(h, dtype=np.float64),
            "n_halo_top_level": np.asarray(n_halo, dtype=np.int64),
            "outside_only_excluded": np.asarray(outside_excluded, dtype=np.int64),
            "source_valid_count": np.asarray(source_valid_count, dtype=np.int64),
            "source_valid_ndot_sum": np.asarray(source_valid_ndot_sum, dtype=np.float64),
            "age_valid_count": np.asarray(age_valid_count, dtype=np.int64),
            "age_valid_ndot_sum": np.asarray(age_valid_ndot_sum, dtype=np.float64),
            "age_coverage_count_fraction": np.asarray(
                age_valid_count / max(source_valid_count, 1), dtype=np.float64
            ),
            "age_coverage_ndot_fraction": np.asarray(
                age_valid_ndot_sum / max(source_valid_ndot_sum, 1.0e-300), dtype=np.float64
            ),
            "age_direct_from_merged_catalog": np.asarray(age_direct, dtype=np.bool_),
            "partial_age_skipped": np.asarray(partial_age_skipped, dtype=np.bool_),
            "age_unit": np.asarray("Myr", dtype="U16"),
            "age_raw_conversion": np.asarray("Gyr_to_Myr_if_max_le_20", dtype="U64"),
            "ndot_source_sum_rel_max": np.asarray(ndot_rel_max, dtype=np.float64),
            "ndot_source_sum_rel_weighted_mean": np.asarray(
                ndot_rel_weighted_sum / max(ndot_rel_weight_sum, 1.0e-300), dtype=np.float64
            ),
            "neff_low_violations": np.asarray(neff_low_violations, dtype=np.int64),
            "neff_high_violations": np.asarray(neff_high_violations, dtype=np.int64),
            "top1_violations": np.asarray(top1_violations, dtype=np.int64),
            "age_negative_violations": np.asarray(age_negative_violations, dtype=np.int64),
            "invalid_source_gid_count": np.asarray(invalid_source_gid_count, dtype=np.int64),
            "direct_age_missing_star_rows": np.asarray(direct_age_missing_star_rows, dtype=np.int64),
            "max_nsrc": np.asarray(max_nsrc, dtype=np.int64),
            "metric_names": np.asarray(METRICS, dtype="U32"),
        }
        for key, value in partial_provenance.items():
            if isinstance(value, str):
                payload[f"partial_{key}"] = np.asarray(value, dtype=f"U{max(len(value), 1)}")
            elif isinstance(value, (bool, np.bool_)):
                payload[f"partial_{key}"] = np.asarray(bool(value), dtype=np.bool_)
            elif isinstance(value, (int, np.integer)):
                payload[f"partial_{key}"] = np.asarray(int(value), dtype=np.int64)
            elif isinstance(value, (float, np.floating)):
                payload[f"partial_{key}"] = np.asarray(float(value), dtype=np.float64)
            else:
                text = str(value)
                payload[f"partial_{key}"] = np.asarray(text, dtype=f"U{max(len(text), 1)}")

        finalize_histograms(hist_unweighted, hist_weighted, payload)

    out = cache_path(snap, cache_dir)
    np.savez_compressed(out, **payload)
    print(f"[write] {out}", flush=True)
    return payload


def load_or_build_cache(
    snap: int,
    catalog_dir: Path,
    cache_dir: Path,
    partial_dirs: tuple[Path, ...],
    chunk_halos: int,
    max_star_rows: int,
    skip_partial_age: bool,
    force: bool,
) -> dict[str, np.ndarray]:
    path = cache_path(snap, cache_dir)
    if not force and path.exists():
        with np.load(path, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        cached_version = int(np.asarray(payload.get("cache_version", -1)).item())
        if cached_version == CACHE_VERSION:
            cache_skipped = bool(np.asarray(payload.get("partial_age_skipped", False)).item())
            if snap == 121 and cache_skipped and not skip_partial_age:
                print(f"[rebuild] snap121 cache skipped partial age: {path}", flush=True)
            else:
                return payload
        else:
            print(f"[rebuild] cache version mismatch: {path}", flush=True)
    return build_cache_for_snapshot(
        snap=snap,
        catalog_dir=catalog_dir,
        cache_dir=cache_dir,
        partial_dirs=partial_dirs,
        chunk_halos=chunk_halos,
        max_star_rows=max_star_rows,
        skip_partial_age=skip_partial_age,
    )


def redshift_colormap(
    stats_by_snap: dict[int, dict[str, np.ndarray]],
) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float], np.ndarray]:
    z_by_snap = {
        int(snap): float(np.asarray(stats.get("z", np.nan)).item())
        for snap, stats in stats_by_snap.items()
        if np.isfinite(float(np.asarray(stats.get("z", np.nan)).item()))
    }
    if not z_by_snap:
        raise ValueError("No redshift values available for the selected snapshots.")
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS


def plot_xaxis(
    stats_by_snap: dict[int, dict[str, np.ndarray]],
    xaxis: str,
    out_dir: Path,
    min_count: int,
) -> Path:
    setup_style()
    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats_by_snap)
    info = XAXIS_INFO[xaxis]
    centers_log = info["centers"]
    centers = xaxis_to_plot_values(xaxis, centers_log)

    fig = plt.figure(figsize=(3.35, 7.45))
    gs = fig.add_gridspec(
        len(METRICS) + 1,
        1,
        height_ratios=[0.065, 1.0, 1.0, 1.0, 1.0],
        left=0.205,
        right=0.985,
        bottom=0.075,
        top=0.965,
        hspace=0.0,
    )
    cax = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[i + 1, 0]) for i in range(len(METRICS))]
    for ax in axes[:-1]:
        ax.sharex(axes[-1])

    for ax, metric in zip(axes, METRICS):
        ordered_snaps = sorted(stats_by_snap, key=lambda snap: z_by_snap.get(snap, np.inf), reverse=True)
        for snap in ordered_snaps:
            if metric == "age_ndot_weighted_myr" and int(snap) == 121:
                continue
            stats = stats_by_snap[snap]
            prefix = f"{xaxis}_{metric}"
            count = np.asarray(stats[f"{prefix}_count"], dtype=np.float64)
            p50 = np.asarray(stats[f"{prefix}_p50"], dtype=np.float64)
            mask = (count >= min_count) & np.isfinite(p50)
            if not np.any(mask):
                continue
            color = cmap(norm(z_by_snap[snap]))
            median = metric_to_plot_values(metric, p50)
            mean = mean_from_hist(metric, np.asarray(stats[f"{prefix}_hist_unweighted"], dtype=np.float64))
            ax.plot(centers[mask], median[mask], color=color, lw=1.45, ls="-", alpha=0.95)
            mean_mask = (count >= min_count) & np.isfinite(mean)
            ax.plot(centers[mean_mask], mean[mean_mask], color=color, lw=1.25, ls="--", alpha=0.92)

        ax.set_ylabel(METRIC_LABELS[metric])
        ax.grid(True, which="major", color="0.90", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        if metric in {"log_nsrc", "log_neff_src"}:
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        if metric == "top1_src_share":
            ax.set_ylim(0.0, 1.04)
        if metric == "age_ndot_weighted_myr":
            ax.set_ylim(bottom=0.0)

    axes[-1].set_xlabel(str(info["label"]))
    for ax in axes[:-1]:
        ax.tick_params(axis="x", which="both", labelbottom=False)
    axes[-1].tick_params(axis="x", which="both", labelbottom=True)
    style_handles = [
        Line2D([0], [0], color="0.15", lw=1.5, ls="-", label="median"),
        Line2D([0], [0], color="0.15", lw=1.3, ls="--", label="mean"),
    ]
    axes[2].legend(handles=style_handles, loc="upper right", handlelength=2.4, borderaxespad=0.35)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.set_label("Redshift", labelpad=2)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.tick_params(labelsize=6.0, length=3.0, width=0.7, pad=1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    text_fig_dir = ROOT / "text" / "fig"
    text_fig_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{info['filename']}.png"
    pdf = out_dir / f"{info['filename']}.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    shutil.copy2(png, text_fig_dir / png.name)
    shutil.copy2(pdf, text_fig_dir / pdf.name)
    plt.close(fig)
    print(f"[write] {png}", flush=True)
    print(f"[write] {pdf}", flush=True)
    return png


def write_summary(
    stats_by_snap: dict[int, dict[str, np.ndarray]],
    xaxes: tuple[str, ...],
    out_dir: Path,
    min_count: int,
    partial_dirs: tuple[Path, ...],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "source_term_concentration_summary.txt"
    lines: list[str] = []
    lines.append("Source-term concentration figures")
    lines.append(f"cache_version {CACHE_VERSION}")
    lines.append(f"min_count {min_count}")
    lines.append(f"xaxes {' '.join(xaxes)}")
    lines.append(f"partial_candidate_dirs {';'.join(str(path_) for path_ in partial_dirs)}")
    lines.append("")
    for snap, stats in stats_by_snap.items():
        z = float(np.asarray(stats.get("z", np.nan)).item())
        lines.append(f"snap {snap:03d} z {z:.6f}")
        for key in (
            "n_halo_top_level",
            "outside_only_excluded",
            "source_valid_count",
            "age_valid_count",
            "max_nsrc",
            "neff_low_violations",
            "neff_high_violations",
            "top1_violations",
            "age_negative_violations",
            "invalid_source_gid_count",
            "direct_age_missing_star_rows",
        ):
            lines.append(f"  {key} {np.asarray(stats.get(key, np.nan)).item()}")
        for key in (
            "source_valid_ndot_sum",
            "age_valid_ndot_sum",
            "age_coverage_count_fraction",
            "age_coverage_ndot_fraction",
            "ndot_source_sum_rel_max",
            "ndot_source_sum_rel_weighted_mean",
        ):
            lines.append(f"  {key} {float(np.asarray(stats.get(key, np.nan)).item()):.8e}")
        lines.append(f"  age_direct_from_merged_catalog {bool(np.asarray(stats.get('age_direct_from_merged_catalog', False)).item())}")
        lines.append(f"  partial_age_skipped {bool(np.asarray(stats.get('partial_age_skipped', False)).item())}")
        partial_keys = sorted(
            key
            for key in stats
            if key.startswith("partial_") and key not in {"partial_age_skipped", "partial_partial_age_skipped"}
        )
        for key in partial_keys:
            lines.append(f"  {key} {as_text(stats[key])}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")
    print(f"[write] {path}", flush=True)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS))
    parser.add_argument("--xaxes", nargs="+", choices=tuple(XAXIS_INFO), default=["mass", "ndot"])
    parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--partial-dirs", nargs="*", type=Path, default=list(DEFAULT_PARTIAL_DIRS))
    parser.add_argument("--min-count", type=int, default=MIN_COUNT_DEFAULT)
    parser.add_argument("--chunk-halos", type=int, default=CHUNK_HALOS_DEFAULT)
    parser.add_argument("--max-star-rows", type=int, default=MAX_STAR_ROWS_DEFAULT)
    parser.add_argument(
        "--skip-partial-age",
        action="store_true",
        help="For snap121, skip the slow partial-catalog age fallback and mark age coverage as zero.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats_by_snap: dict[int, dict[str, np.ndarray]] = {}
    partial_dirs = tuple(Path(path) for path in args.partial_dirs)
    for snap in args.snaps:
        stats_by_snap[int(snap)] = load_or_build_cache(
            snap=int(snap),
            catalog_dir=Path(args.catalog_dir),
            cache_dir=Path(args.cache_dir),
            partial_dirs=partial_dirs,
            chunk_halos=int(args.chunk_halos),
            max_star_rows=int(args.max_star_rows),
            skip_partial_age=bool(args.skip_partial_age),
            force=bool(args.force),
        )

    for xaxis in args.xaxes:
        plot_xaxis(
            stats_by_snap=stats_by_snap,
            xaxis=xaxis,
            out_dir=Path(args.out_dir),
            min_count=int(args.min_count),
        )

    write_summary(
        stats_by_snap=stats_by_snap,
        xaxes=tuple(args.xaxes),
        out_dir=Path(args.out_dir),
        min_count=int(args.min_count),
        partial_dirs=partial_dirs,
    )


if __name__ == "__main__":
    main()
