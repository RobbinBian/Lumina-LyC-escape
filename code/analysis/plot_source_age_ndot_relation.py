#!/usr/bin/env python3
"""Source-level LyC luminosity versus stellar age diagnostics.

This figure uses the per-source arrays in the merged LyC catalogs, rather than
halo-level summaries, to test whether the intrinsic LyC source term fades
rapidly with stellar age.  The implementation keeps only compact histograms in
memory, so it can stream the very large late-time catalogs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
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
CACHE_VERSION = 1

AGE_EDGES_MYR = np.arange(0.0, 80.0 + 0.5 + 1.0e-9, 0.5)
AGE_CENTERS_MYR = 0.5 * (AGE_EDGES_MYR[:-1] + AGE_EDGES_MYR[1:])
LOGNDOT_EDGES = np.arange(38.0, 55.0 + 0.05 + 1.0e-9, 0.05)
LOGNDOT_CENTERS = 0.5 * (LOGNDOT_EDGES[:-1] + LOGNDOT_EDGES[1:])
LOGSPEC_EDGES = np.arange(30.0, 50.0 + 0.05 + 1.0e-9, 0.05)
LOGSPEC_CENTERS = 0.5 * (LOGSPEC_EDGES[:-1] + LOGSPEC_EDGES[1:])
LOGMINIT_EDGES = np.arange(-6.0, 12.0 + 0.02 + 1.0e-9, 0.02)
LOGMINIT_CENTERS = 0.5 * (LOGMINIT_EDGES[:-1] + LOGMINIT_EDGES[1:])

MASS_BIN_NAMES = ("low", "mid", "high")
MASS_BIN_COLORS = ("#0b5d6b", "#bb8a1d", "#a23a2f")
MASS_BIN_LABELS = (
    r"low $m_{\rm init}$",
    r"mid $m_{\rm init}$",
    r"high $m_{\rm init}$",
)
AGE_WINDOWS_MYR = ((0.0, 3.0), (3.0, 10.0), (10.0, 30.0))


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


def snapshot_cache_path(snap: int, cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / f"source_age_ndot_relation_snap{snap:03d}.npz"


def massbin_cache_path(cache_dir: Path = CACHE_DIR) -> Path:
    return cache_dir / "source_age_ndot_relation_massbins.npz"


def as_scalar_bool(value: np.ndarray | bool) -> bool:
    return bool(np.asarray(value).item())


def as_scalar_float(value: np.ndarray | float, default: float = np.nan) -> float:
    try:
        return float(np.asarray(value).item())
    except Exception:
        return default


def as_scalar_int(value: np.ndarray | int, default: int = 0) -> int:
    try:
        return int(np.asarray(value).item())
    except Exception:
        return default


def as_text(value: np.ndarray | str) -> str:
    arr = np.asarray(value)
    if arr.shape == ():
        return str(arr.item())
    return str(arr.tolist())


def hist_quantiles(hist: np.ndarray, edges: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = np.full((hist.shape[0], len(quantiles)), np.nan, dtype=np.float64)
    for i, row in enumerate(hist):
        total = float(np.sum(row, dtype=np.float64))
        if total <= 0.0:
            continue
        cdf = np.cumsum(row, dtype=np.float64)
        for j, q in enumerate(quantiles):
            target = np.clip(q, 0.0, 1.0) * total
            idx = int(np.searchsorted(cdf, target, side="left"))
            idx = min(max(idx, 0), centers.size - 1)
            out[i, j] = centers[idx]
    return out


def hist_quantile_1d(hist: np.ndarray, edges: np.ndarray, quantile: float = 0.5) -> float:
    total = float(np.sum(hist, dtype=np.float64))
    if total <= 0.0:
        return np.nan
    centers = 0.5 * (edges[:-1] + edges[1:])
    cdf = np.cumsum(hist, dtype=np.float64)
    target = np.clip(float(quantile), 0.0, 1.0) * total
    idx = int(np.searchsorted(cdf, target, side="left"))
    idx = min(max(idx, 0), centers.size - 1)
    return float(centers[idx])


def histogram_2d_age_value(
    hist: np.ndarray,
    age_myr: np.ndarray,
    values: np.ndarray,
    value_edges: np.ndarray,
) -> int:
    ok = (
        np.isfinite(age_myr)
        & np.isfinite(values)
        & (age_myr >= AGE_EDGES_MYR[0])
        & (age_myr < AGE_EDGES_MYR[-1])
        & (values >= value_edges[0])
        & (values < value_edges[-1])
    )
    if not np.any(ok):
        return 0
    age_idx = np.searchsorted(AGE_EDGES_MYR, age_myr[ok], side="right") - 1
    val_idx = np.searchsorted(value_edges, values[ok], side="right") - 1
    ny = len(value_edges) - 1
    flat_idx = age_idx.astype(np.int64, copy=False) * ny + val_idx.astype(np.int64, copy=False)
    hist += np.bincount(flat_idx, minlength=hist.size).reshape(hist.shape)
    return int(np.count_nonzero(ok))


def add_logminit_hist(hist: np.ndarray, log_minit: np.ndarray) -> int:
    ok = np.isfinite(log_minit) & (log_minit >= LOGMINIT_EDGES[0]) & (log_minit < LOGMINIT_EDGES[-1])
    if not np.any(ok):
        return 0
    idx = np.searchsorted(LOGMINIT_EDGES, log_minit[ok], side="right") - 1
    hist += np.bincount(idx.astype(np.int64, copy=False), minlength=hist.size)
    return int(np.count_nonzero(ok))


def finalize_age_histograms(prefix: str, hist: np.ndarray, value_edges: np.ndarray, payload: dict[str, np.ndarray]) -> None:
    q = hist_quantiles(hist, value_edges, (0.16, 0.50, 0.84))
    payload[f"{prefix}_hist"] = hist
    payload[f"{prefix}_count_by_age"] = np.sum(hist, axis=1, dtype=np.float64)
    payload[f"{prefix}_p16"] = q[:, 0]
    payload[f"{prefix}_p50"] = q[:, 1]
    payload[f"{prefix}_p84"] = q[:, 2]


def window_medians_from_hist(hist: np.ndarray, value_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.full(len(AGE_WINDOWS_MYR), np.nan, dtype=np.float64)
    count = np.zeros(len(AGE_WINDOWS_MYR), dtype=np.float64)
    for i, (lo, hi) in enumerate(AGE_WINDOWS_MYR):
        use = (AGE_CENTERS_MYR >= lo) & (AGE_CENTERS_MYR < hi)
        row = np.sum(hist[use], axis=0, dtype=np.float64)
        count[i] = float(np.sum(row, dtype=np.float64))
        med[i] = hist_quantile_1d(row, value_edges, 0.5)
    return med, count


def make_skip_payload(snap: int, path: Path, reason: str, z: float = np.nan) -> dict[str, np.ndarray]:
    return {
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "catalog_path": np.asarray(str(path), dtype=f"U{max(len(str(path)), 1)}"),
        "skipped": np.asarray(True, dtype=np.bool_),
        "skip_reason": np.asarray(reason, dtype=f"U{max(len(reason), 1)}"),
        "age_edges_myr": AGE_EDGES_MYR,
        "age_centers_myr": AGE_CENTERS_MYR,
        "logndot_edges": LOGNDOT_EDGES,
        "logspec_edges": LOGSPEC_EDGES,
        "logminit_edges": LOGMINIT_EDGES,
    }


def finish_snapshot_payload(
    payload: dict[str, np.ndarray],
    hist_logndot: np.ndarray,
    hist_logspec: np.ndarray,
) -> dict[str, np.ndarray]:
    finalize_age_histograms("logndot", hist_logndot, LOGNDOT_EDGES, payload)
    finalize_age_histograms("logspec", hist_logspec, LOGSPEC_EDGES, payload)
    logspec_window_median, logspec_window_count = window_medians_from_hist(hist_logspec, LOGSPEC_EDGES)
    logndot_window_median, logndot_window_count = window_medians_from_hist(hist_logndot, LOGNDOT_EDGES)
    payload["logspec_window_median"] = logspec_window_median
    payload["logspec_window_count"] = logspec_window_count
    payload["logndot_window_median"] = logndot_window_median
    payload["logndot_window_count"] = logndot_window_count
    payload["logspec_decline_3_10_minus_0_3"] = np.asarray(
        logspec_window_median[1] - logspec_window_median[0], dtype=np.float64
    )
    payload["logspec_decline_10_30_minus_0_3"] = np.asarray(
        logspec_window_median[2] - logspec_window_median[0], dtype=np.float64
    )
    payload["age_edges_myr"] = AGE_EDGES_MYR
    payload["age_centers_myr"] = AGE_CENTERS_MYR
    payload["logndot_edges"] = LOGNDOT_EDGES
    payload["logndot_centers"] = LOGNDOT_CENTERS
    payload["logspec_edges"] = LOGSPEC_EDGES
    payload["logspec_centers"] = LOGSPEC_CENTERS
    payload["logminit_edges"] = LOGMINIT_EDGES
    payload["logminit_centers"] = LOGMINIT_CENTERS
    return payload


def build_snapshot_cache(
    snap: int,
    catalog_dir: Path,
    cache_dir: Path,
    chunk_size: int,
    progress_every: int,
) -> dict[str, np.ndarray]:
    path = catalog_path(snap, catalog_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = snapshot_cache_path(snap, cache_dir)
    if not path.exists():
        payload = make_skip_payload(snap, path, "catalog_missing")
        np.savez_compressed(out, **payload)
        print(f"[skip] snap{snap:03d}: catalog_missing", flush=True)
        return payload

    hist_logndot = np.zeros((len(AGE_EDGES_MYR) - 1, len(LOGNDOT_EDGES) - 1), dtype=np.float64)
    hist_logspec = np.zeros((len(AGE_EDGES_MYR) - 1, len(LOGSPEC_EDGES) - 1), dtype=np.float64)
    logminit_hist = np.zeros(len(LOGMINIT_EDGES) - 1, dtype=np.float64)

    print(f"[read] snap{snap:03d} {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        z = float(handle.attrs.get("Redshift", np.nan))
        missing = [key for key in ("stars/Ndot_int", "stars/age_star", "stars/m_init_star") if key not in handle]
        if missing:
            reason = "missing_required_datasets:" + ",".join(missing)
            payload = make_skip_payload(snap, path, reason, z)
            np.savez_compressed(out, **payload)
            print(f"[skip] snap{snap:03d}: {reason}", flush=True)
            return payload

        ndot_ds = handle["stars/Ndot_int"]
        age_ds = handle["stars/age_star"]
        minit_ds = handle["stars/m_init_star"]
        n_ndot = int(ndot_ds.shape[0])
        n_age = int(age_ds.shape[0])
        n_minit = int(minit_ds.shape[0])
        n_common = min(n_ndot, n_age, n_minit)

        valid_count = 0
        finite_age_count = 0
        finite_minit_count = 0
        finite_ndot_count = 0
        logndot_hist_count = 0
        logspec_hist_count = 0
        logminit_hist_count = 0
        age_in_range_count = 0
        logndot_value_in_range_count = 0
        logspec_value_in_range_count = 0

        next_report = max(int(progress_every), int(chunk_size))
        for start in range(0, n_common, chunk_size):
            stop = min(start + chunk_size, n_common)
            ndot = np.asarray(ndot_ds[start:stop], dtype=np.float64)
            age_raw = np.asarray(age_ds[start:stop], dtype=np.float64)
            minit = np.asarray(minit_ds[start:stop], dtype=np.float64)
            age_myr = age_raw * 1000.0

            finite_age = np.isfinite(age_myr) & (age_myr >= 0.0)
            finite_ndot = np.isfinite(ndot) & (ndot > 0.0)
            finite_minit = np.isfinite(minit) & (minit > 0.0)
            finite_age_count += int(np.count_nonzero(finite_age))
            finite_ndot_count += int(np.count_nonzero(finite_ndot))
            finite_minit_count += int(np.count_nonzero(finite_minit))

            valid = finite_age & finite_ndot & finite_minit
            if not np.any(valid):
                continue

            valid_count += int(np.count_nonzero(valid))
            age = age_myr[valid]
            log_ndot = np.log10(ndot[valid])
            log_minit = np.log10(minit[valid])
            log_spec = log_ndot - log_minit

            age_in_range_count += int(np.count_nonzero((age >= AGE_EDGES_MYR[0]) & (age < AGE_EDGES_MYR[-1])))
            logndot_value_in_range_count += int(
                np.count_nonzero((log_ndot >= LOGNDOT_EDGES[0]) & (log_ndot < LOGNDOT_EDGES[-1]))
            )
            logspec_value_in_range_count += int(
                np.count_nonzero((log_spec >= LOGSPEC_EDGES[0]) & (log_spec < LOGSPEC_EDGES[-1]))
            )
            logndot_hist_count += histogram_2d_age_value(hist_logndot, age, log_ndot, LOGNDOT_EDGES)
            logspec_hist_count += histogram_2d_age_value(hist_logspec, age, log_spec, LOGSPEC_EDGES)
            logminit_hist_count += add_logminit_hist(logminit_hist, log_minit)
            if stop >= next_report or stop == n_common:
                print(
                    f"  snap{snap:03d}: {stop:,}/{n_common:,} sources "
                    f"valid={valid_count:,}",
                    flush=True,
                )
                while next_report <= stop:
                    next_report += max(int(progress_every), int(chunk_size))

    payload: dict[str, np.ndarray] = {
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "catalog_path": np.asarray(str(path), dtype=f"U{max(len(str(path)), 1)}"),
        "skipped": np.asarray(False, dtype=np.bool_),
        "skip_reason": np.asarray("", dtype="U1"),
        "age_raw_assumption": np.asarray("Gyr", dtype="U8"),
        "age_unit": np.asarray("Myr", dtype="U8"),
        "m_init_unit_assumption": np.asarray("Msun", dtype="U8"),
        "n_ndot_rows": np.asarray(n_ndot, dtype=np.int64),
        "n_age_rows": np.asarray(n_age, dtype=np.int64),
        "n_minit_rows": np.asarray(n_minit, dtype=np.int64),
        "n_common_rows": np.asarray(n_common, dtype=np.int64),
        "missing_age_rows": np.asarray(max(n_ndot - n_age, 0), dtype=np.int64),
        "missing_minit_rows": np.asarray(max(n_ndot - n_minit, 0), dtype=np.int64),
        "discarded_extra_ndot_rows": np.asarray(max(n_ndot - n_common, 0), dtype=np.int64),
        "discarded_extra_age_rows": np.asarray(max(n_age - n_common, 0), dtype=np.int64),
        "discarded_extra_minit_rows": np.asarray(max(n_minit - n_common, 0), dtype=np.int64),
        "finite_age_count": np.asarray(finite_age_count, dtype=np.int64),
        "finite_ndot_count": np.asarray(finite_ndot_count, dtype=np.int64),
        "finite_minit_count": np.asarray(finite_minit_count, dtype=np.int64),
        "valid_source_count": np.asarray(valid_count, dtype=np.int64),
        "age_coverage_fraction": np.asarray(finite_age_count / max(n_common, 1), dtype=np.float64),
        "m_init_coverage_fraction": np.asarray(finite_minit_count / max(n_common, 1), dtype=np.float64),
        "ndot_coverage_fraction": np.asarray(finite_ndot_count / max(n_common, 1), dtype=np.float64),
        "age_in_range_count": np.asarray(age_in_range_count, dtype=np.int64),
        "logndot_value_in_range_count": np.asarray(logndot_value_in_range_count, dtype=np.int64),
        "logspec_value_in_range_count": np.asarray(logspec_value_in_range_count, dtype=np.int64),
        "logndot_hist_count": np.asarray(logndot_hist_count, dtype=np.int64),
        "logspec_hist_count": np.asarray(logspec_hist_count, dtype=np.int64),
        "logminit_hist_count": np.asarray(logminit_hist_count, dtype=np.int64),
        "clipped_fraction_logndot": np.asarray(
            1.0 - logndot_hist_count / max(valid_count, 1), dtype=np.float64
        ),
        "clipped_fraction_logspec": np.asarray(
            1.0 - logspec_hist_count / max(valid_count, 1), dtype=np.float64
        ),
        "logminit_hist": logminit_hist,
    }
    payload = finish_snapshot_payload(payload, hist_logndot, hist_logspec)
    np.savez_compressed(out, **payload)
    print(f"[write] {out}", flush=True)
    return payload


def load_or_build_snapshot_cache(
    snap: int,
    catalog_dir: Path,
    cache_dir: Path,
    chunk_size: int,
    progress_every: int,
    force: bool,
) -> dict[str, np.ndarray]:
    path = snapshot_cache_path(snap, cache_dir)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        if as_scalar_int(payload.get("cache_version", -1), -1) == CACHE_VERSION:
            return payload
        print(f"[rebuild] cache version mismatch: {path}", flush=True)
    return build_snapshot_cache(snap, catalog_dir, cache_dir, chunk_size, progress_every)


def selected_valid_snapshots(stats_by_snap: dict[int, dict[str, np.ndarray]]) -> tuple[int, ...]:
    return tuple(
        snap
        for snap, stats in stats_by_snap.items()
        if not as_scalar_bool(stats.get("skipped", True)) and as_scalar_int(stats.get("valid_source_count", 0)) > 0
    )


def global_minit_thresholds(stats_by_snap: dict[int, dict[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    hist = np.zeros(len(LOGMINIT_EDGES) - 1, dtype=np.float64)
    for stats in stats_by_snap.values():
        if as_scalar_bool(stats.get("skipped", True)):
            continue
        if "logminit_hist" in stats:
            hist += np.asarray(stats["logminit_hist"], dtype=np.float64)
    q33 = hist_quantile_1d(hist, LOGMINIT_EDGES, 1.0 / 3.0)
    q67 = hist_quantile_1d(hist, LOGMINIT_EDGES, 2.0 / 3.0)
    return np.asarray([q33, q67], dtype=np.float64), hist


def load_massbin_cache(path: Path, snaps: tuple[int, ...], thresholds: np.ndarray) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if as_scalar_int(payload.get("cache_version", -1), -1) != CACHE_VERSION:
        return None
    cached_snaps = tuple(int(x) for x in np.asarray(payload.get("selected_snaps", []), dtype=np.int64))
    if cached_snaps != snaps:
        return None
    cached_thresholds = np.asarray(payload.get("logminit_tercile_thresholds", []), dtype=np.float64)
    if cached_thresholds.shape != thresholds.shape or not np.allclose(cached_thresholds, thresholds, rtol=0.0, atol=0.011):
        return None
    return payload


def build_massbin_cache(
    snaps: tuple[int, ...],
    thresholds: np.ndarray,
    catalog_dir: Path,
    cache_dir: Path,
    chunk_size: int,
    progress_every: int,
) -> dict[str, np.ndarray]:
    hist_logndot = np.zeros((3, len(AGE_EDGES_MYR) - 1, len(LOGNDOT_EDGES) - 1), dtype=np.float64)
    hist_logspec = np.zeros((3, len(AGE_EDGES_MYR) - 1, len(LOGSPEC_EDGES) - 1), dtype=np.float64)
    valid_count = np.zeros(3, dtype=np.int64)
    logndot_hist_count = np.zeros(3, dtype=np.int64)
    logspec_hist_count = np.zeros(3, dtype=np.int64)

    q33, q67 = float(thresholds[0]), float(thresholds[1])
    print(
        f"[massbins] log10(m_init/Msun) terciles: {q33:.3f}, {q67:.3f}",
        flush=True,
    )
    for snap in snaps:
        path = catalog_path(snap, catalog_dir)
        print(f"[massbins] snap{snap:03d}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            ndot_ds = handle["stars/Ndot_int"]
            age_ds = handle["stars/age_star"]
            minit_ds = handle["stars/m_init_star"]
            n_common = min(int(ndot_ds.shape[0]), int(age_ds.shape[0]), int(minit_ds.shape[0]))
            next_report = max(int(progress_every), int(chunk_size))
            for start in range(0, n_common, chunk_size):
                stop = min(start + chunk_size, n_common)
                ndot = np.asarray(ndot_ds[start:stop], dtype=np.float64)
                age_myr = np.asarray(age_ds[start:stop], dtype=np.float64) * 1000.0
                minit = np.asarray(minit_ds[start:stop], dtype=np.float64)
                valid = (
                    np.isfinite(age_myr)
                    & (age_myr >= 0.0)
                    & np.isfinite(ndot)
                    & (ndot > 0.0)
                    & np.isfinite(minit)
                    & (minit > 0.0)
                )
                if not np.any(valid):
                    continue
                age = age_myr[valid]
                log_ndot = np.log10(ndot[valid])
                log_minit = np.log10(minit[valid])
                log_spec = log_ndot - log_minit
                masks = (
                    log_minit < q33,
                    (log_minit >= q33) & (log_minit < q67),
                    log_minit >= q67,
                )
                for i, mask in enumerate(masks):
                    if not np.any(mask):
                        continue
                    valid_count[i] += int(np.count_nonzero(mask))
                    logndot_hist_count[i] += histogram_2d_age_value(
                        hist_logndot[i], age[mask], log_ndot[mask], LOGNDOT_EDGES
                    )
                    logspec_hist_count[i] += histogram_2d_age_value(
                        hist_logspec[i], age[mask], log_spec[mask], LOGSPEC_EDGES
                    )
                if stop >= next_report or stop == n_common:
                    print(
                        f"  massbins snap{snap:03d}: {stop:,}/{n_common:,} sources",
                        flush=True,
                    )
                    while next_report <= stop:
                        next_report += max(int(progress_every), int(chunk_size))

    payload: dict[str, np.ndarray] = {
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
        "selected_snaps": np.asarray(snaps, dtype=np.int32),
        "logminit_tercile_thresholds": thresholds.astype(np.float64),
        "age_edges_myr": AGE_EDGES_MYR,
        "age_centers_myr": AGE_CENTERS_MYR,
        "logndot_edges": LOGNDOT_EDGES,
        "logspec_edges": LOGSPEC_EDGES,
        "massbin_names": np.asarray(MASS_BIN_NAMES, dtype="U8"),
        "massbin_valid_count": valid_count,
        "massbin_logndot_hist_count": logndot_hist_count,
        "massbin_logspec_hist_count": logspec_hist_count,
    }
    for i, name in enumerate(MASS_BIN_NAMES):
        finalize_age_histograms(f"{name}_logndot", hist_logndot[i], LOGNDOT_EDGES, payload)
        finalize_age_histograms(f"{name}_logspec", hist_logspec[i], LOGSPEC_EDGES, payload)
        med, count = window_medians_from_hist(hist_logspec[i], LOGSPEC_EDGES)
        payload[f"{name}_logspec_window_median"] = med
        payload[f"{name}_logspec_window_count"] = count
        payload[f"{name}_logspec_decline_3_10_minus_0_3"] = np.asarray(med[1] - med[0], dtype=np.float64)
        payload[f"{name}_logspec_decline_10_30_minus_0_3"] = np.asarray(med[2] - med[0], dtype=np.float64)

    out = massbin_cache_path(cache_dir)
    np.savez_compressed(out, **payload)
    print(f"[write] {out}", flush=True)
    return payload


def load_or_build_massbin_cache(
    stats_by_snap: dict[int, dict[str, np.ndarray]],
    catalog_dir: Path,
    cache_dir: Path,
    chunk_size: int,
    progress_every: int,
    force: bool,
) -> dict[str, np.ndarray]:
    snaps = selected_valid_snapshots(stats_by_snap)
    thresholds, _ = global_minit_thresholds(stats_by_snap)
    if len(snaps) == 0:
        raise ValueError("No valid snapshots are available for source-mass split.")
    if not np.all(np.isfinite(thresholds)):
        raise ValueError("Could not derive global source-mass terciles.")
    path = massbin_cache_path(cache_dir)
    if not force:
        payload = load_massbin_cache(path, snaps, thresholds)
        if payload is not None:
            return payload
    return build_massbin_cache(snaps, thresholds, catalog_dir, cache_dir, chunk_size, progress_every)


def plot_by_redshift(
    stats_by_snap: dict[int, dict[str, np.ndarray]],
    out_dir: Path,
    min_count: int,
) -> Path:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    valid_items = [
        (snap, stats)
        for snap, stats in stats_by_snap.items()
        if not as_scalar_bool(stats.get("skipped", True)) and np.isfinite(as_scalar_float(stats.get("z", np.nan)))
    ]
    if not valid_items:
        raise ValueError("No valid snapshot cache available for the redshift figure.")
    valid_items.sort(key=lambda item: as_scalar_float(item[1]["z"], np.nan), reverse=True)

    fig = plt.figure(figsize=(4.95, 4.25))
    gs = fig.add_gridspec(
        2,
        2,
        width_ratios=(1.0, 0.035),
        height_ratios=(1.0, 1.0),
        left=0.15,
        right=0.90,
        bottom=0.12,
        top=0.96,
        wspace=0.035,
        hspace=0.07,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    cax = fig.add_subplot(gs[:, 1])
    axes[0].sharex(axes[1])

    for snap, stats in valid_items:
        z = as_scalar_float(stats["z"], np.nan)
        color = cmap(norm(z))
        for ax, prefix in zip(axes, ("logndot", "logspec")):
            count = np.asarray(stats[f"{prefix}_count_by_age"], dtype=np.float64)
            p16 = np.asarray(stats[f"{prefix}_p16"], dtype=np.float64)
            p50 = np.asarray(stats[f"{prefix}_p50"], dtype=np.float64)
            p84 = np.asarray(stats[f"{prefix}_p84"], dtype=np.float64)
            mask = (count >= min_count) & np.isfinite(p50)
            if not np.any(mask):
                continue
            ax.fill_between(
                AGE_CENTERS_MYR[mask],
                p16[mask],
                p84[mask],
                color=color,
                alpha=0.11,
                linewidth=0.0,
            )
            ax.plot(AGE_CENTERS_MYR[mask], p50[mask], color=color, lw=1.25)

    for ax in axes:
        for xpos in (3.0, 10.0):
            ax.axvline(xpos, color="0.72", lw=0.65, ls=":", zorder=0)
        ax.set_xlim(0.0, 30.0)
        ax.grid(True, which="major", color="0.90", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[0].tick_params(labelbottom=False)
    axes[0].set_ylabel(r"median $\log_{10}(\dot N_i/{\rm s}^{-1})$")
    axes[1].set_ylabel(r"median $\log_{10}(\dot N_i/m_{\rm init,\star})$")
    axes[1].set_xlabel(r"source age [Myr]")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Redshift", labelpad=2)
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.tick_params(labelsize=6.0, length=3.0, width=0.7)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "fig_source_age_ndot_decline_by_redshift.png"
    pdf = out_dir / "fig_source_age_ndot_decline_by_redshift.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {png}", flush=True)
    print(f"[write] {pdf}", flush=True)
    return png


def massbin_label(index: int, thresholds: np.ndarray) -> str:
    q33, q67 = thresholds
    if index == 0:
        return rf"{MASS_BIN_LABELS[index]} $<10^{{{q33:.2f}}}$"
    if index == 1:
        return rf"{MASS_BIN_LABELS[index]} $10^{{{q33:.2f}}}$-$10^{{{q67:.2f}}}$"
    return rf"{MASS_BIN_LABELS[index]} $>10^{{{q67:.2f}}}$"


def plot_by_source_mass(
    massbin_stats: dict[str, np.ndarray],
    out_dir: Path,
    min_count: int,
) -> Path:
    setup_style()
    thresholds = np.asarray(massbin_stats["logminit_tercile_thresholds"], dtype=np.float64)
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(4.65, 4.15),
        sharex=True,
        gridspec_kw={"left": 0.15, "right": 0.96, "bottom": 0.12, "top": 0.96, "hspace": 0.07},
    )

    handles: list[Line2D] = []
    for i, name in enumerate(MASS_BIN_NAMES):
        color = MASS_BIN_COLORS[i]
        for ax, metric in zip(axes, ("logndot", "logspec")):
            prefix = f"{name}_{metric}"
            count = np.asarray(massbin_stats[f"{prefix}_count_by_age"], dtype=np.float64)
            p16 = np.asarray(massbin_stats[f"{prefix}_p16"], dtype=np.float64)
            p50 = np.asarray(massbin_stats[f"{prefix}_p50"], dtype=np.float64)
            p84 = np.asarray(massbin_stats[f"{prefix}_p84"], dtype=np.float64)
            mask = (count >= min_count) & np.isfinite(p50)
            if not np.any(mask):
                continue
            ax.fill_between(
                AGE_CENTERS_MYR[mask],
                p16[mask],
                p84[mask],
                color=color,
                alpha=0.12,
                linewidth=0.0,
            )
            ax.plot(AGE_CENTERS_MYR[mask], p50[mask], color=color, lw=1.35)
        handles.append(Line2D([], [], color=color, lw=1.35, label=massbin_label(i, thresholds)))

    for ax in axes:
        for xpos in (3.0, 10.0):
            ax.axvline(xpos, color="0.72", lw=0.65, ls=":", zorder=0)
        ax.set_xlim(0.0, 30.0)
        ax.grid(True, which="major", color="0.90", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[0].tick_params(labelbottom=False)
    axes[0].set_ylabel(r"median $\log_{10}(\dot N_i/{\rm s}^{-1})$")
    axes[1].set_ylabel(r"median $\log_{10}(\dot N_i/m_{\rm init,\star})$")
    axes[1].set_xlabel(r"source age [Myr]")
    axes[0].legend(handles=handles, loc="upper right", handlelength=1.65, borderaxespad=0.35)

    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "fig_source_age_ndot_decline_by_source_mass.png"
    pdf = out_dir / "fig_source_age_ndot_decline_by_source_mass.pdf"
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {png}", flush=True)
    print(f"[write] {pdf}", flush=True)
    return png


def write_summary(
    stats_by_snap: dict[int, dict[str, np.ndarray]],
    massbin_stats: dict[str, np.ndarray],
    out_dir: Path,
    min_count: int,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "source_age_ndot_relation_summary.txt"
    lines: list[str] = []
    lines.append("Source-level Ndot_i vs age_star relation")
    lines.append(f"cache_version {CACHE_VERSION}")
    lines.append(f"min_count {min_count}")
    lines.append("age_raw_assumption Gyr")
    lines.append("age_unit Myr")
    lines.append("m_init_unit_assumption Msun")
    lines.append("age_windows_myr 0-3 3-10 10-30")
    lines.append("")

    negative_decline_count = 0
    decline_eval_count = 0
    for snap in sorted(stats_by_snap):
        stats = stats_by_snap[snap]
        z = as_scalar_float(stats.get("z", np.nan), np.nan)
        skipped = as_scalar_bool(stats.get("skipped", True))
        lines.append(f"snap {snap:03d} z {z:.6f}")
        lines.append(f"  skipped {skipped}")
        if skipped:
            lines.append(f"  skip_reason {as_text(stats.get('skip_reason', 'unknown'))}")
            lines.append("")
            continue
        for key in (
            "n_ndot_rows",
            "n_age_rows",
            "n_minit_rows",
            "n_common_rows",
            "missing_age_rows",
            "missing_minit_rows",
            "discarded_extra_ndot_rows",
            "discarded_extra_age_rows",
            "discarded_extra_minit_rows",
            "finite_age_count",
            "finite_ndot_count",
            "finite_minit_count",
            "valid_source_count",
            "age_in_range_count",
            "logndot_hist_count",
            "logspec_hist_count",
            "logminit_hist_count",
        ):
            lines.append(f"  {key} {as_scalar_int(stats.get(key, 0))}")
        for key in (
            "age_coverage_fraction",
            "m_init_coverage_fraction",
            "ndot_coverage_fraction",
            "clipped_fraction_logndot",
            "clipped_fraction_logspec",
        ):
            lines.append(f"  {key} {as_scalar_float(stats.get(key, np.nan)):.8e}")

        logspec_med = np.asarray(stats.get("logspec_window_median", np.full(3, np.nan)), dtype=np.float64)
        logspec_count = np.asarray(stats.get("logspec_window_count", np.zeros(3)), dtype=np.float64)
        logndot_med = np.asarray(stats.get("logndot_window_median", np.full(3, np.nan)), dtype=np.float64)
        for i, (lo, hi) in enumerate(AGE_WINDOWS_MYR):
            lines.append(
                f"  window_{lo:g}_{hi:g}_myr "
                f"logspec_median {logspec_med[i]:.6f} "
                f"logspec_count {logspec_count[i]:.0f} "
                f"logndot_median {logndot_med[i]:.6f}"
            )
        d1 = as_scalar_float(stats.get("logspec_decline_3_10_minus_0_3", np.nan), np.nan)
        d2 = as_scalar_float(stats.get("logspec_decline_10_30_minus_0_3", np.nan), np.nan)
        lines.append(f"  logspec_decline_3_10_minus_0_3_dex {d1:.6f}")
        lines.append(f"  logspec_decline_10_30_minus_0_3_dex {d2:.6f}")
        if np.isfinite(d2):
            decline_eval_count += 1
            if d2 < 0.0:
                negative_decline_count += 1
        lines.append("")

    thresholds = np.asarray(massbin_stats.get("logminit_tercile_thresholds", np.full(2, np.nan)), dtype=np.float64)
    lines.append("source_mass_terciles")
    lines.append(f"  selected_snaps {' '.join(f'{int(s):03d}' for s in np.asarray(massbin_stats.get('selected_snaps', []), dtype=np.int64))}")
    lines.append(f"  logminit_threshold_33 {thresholds[0]:.6f}")
    lines.append(f"  logminit_threshold_67 {thresholds[1]:.6f}")
    for i, name in enumerate(MASS_BIN_NAMES):
        lines.append(f"  massbin {name}")
        lines.append(f"    valid_source_count {int(np.asarray(massbin_stats['massbin_valid_count'])[i])}")
        med = np.asarray(massbin_stats.get(f"{name}_logspec_window_median", np.full(3, np.nan)), dtype=np.float64)
        count = np.asarray(massbin_stats.get(f"{name}_logspec_window_count", np.zeros(3)), dtype=np.float64)
        for j, (lo, hi) in enumerate(AGE_WINDOWS_MYR):
            lines.append(
                f"    window_{lo:g}_{hi:g}_myr logspec_median {med[j]:.6f} "
                f"logspec_count {count[j]:.0f}"
            )
        lines.append(
            f"    logspec_decline_10_30_minus_0_3_dex "
            f"{as_scalar_float(massbin_stats.get(f'{name}_logspec_decline_10_30_minus_0_3', np.nan)):.6f}"
        )
    lines.append("")
    lines.append(
        f"negative_decline_check {negative_decline_count}/{decline_eval_count} "
        "snapshots have lower 10-30 Myr median log specific Ndot than 0-3 Myr"
    )
    path.write_text("\n".join(lines) + "\n")
    print(f"[write] {path}", flush=True)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS))
    parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--chunk-size", type=int, default=5_000_000)
    parser.add_argument("--progress-every", type=int, default=5_000_000)
    parser.add_argument("--min-count", type=int, default=200)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats_by_snap: dict[int, dict[str, np.ndarray]] = {}
    for snap in args.snaps:
        stats_by_snap[int(snap)] = load_or_build_snapshot_cache(
            snap=int(snap),
            catalog_dir=Path(args.catalog_dir),
            cache_dir=Path(args.cache_dir),
            chunk_size=int(args.chunk_size),
            progress_every=int(args.progress_every),
            force=bool(args.force),
        )

    massbin_stats = load_or_build_massbin_cache(
        stats_by_snap=stats_by_snap,
        catalog_dir=Path(args.catalog_dir),
        cache_dir=Path(args.cache_dir),
        chunk_size=int(args.chunk_size),
        progress_every=int(args.progress_every),
        force=bool(args.force),
    )
    plot_by_redshift(stats_by_snap, Path(args.out_dir), min_count=int(args.min_count))
    plot_by_source_mass(massbin_stats, Path(args.out_dir), min_count=int(args.min_count))
    write_summary(stats_by_snap, massbin_stats, Path(args.out_dir), min_count=int(args.min_count))


if __name__ == "__main__":
    main()
