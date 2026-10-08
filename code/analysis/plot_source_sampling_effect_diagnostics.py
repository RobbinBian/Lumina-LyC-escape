#!/usr/bin/env python3
"""Diagnose source-number sampling effects in halo LyC source concentration."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import matplotlib.ticker as mticker
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"

DEFAULT_SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 102, 106, 111, 116, 121, 126, 131)
CACHE_VERSION = 3
DEFAULT_SEED = 4407

MASS_EDGES = np.arange(7.0, 13.5 + 0.25 + 1.0e-9, 0.25)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])

LOGNDOT_SOURCE_EDGES = np.arange(35.0, 56.0 + 0.025 + 1.0e-9, 0.025)
LOGNDOT_SOURCE_CENTERS = 0.5 * (LOGNDOT_SOURCE_EDGES[:-1] + LOGNDOT_SOURCE_EDGES[1:])
TOP1_EDGES = np.linspace(0.0, 1.0, 201)
TOP1_CENTERS = 0.5 * (TOP1_EDGES[:-1] + TOP1_EDGES[1:])
RATIO_EDGES = np.linspace(0.0, 1.0, 201)
RATIO_CENTERS = 0.5 * (RATIO_EDGES[:-1] + RATIO_EDGES[1:])
RESID_EDGES = np.linspace(-1.0, 1.0, 401)
RESID_CENTERS = 0.5 * (RESID_EDGES[:-1] + RESID_EDGES[1:])
PCTL_EDGES = np.linspace(0.0, 1.0, 101)

NSRC_BINS: tuple[tuple[int, int | None, str], ...] = (
    (1, 1, "1"),
    (2, 2, "2"),
    (3, 4, "3-4"),
    (5, 8, "5-8"),
    (9, 16, "9-16"),
    (17, 32, "17-32"),
    (33, 64, "33-64"),
    (65, 128, "65-128"),
    (129, 256, "129-256"),
    (257, 512, "257-512"),
    (513, 1024, "513-1024"),
    (1025, None, "1025+"),
)
NSRC_LABELS = tuple(item[2] for item in NSRC_BINS)
NSRC_CENTERS = np.asarray(
    [
        float(lo) if hi is None else float(np.sqrt(lo * hi))
        for lo, hi, _label in NSRC_BINS
    ],
    dtype=np.float64,
)

FIXED_NSRC_BINS: tuple[tuple[int, int | None, str], ...] = (
    (2, 3, "2-3"),
    (4, 7, "4-7"),
    (8, 31, "8-31"),
    (32, 127, "32-127"),
    (128, None, "128+"),
)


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


def catalog_path(snap: int, catalog_dir: Path) -> Path:
    return catalog_dir / f"ion_{snap:03d}_dtm.hdf5"


def cache_path(snap: int, cache_dir: Path) -> Path:
    return cache_dir / f"source_sampling_effect_snap{snap:03d}.npz"


def hist_quantiles(hist: np.ndarray, centers: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    out = np.full((hist.shape[0], len(quantiles)), np.nan, dtype=np.float64)
    for i, row in enumerate(hist):
        total = float(np.sum(row, dtype=np.float64))
        if total <= 0.0:
            continue
        cdf = np.cumsum(row, dtype=np.float64)
        for j, q in enumerate(quantiles):
            idx = int(np.searchsorted(cdf, np.clip(q, 0.0, 1.0) * total, side="left"))
            out[i, j] = centers[min(max(idx, 0), centers.size - 1)]
    return out


def hist_quantiles_3d(hist: np.ndarray, centers: np.ndarray, quantiles: tuple[float, ...]) -> np.ndarray:
    out = np.full(hist.shape[:2] + (len(quantiles),), np.nan, dtype=np.float64)
    for i in range(hist.shape[0]):
        out[i] = hist_quantiles(hist[i], centers, quantiles)
    return out


def bin_index_from_ranges(values: np.ndarray, bins: tuple[tuple[int, int | None, str], ...]) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    out = np.full(values.size, -1, dtype=np.int16)
    for i, (lo, hi, _label) in enumerate(bins):
        if hi is None:
            mask = values >= lo
        else:
            mask = (values >= lo) & (values <= hi)
        out[mask] = i
    return out


def add_2d_hist(hist: np.ndarray, x_idx: np.ndarray, y: np.ndarray, y_edges: np.ndarray) -> int:
    ok = (
        (x_idx >= 0)
        & np.isfinite(y)
        & (y >= y_edges[0])
        & (y <= y_edges[-1])
    )
    if not np.any(ok):
        return 0
    y_idx = np.searchsorted(y_edges, y[ok], side="right") - 1
    y_idx = np.clip(y_idx, 0, len(y_edges) - 2)
    ny = len(y_edges) - 1
    flat = x_idx[ok].astype(np.int64, copy=False) * ny + y_idx.astype(np.int64, copy=False)
    hist += np.bincount(flat, minlength=hist.size).reshape(hist.shape)
    return int(np.count_nonzero(ok))


def add_fixed_mass_hist(hist: np.ndarray, nbin_idx: np.ndarray, mass_idx: np.ndarray, resid: np.ndarray) -> int:
    ok = (
        (nbin_idx >= 0)
        & (mass_idx >= 0)
        & np.isfinite(resid)
        & (resid >= RESID_EDGES[0])
        & (resid <= RESID_EDGES[-1])
    )
    if not np.any(ok):
        return 0
    r_idx = np.searchsorted(RESID_EDGES, resid[ok], side="right") - 1
    r_idx = np.clip(r_idx, 0, len(RESID_EDGES) - 2)
    nmass = len(MASS_EDGES) - 1
    nr = len(RESID_EDGES) - 1
    flat = (
        nbin_idx[ok].astype(np.int64, copy=False) * nmass * nr
        + mass_idx[ok].astype(np.int64, copy=False) * nr
        + r_idx.astype(np.int64, copy=False)
    )
    hist += np.bincount(flat, minlength=hist.size).reshape(hist.shape)
    return int(np.count_nonzero(ok))


def source_logndot_hist(handle: h5py.File, chunk_sources: int) -> tuple[np.ndarray, int, int]:
    ds = handle["stars/Ndot_int"]
    hist = np.zeros(len(LOGNDOT_SOURCE_EDGES) - 1, dtype=np.float64)
    valid_count = 0
    hist_count = 0
    n_total = int(ds.shape[0])
    for start in range(0, n_total, chunk_sources):
        stop = min(start + chunk_sources, n_total)
        ndot = np.asarray(ds[start:stop], dtype=np.float64)
        ok = np.isfinite(ndot) & (ndot > 0.0)
        valid_count += int(np.count_nonzero(ok))
        if not np.any(ok):
            continue
        logn = np.log10(ndot[ok])
        in_range = (logn >= LOGNDOT_SOURCE_EDGES[0]) & (logn < LOGNDOT_SOURCE_EDGES[-1])
        hist_count += int(np.count_nonzero(in_range))
        if np.any(in_range):
            idx = np.searchsorted(LOGNDOT_SOURCE_EDGES, logn[in_range], side="right") - 1
            hist += np.bincount(idx.astype(np.int64, copy=False), minlength=hist.size)
    return hist, valid_count, hist_count


def sample_luminosities(
    rng: np.random.Generator,
    values: np.ndarray,
    probabilities: np.ndarray,
    shape: tuple[int, int],
) -> np.ndarray:
    index = rng.choice(values.size, size=shape, replace=True, p=probabilities)
    return values[index]


def simulate_null_top1(
    nsrc: int,
    values: np.ndarray,
    probabilities: np.ndarray,
    trials: int,
    rng: np.random.Generator,
    draw_block: int = 512,
) -> np.ndarray:
    if nsrc <= 1:
        return np.ones(trials, dtype=np.float64)
    total = np.zeros(trials, dtype=np.float64)
    maxv = np.zeros(trials, dtype=np.float64)
    remaining = int(nsrc)
    while remaining > 0:
        take = min(draw_block, remaining)
        draws = sample_luminosities(rng, values, probabilities, (trials, take))
        total += np.sum(draws, axis=1, dtype=np.float64)
        maxv = np.maximum(maxv, np.max(draws, axis=1))
        remaining -= take
    return np.divide(maxv, total, out=np.ones(trials, dtype=np.float64), where=total > 0.0)


def null_representative_ns(max_nsrc: int) -> np.ndarray:
    exact = np.arange(1, min(512, max_nsrc) + 1, dtype=np.int64)
    if max_nsrc <= 512:
        return exact
    large = np.unique(np.rint(np.geomspace(513, max_nsrc, 28)).astype(np.int64))
    large = large[(large > 512) & (large <= max_nsrc)]
    return np.concatenate([exact, large])


def nearest_lookup_indices(nsrc: np.ndarray, lookup_ns: np.ndarray) -> np.ndarray:
    nsrc = np.asarray(nsrc, dtype=np.float64)
    lookup = np.asarray(lookup_ns, dtype=np.float64)
    pos = np.searchsorted(lookup, nsrc)
    pos = np.clip(pos, 0, lookup.size - 1)
    prev = np.clip(pos - 1, 0, lookup.size - 1)
    choose_prev = np.abs(np.log(np.maximum(lookup[prev], 1.0)) - np.log(np.maximum(nsrc, 1.0))) <= np.abs(
        np.log(np.maximum(lookup[pos], 1.0)) - np.log(np.maximum(nsrc, 1.0))
    )
    return np.where(choose_prev, prev, pos).astype(np.int64, copy=False)


def build_null_lookup(
    source_hist: np.ndarray,
    max_nsrc: int,
    trials: int,
    seed: int,
    snap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if np.sum(source_hist) <= 0.0:
        raise ValueError("Cannot build null lookup from an empty source luminosity histogram.")
    probabilities = np.asarray(source_hist, dtype=np.float64) / float(np.sum(source_hist, dtype=np.float64))
    values = 10.0 ** LOGNDOT_SOURCE_CENTERS
    lookup_ns = null_representative_ns(max_nsrc)
    samples = np.empty((lookup_ns.size, trials), dtype=np.float32)
    rng = np.random.default_rng(int(seed) + int(snap) * 100_003)
    for i, nsrc in enumerate(lookup_ns):
        samples[i] = simulate_null_top1(int(nsrc), values, probabilities, trials, rng).astype(np.float32)
    samples.sort(axis=1)
    raw_med = np.median(samples, axis=1).astype(np.float64)
    raw_mono_violations = float(np.count_nonzero(np.diff(raw_med) > 1.0e-6))
    med = np.minimum.accumulate(raw_med)
    mono_violations = float(np.count_nonzero(np.diff(med) > 1.0e-12))
    return lookup_ns, med, samples, probabilities, mono_violations, raw_mono_violations


def compute_source_metrics(ndot_star: np.ndarray, offsets: np.ndarray) -> dict[str, np.ndarray]:
    counts = np.diff(offsets).astype(np.int64, copy=False)
    n_halo = counts.size
    sumw = np.zeros(n_halo, dtype=np.float64)
    sumw2 = np.zeros(n_halo, dtype=np.float64)
    maxw = np.zeros(n_halo, dtype=np.float64)
    if n_halo == 0:
        return {"nsrc": counts, "sumw": sumw, "neff": sumw, "top1": sumw}
    w = np.where(np.isfinite(ndot_star) & (ndot_star > 0.0), ndot_star, 0.0)
    nonzero = counts > 0
    if np.any(nonzero):
        flat0 = int(offsets[0])
        starts = (offsets[:-1][nonzero] - flat0).astype(np.int64, copy=False)
        rows = np.flatnonzero(nonzero)
        sumw[rows] = np.add.reduceat(w, starts)
        sumw2[rows] = np.add.reduceat(w * w, starts)
        maxw[rows] = np.maximum.reduceat(w, starts)
    neff = np.divide(sumw * sumw, sumw2, out=np.full(n_halo, np.nan), where=sumw2 > 0.0)
    top1 = np.divide(maxw, sumw, out=np.full(n_halo, np.nan), where=sumw > 0.0)
    return {"nsrc": counts, "sumw": sumw, "neff": neff, "top1": top1}


def choose_halo_chunk(
    offset_ds: h5py.Dataset,
    start: int,
    n_halo: int,
    chunk_halos: int,
    max_star_rows: int,
) -> tuple[int, np.ndarray]:
    stop = min(n_halo, start + chunk_halos)
    offsets = np.asarray(offset_ds[start : stop + 1], dtype=np.int64)
    if int(offsets[-1] - offsets[0]) <= max_star_rows or stop == start + 1:
        return stop, offsets
    target = int(offsets[0] + max_star_rows)
    local_stop = int(np.searchsorted(offsets, target, side="right") - 1)
    local_stop = max(1, local_stop)
    return start + local_stop, offsets[: local_stop + 1]


def build_cache_for_snapshot(
    snap: int,
    catalog_dir: Path,
    cache_dir: Path,
    chunk_halos: int,
    chunk_sources: int,
    max_star_rows: int,
    null_trials: int,
    seed: int,
) -> dict[str, np.ndarray]:
    path = catalog_path(snap, catalog_dir)
    if not path.exists():
        raise FileNotFoundError(path)
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[read] snap{snap:03d} {path}", flush=True)

    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        required = ("M_200", "stars/offset", "stars/Ndot_int")
        missing = [key for key in required if key not in handle]
        if missing:
            raise KeyError(f"{path} missing required datasets: {missing}")
        z = float(handle.attrs.get("Redshift", np.nan))
        h = float(handle.attrs.get("HubbleParam", 0.6766))
        mass_unit = 1.0e10 / h
        n_halo = int(handle["M_200"].shape[0])
        outside_excluded = int(handle["outside_only/gid"].shape[0]) if "outside_only/gid" in handle else 0

        source_hist, source_valid_count, source_hist_count = source_logndot_hist(handle, chunk_sources)
        max_nsrc_header = int(np.max(np.diff(handle["stars/offset"][:]), initial=0))
        lookup_ns, lookup_med, lookup_samples, source_prob, mono_violations, raw_mono_violations = build_null_lookup(
            source_hist=source_hist,
            max_nsrc=max_nsrc_header,
            trials=null_trials,
            seed=seed,
            snap=snap,
        )

        n_nsrc = len(NSRC_BINS)
        n_mass = len(MASS_EDGES) - 1
        n_fixed = len(FIXED_NSRC_BINS)
        top1_vs_nsrc_hist = np.zeros((n_nsrc, len(TOP1_EDGES) - 1), dtype=np.float64)
        resid_vs_nsrc_hist = np.zeros((n_nsrc, len(RESID_EDGES) - 1), dtype=np.float64)
        pctl_vs_nsrc_hist = np.zeros((n_nsrc, len(PCTL_EDGES) - 1), dtype=np.float64)
        mass_top1_hist = np.zeros((n_mass, len(TOP1_EDGES) - 1), dtype=np.float64)
        mass_neff_ratio_hist = np.zeros((n_mass, len(RATIO_EDGES) - 1), dtype=np.float64)
        fixed_mass_resid_hist = np.zeros((n_fixed, n_mass, len(RESID_EDGES) - 1), dtype=np.float64)

        valid_halo_count = 0
        nsrc1_count = 0
        nsrc1_resid_bad = 0
        top1_violations = 0
        neff_low_violations = 0
        neff_high_violations = 0
        ratio_violations = 0
        hist_count_top1_nsrc = 0
        hist_count_resid_nsrc = 0
        hist_count_fixed_mass = 0

        offset_ds = handle["stars/offset"]
        star_ndot_ds = handle["stars/Ndot_int"]
        m200_ds = handle["M_200"]
        start = 0
        while start < n_halo:
            stop, offsets = choose_halo_chunk(offset_ds, start, n_halo, chunk_halos, max_star_rows)
            flat0 = int(offsets[0])
            flat1 = int(offsets[-1])
            ndot_star = np.asarray(star_ndot_ds[flat0:flat1], dtype=np.float64)
            metrics = compute_source_metrics(ndot_star, offsets)
            nsrc = metrics["nsrc"]
            neff = metrics["neff"]
            top1 = metrics["top1"]
            sumw = metrics["sumw"]
            m200 = np.asarray(m200_ds[start:stop], dtype=np.float64)

            base = (
                (nsrc > 0)
                & np.isfinite(sumw)
                & (sumw > 0.0)
                & np.isfinite(top1)
                & np.isfinite(neff)
                & np.isfinite(m200)
                & (m200 > 0.0)
            )
            valid_halo_count += int(np.count_nonzero(base))
            if np.any(base):
                lookup_idx = nearest_lookup_indices(nsrc[base], lookup_ns)
                null_med = lookup_med[lookup_idx]
                resid = top1[base] - null_med
                null_pctl = np.empty(np.count_nonzero(base), dtype=np.float64)
                top1_base = top1[base]
                for row in np.unique(lookup_idx):
                    sel = lookup_idx == row
                    null_pctl[sel] = np.searchsorted(
                        lookup_samples[row], top1_base[sel], side="right"
                    ) / float(null_trials)
                ratio = neff[base] / nsrc[base]
                logm = np.log10(m200[base] * mass_unit)
                mass_idx = np.searchsorted(MASS_EDGES, logm, side="right") - 1
                mass_idx = np.where((logm >= MASS_EDGES[0]) & (logm < MASS_EDGES[-1]), mass_idx, -1)
                nsrc_idx = bin_index_from_ranges(nsrc[base], NSRC_BINS)
                fixed_idx = bin_index_from_ranges(nsrc[base], FIXED_NSRC_BINS)

                hist_count_top1_nsrc += add_2d_hist(top1_vs_nsrc_hist, nsrc_idx, top1_base, TOP1_EDGES)
                hist_count_resid_nsrc += add_2d_hist(resid_vs_nsrc_hist, nsrc_idx, resid, RESID_EDGES)
                add_2d_hist(pctl_vs_nsrc_hist, nsrc_idx, null_pctl, PCTL_EDGES)
                add_2d_hist(mass_top1_hist, mass_idx, top1_base, TOP1_EDGES)
                add_2d_hist(mass_neff_ratio_hist, mass_idx, ratio, RATIO_EDGES)
                hist_count_fixed_mass += add_fixed_mass_hist(fixed_mass_resid_hist, fixed_idx, mass_idx, resid)

                nsrc1 = nsrc[base] == 1
                nsrc1_count += int(np.count_nonzero(nsrc1))
                if np.any(nsrc1):
                    nsrc1_resid_bad += int(np.count_nonzero(np.abs(resid[nsrc1]) > 0.0025))
                top1_violations += int(np.count_nonzero((top1_base < -1.0e-8) | (top1_base > 1.0 + 1.0e-8)))
                neff_low_violations += int(np.count_nonzero(neff[base] < 1.0 - 1.0e-6))
                neff_high_violations += int(np.count_nonzero(neff[base] > nsrc[base] + 1.0e-5))
                ratio_violations += int(np.count_nonzero((ratio <= 0.0) | (ratio > 1.0 + 1.0e-8)))
            start = stop

    payload: dict[str, np.ndarray] = {
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "hubble_param": np.asarray(h, dtype=np.float64),
        "n_halo_top_level": np.asarray(n_halo, dtype=np.int64),
        "outside_only_excluded": np.asarray(outside_excluded, dtype=np.int64),
        "valid_halo_count": np.asarray(valid_halo_count, dtype=np.int64),
        "source_valid_count": np.asarray(source_valid_count, dtype=np.int64),
        "source_hist_count": np.asarray(source_hist_count, dtype=np.int64),
        "source_hist_clipped_fraction": np.asarray(1.0 - source_hist_count / max(source_valid_count, 1), dtype=np.float64),
        "max_nsrc": np.asarray(max_nsrc_header, dtype=np.int64),
        "null_trials": np.asarray(null_trials, dtype=np.int64),
        "null_seed": np.asarray(seed, dtype=np.int64),
        "null_lookup_ns": lookup_ns.astype(np.int64),
        "null_lookup_median_top1": lookup_med.astype(np.float64),
        "null_lookup_top1_samples": lookup_samples.astype(np.float32),
        "null_median_monotonic_violations": np.asarray(mono_violations, dtype=np.float64),
        "null_median_raw_monotonic_violations": np.asarray(raw_mono_violations, dtype=np.float64),
        "source_logndot_hist": source_hist,
        "source_logndot_prob": source_prob,
        "source_logndot_edges": LOGNDOT_SOURCE_EDGES,
        "mass_edges": MASS_EDGES,
        "mass_centers": MASS_CENTERS,
        "nsrc_centers": NSRC_CENTERS,
        "nsrc_labels": np.asarray(NSRC_LABELS, dtype="U16"),
        "fixed_nsrc_labels": np.asarray([x[2] for x in FIXED_NSRC_BINS], dtype="U16"),
        "top1_edges": TOP1_EDGES,
        "ratio_edges": RATIO_EDGES,
        "resid_edges": RESID_EDGES,
        "pctl_edges": PCTL_EDGES,
        "top1_vs_nsrc_hist": top1_vs_nsrc_hist,
        "resid_vs_nsrc_hist": resid_vs_nsrc_hist,
        "pctl_vs_nsrc_hist": pctl_vs_nsrc_hist,
        "mass_top1_hist": mass_top1_hist,
        "mass_neff_ratio_hist": mass_neff_ratio_hist,
        "fixed_mass_resid_hist": fixed_mass_resid_hist,
        "hist_count_top1_nsrc": np.asarray(hist_count_top1_nsrc, dtype=np.int64),
        "hist_count_resid_nsrc": np.asarray(hist_count_resid_nsrc, dtype=np.int64),
        "hist_count_fixed_mass": np.asarray(hist_count_fixed_mass, dtype=np.int64),
        "nsrc1_count": np.asarray(nsrc1_count, dtype=np.int64),
        "nsrc1_resid_bad": np.asarray(nsrc1_resid_bad, dtype=np.int64),
        "top1_violations": np.asarray(top1_violations, dtype=np.int64),
        "neff_low_violations": np.asarray(neff_low_violations, dtype=np.int64),
        "neff_high_violations": np.asarray(neff_high_violations, dtype=np.int64),
        "ratio_violations": np.asarray(ratio_violations, dtype=np.int64),
    }
    out = cache_path(snap, cache_dir)
    np.savez_compressed(out, **payload)
    print(f"[write] {out}", flush=True)
    return payload


def load_or_build_cache(
    snap: int,
    catalog_dir: Path,
    cache_dir: Path,
    chunk_halos: int,
    chunk_sources: int,
    max_star_rows: int,
    null_trials: int,
    seed: int,
    force: bool,
) -> dict[str, np.ndarray]:
    path = cache_path(snap, cache_dir)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        if int(np.asarray(payload.get("cache_version", -1)).item()) == CACHE_VERSION and int(
            np.asarray(payload.get("null_trials", -1)).item()
        ) == int(null_trials):
            return payload
    return build_cache_for_snapshot(
        snap,
        catalog_dir,
        cache_dir,
        chunk_halos,
        chunk_sources,
        max_star_rows,
        null_trials,
        seed,
    )


def redshift_items(stats_by_snap: dict[int, dict[str, np.ndarray]]) -> tuple:
    z_by_snap = {
        snap: float(np.asarray(stats["z"]).item())
        for snap, stats in stats_by_snap.items()
        if np.isfinite(float(np.asarray(stats["z"]).item()))
    }
    cmap, norm = redshift_cmap_norm()
    ordered = sorted(z_by_snap, key=lambda snap: z_by_snap[snap], reverse=True)
    return cmap, norm, z_by_snap, ordered


def median_from_hist_2d(hist: np.ndarray, centers: np.ndarray, min_count: int) -> tuple[np.ndarray, np.ndarray]:
    count = np.sum(hist, axis=1, dtype=np.float64)
    med = hist_quantiles(hist, centers, (0.50,))[:, 0]
    med[count < min_count] = np.nan
    return med, count


def plot_top1_vs_nsrc(stats_by_snap: dict[int, dict[str, np.ndarray]], out_dir: Path, min_count: int) -> None:
    setup_style()
    cmap, norm, z_by_snap, ordered = redshift_items(stats_by_snap)
    fig = plt.figure(figsize=(4.9, 4.35))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 0.035), left=0.14, right=0.90, bottom=0.12, top=0.96, hspace=0.08)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    cax = fig.add_subplot(gs[:, 1])
    axes[0].sharex(axes[1])
    for snap in ordered:
        stats = stats_by_snap[snap]
        color = cmap(norm(z_by_snap[snap]))
        top1, count = median_from_hist_2d(np.asarray(stats["top1_vs_nsrc_hist"]), TOP1_CENTERS, min_count)
        resid, rcount = median_from_hist_2d(np.asarray(stats["resid_vs_nsrc_hist"]), RESID_CENTERS, min_count)
        axes[0].plot(NSRC_CENTERS, top1, color=color, lw=1.25)
        axes[1].plot(NSRC_CENTERS, resid, color=color, lw=1.25)
    axes[1].axhline(0.0, color="0.35", lw=0.75, ls=":")
    for ax in axes:
        ax.set_xscale("log")
        ax.grid(True, which="major", color="0.90", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    axes[0].set_ylim(0.0, 1.04)
    axes[1].set_ylim(-0.55, 0.55)
    axes[0].set_ylabel(r"median top-1 share")
    axes[1].set_ylabel(r"median $\Delta$ top-1")
    axes[1].set_xlabel(r"$N_{\rm src}$")
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.set_label("Redshift", labelpad=2)
    cbar.ax.tick_params(labelsize=6.0, length=3.0, width=0.7)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"fig_source_sampling_top1_vs_nsrc_null.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[write] {out}", flush=True)
    plt.close(fig)


def plot_fixed_nsrc_mass(stats_by_snap: dict[int, dict[str, np.ndarray]], out_dir: Path, min_count: int) -> None:
    setup_style()
    cmap, norm, z_by_snap, ordered = redshift_items(stats_by_snap)
    fig = plt.figure(figsize=(5.2, 6.45))
    gs = fig.add_gridspec(6, 1, height_ratios=[0.08, 1, 1, 1, 1, 1], left=0.15, right=0.98, bottom=0.08, top=0.965, hspace=0.0)
    cax = fig.add_subplot(gs[0, 0])
    axes = [fig.add_subplot(gs[i + 1, 0]) for i in range(len(FIXED_NSRC_BINS))]
    for ax in axes[:-1]:
        ax.sharex(axes[-1])
    q = None
    for snap in ordered:
        stats = stats_by_snap[snap]
        color = cmap(norm(z_by_snap[snap]))
        q = hist_quantiles_3d(np.asarray(stats["fixed_mass_resid_hist"]), RESID_CENTERS, (0.50,))[:, :, 0]
        count = np.sum(np.asarray(stats["fixed_mass_resid_hist"]), axis=2, dtype=np.float64)
        for i, ax in enumerate(axes):
            y = q[i].copy()
            y[count[i] < min_count] = np.nan
            ax.plot(MASS_CENTERS, y, color=color, lw=1.15)
    for i, ax in enumerate(axes):
        ax.axhline(0.0, color="0.35", lw=0.70, ls=":")
        ax.text(0.02, 0.86, rf"$N_{{\rm src}}={FIXED_NSRC_BINS[i][2]}$", transform=ax.transAxes, ha="left", va="top", fontsize=7.2)
        ax.set_ylim(-0.45, 0.45)
        ax.grid(True, which="major", color="0.90", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    for ax in axes[:-1]:
        ax.tick_params(axis="x", labelbottom=False)
    axes[2].set_ylabel(r"median $\Delta$ top-1 at fixed $N_{\rm src}$")
    axes[-1].set_xlabel(r"$\log_{10}(M_{200}/{\rm M}_\odot)$")
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.set_label("Redshift", labelpad=2)
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.tick_params(labelsize=6.0, length=3.0, width=0.7, pad=1.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"fig_source_sampling_fixed_nsrc_mass_residual.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[write] {out}", flush=True)
    plt.close(fig)


def plot_neff_ratio_mass(stats_by_snap: dict[int, dict[str, np.ndarray]], out_dir: Path, min_count: int) -> None:
    setup_style()
    cmap, norm, z_by_snap, ordered = redshift_items(stats_by_snap)
    fig = plt.figure(figsize=(4.9, 4.35))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 0.035), left=0.14, right=0.90, bottom=0.12, top=0.96, hspace=0.08)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(2)]
    cax = fig.add_subplot(gs[:, 1])
    axes[0].sharex(axes[1])
    for snap in ordered:
        stats = stats_by_snap[snap]
        color = cmap(norm(z_by_snap[snap]))
        top1, _count = median_from_hist_2d(np.asarray(stats["mass_top1_hist"]), TOP1_CENTERS, min_count)
        ratio, _rcount = median_from_hist_2d(np.asarray(stats["mass_neff_ratio_hist"]), RATIO_CENTERS, min_count)
        axes[0].plot(MASS_CENTERS, top1, color=color, lw=1.25)
        axes[1].plot(MASS_CENTERS, ratio, color=color, lw=1.25)
    for ax in axes:
        ax.set_ylim(0.0, 1.04)
        ax.grid(True, which="major", color="0.90", lw=0.42)
        ax.tick_params(which="both", direction="in", top=True, right=True)
    axes[0].set_ylabel(r"median top-1 share")
    axes[1].set_ylabel(r"median $N_{\rm eff}/N_{\rm src}$")
    axes[1].set_xlabel(r"$\log_{10}(M_{200}/{\rm M}_\odot)$")
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.set_label("Redshift", labelpad=2)
    cbar.ax.tick_params(labelsize=6.0, length=3.0, width=0.7)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = out_dir / f"fig_source_sampling_neff_ratio_mass.{ext}"
        fig.savefig(out, bbox_inches="tight")
        print(f"[write] {out}", flush=True)
    plt.close(fig)


def write_summary(stats_by_snap: dict[int, dict[str, np.ndarray]], out_dir: Path, min_count: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "source_sampling_effect_summary.txt"
    lines = ["Source sampling effect diagnostics", f"cache_version {CACHE_VERSION}", f"min_count {min_count}", ""]
    for snap in sorted(stats_by_snap):
        stats = stats_by_snap[snap]
        lines.append(f"snap {snap:03d} z {float(np.asarray(stats['z']).item()):.6f}")
        for key in (
            "n_halo_top_level",
            "outside_only_excluded",
            "valid_halo_count",
            "source_valid_count",
            "source_hist_count",
            "max_nsrc",
            "null_trials",
            "null_seed",
            "nsrc1_count",
            "nsrc1_resid_bad",
            "top1_violations",
            "neff_low_violations",
            "neff_high_violations",
            "ratio_violations",
            "hist_count_top1_nsrc",
            "hist_count_resid_nsrc",
            "hist_count_fixed_mass",
        ):
            lines.append(f"  {key} {np.asarray(stats[key]).item()}")
        lines.append(f"  source_hist_clipped_fraction {float(np.asarray(stats['source_hist_clipped_fraction']).item()):.8e}")
        lines.append(f"  null_median_monotonic_violations {float(np.asarray(stats['null_median_monotonic_violations']).item()):.0f}")
        lines.append(f"  null_median_raw_monotonic_violations {float(np.asarray(stats['null_median_raw_monotonic_violations']).item()):.0f}")
        resid_med = hist_quantiles(np.asarray(stats["resid_vs_nsrc_hist"]), RESID_CENTERS, (0.50,))[:, 0]
        resid_count = np.sum(np.asarray(stats["resid_vs_nsrc_hist"]), axis=1, dtype=np.float64)
        for label, med, count in zip(NSRC_LABELS, resid_med, resid_count):
            if count >= min_count and np.isfinite(med):
                lines.append(f"  nsrc_bin {label} median_top1_residual {med:.6f} count {count:.0f}")
        ratio_med = hist_quantiles(np.asarray(stats["mass_neff_ratio_hist"]), RATIO_CENTERS, (0.50,))[:, 0]
        ratio_count = np.sum(np.asarray(stats["mass_neff_ratio_hist"]), axis=1, dtype=np.float64)
        for x, med, count in zip(MASS_CENTERS, ratio_med, ratio_count):
            if count >= min_count and np.isfinite(med):
                lines.append(f"  mass_bin {x:.3f} median_neff_ratio {med:.6f} count {count:.0f}")
        lines.append("")
    path.write_text("\n".join(lines) + "\n")
    print(f"[write] {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", nargs="+", type=int, default=list(DEFAULT_SNAPS))
    parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--chunk-halos", type=int, default=1_000_000)
    parser.add_argument("--chunk-sources", type=int, default=5_000_000)
    parser.add_argument("--max-star-rows", type=int, default=20_000_000)
    parser.add_argument("--null-trials", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-count", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stats_by_snap: dict[int, dict[str, np.ndarray]] = {}
    for snap in args.snaps:
        stats_by_snap[int(snap)] = load_or_build_cache(
            snap=int(snap),
            catalog_dir=Path(args.catalog_dir),
            cache_dir=Path(args.cache_dir),
            chunk_halos=int(args.chunk_halos),
            chunk_sources=int(args.chunk_sources),
            max_star_rows=int(args.max_star_rows),
            null_trials=int(args.null_trials),
            seed=int(args.seed),
            force=bool(args.force),
        )
    out_dir = Path(args.out_dir)
    plot_top1_vs_nsrc(stats_by_snap, out_dir, int(args.min_count))
    plot_fixed_nsrc_mass(stats_by_snap, out_dir, int(args.min_count))
    plot_neff_ratio_mass(stats_by_snap, out_dir, int(args.min_count))
    write_summary(stats_by_snap, out_dir, int(args.min_count))


if __name__ == "__main__":
    main()
