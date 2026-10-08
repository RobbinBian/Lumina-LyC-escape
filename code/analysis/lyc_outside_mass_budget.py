"""Exact halo-mass budgets for suppressing escape from sources outside R200.

The intrinsic denominator is retained.  The change to a bin's escape fraction
is fesc_cloud * mhalo_outside_int / mhalo_int; the factor is applied only once.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401 -- register catalog compression filters
import numpy as np

CHUNK = 1_500_000
CACHE_VERSION = 1


def _reduce_snapshot(task: tuple) -> dict[str, np.ndarray | float]:
    path, edges, cloud_factor = task
    sums = np.zeros(len(edges) - 1, dtype=np.float64)
    outside_total = 0.0
    unbinned = 0.0

    def accumulate(mass, outside):
        nonlocal outside_total, unbinned
        outside_total += float(np.sum(outside))
        mass_ok = np.isfinite(mass) & (mass > 0.0)
        unbinned += float(np.sum(outside[~mass_ok]))
        index = np.searchsorted(edges, np.log10(mass[mass_ok]), side="right") - 1
        sums[:] += np.bincount(index, weights=outside[mass_ok], minlength=sums.size)

    with h5py.File(path, "r") as handle:
        z = float(handle.attrs["Redshift"])
        mass_unit = 1.0e10 / float(handle.attrs.get("HubbleParam", 1.0))
        for start in range(0, len(handle["Ndot_int"]), CHUNK):
            sl = slice(start, start + CHUNK)
            intrinsic = np.asarray(handle["Ndot_int"][sl], dtype=np.float64)
            fesc = np.asarray(handle["f_esc"][sl], dtype=np.float64)
            outside = (np.asarray(handle["Ndot_outside"][sl], dtype=np.float64)
                       if "Ndot_outside" in handle else np.zeros_like(intrinsic))
            outside = np.where(np.isfinite(outside) & (outside > 0.0), outside, 0.0)
            total = intrinsic + outside
            valid = np.isfinite(total) & (total > 0.0) & np.isfinite(fesc)
            mass = np.asarray(handle["M_200"][sl], dtype=np.float64)[valid] * mass_unit
            accumulate(mass, outside[valid])
        if "outside_only" in handle:
            group = handle["outside_only"]
            for start in range(0, len(group["Ndot_int_corr"]), CHUNK):
                sl = slice(start, start + CHUNK)
                intrinsic = np.asarray(group["Ndot_int_corr"][sl], dtype=np.float64)
                escaped = np.asarray(group["Ndot_esc_corr"][sl], dtype=np.float64)
                valid = np.isfinite(intrinsic) & (intrinsic > 0.0) & np.isfinite(escaped)
                np.testing.assert_allclose(
                    escaped[valid], cloud_factor * intrinsic[valid], rtol=1e-6, atol=0,
                    err_msg=f"Unexpected outside-only escape prescription: {path}",
                )
                mass = np.asarray(group["M_200"][sl], dtype=np.float64)[valid] * mass_unit
                accumulate(mass, intrinsic[valid])
    np.testing.assert_allclose(sums.sum() + unbinned, outside_total, rtol=1e-12, atol=0)
    return {"z": z, "base_outside_int": sums, "outside_int": outside_total,
            "unbinned_outside_int": unbinned}


def load_outside_mass_budget(data, mhalo_bins, catalog_dir, cache_dir,
                             variant="dustfree", workers=3):
    """Return exact outside-source sums aligned with ``data['snap']`` and bins.

    Read only four scalar catalog columns and the outside-only source table.
    The default five-bin and THESAN four-bin schemes share a cached reduction;
    merging uses photon sums, never interpolated mass-bin fractions.
    """
    snaps = np.asarray(data["snap"], dtype=np.int64)
    cloud_factor = float(data.get("fesc_cloud_factor", 0.18))
    bounds = np.asarray([[spec[1], spec[2]] for spec in mhalo_bins], dtype=np.float64)
    if np.any(np.isnan(bounds)) or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Halo-mass bins must have ordered non-NaN boundaries")
    # Include 8.0 even for THESAN's <1e9 bin so both paper schemes reuse the cache.
    edges = np.unique(np.r_[-np.inf, 8.0, bounds.ravel(), np.inf])
    selections = np.array([(edges[:-1] >= lo) & (edges[1:] <= hi) for lo, hi in bounds])
    if np.any(selections.sum(axis=0) > 1):
        raise ValueError("Halo-mass bins overlap")
    paths = [Path(catalog_dir) / f"ion_{snap:03d}_{variant}.hdf5" for snap in snaps]
    signatures = np.asarray([[p.stat().st_size, p.stat().st_mtime_ns] for p in paths], dtype=np.int64)
    edge_hash = hashlib.sha256(edges.tobytes()).hexdigest()[:12]
    cache_path = Path(cache_dir) / f"outside_halo_mass_budget_v{CACHE_VERSION}_{variant}_{edge_hash}.npz"
    budget = None
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if (np.array_equal(cached["snap"], snaps)
                    and np.array_equal(cached["catalog_signatures"], signatures)
                    and np.array_equal(cached["log_edges"], edges)
                    and float(cached["fesc_cloud_factor"]) == cloud_factor):
                budget = dict(cached)
    if budget is None:
        print(f"[outside budget] Reducing {len(paths)} catalogs in exact halo-mass bins", flush=True)
        tasks = [(path, edges, cloud_factor) for path in paths]
        rows = []
        if workers <= 1:
            results = map(_reduce_snapshot, tasks)
            for snap, row in zip(snaps, results):
                rows.append(row)
                print(f"[outside budget] snap{snap:03d}, z={row['z']:.2f}", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=min(int(workers), 3)) as pool:
                for snap, row in zip(snaps, pool.map(_reduce_snapshot, tasks)):
                    rows.append(row)
                    print(f"[outside budget] snap{snap:03d}, z={row['z']:.2f}", flush=True)
        budget = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
        budget.update(snap=snaps, catalog_signatures=signatures, log_edges=edges,
                      fesc_cloud_factor=np.asarray(cloud_factor))
    expected_outside = np.asarray(data["outside_int"]) + np.asarray(data["outside_only_int"])
    np.testing.assert_allclose(budget["outside_int"], expected_outside, rtol=1e-8, atol=0,
                               err_msg="Outside-source catalogs differ from the main figure cache")
    np.testing.assert_allclose(budget["z"], data["z"], rtol=1e-10, atol=0)
    mass_outside = np.column_stack([budget["base_outside_int"][:, mask].sum(axis=1)
                                   for mask in selections])
    uncovered = ~selections.any(axis=0)
    unbinned = budget["unbinned_outside_int"] + budget["base_outside_int"][:, uncovered].sum(axis=1)
    np.testing.assert_allclose(mass_outside.sum(axis=1) + unbinned,
                               expected_outside, rtol=1e-8, atol=0)
    escaped = np.asarray(data["mhalo_esc"], dtype=np.float64)
    if escaped.shape != mass_outside.shape:
        raise ValueError("Main figure's escaped-photon budget does not match requested mass bins")
    no_outside = escaped - cloud_factor * mass_outside
    tolerance = 1e-8 * np.maximum(np.abs(escaped), cloud_factor * mass_outside)
    if np.any(no_outside < -tolerance):
        raise ValueError("Outside-source escape exceeds the main figure's escaped mass-bin budget")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.stem}.tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **budget)
    tmp.replace(cache_path)
    print(f"[outside budget] Verified photon conservation; {cache_path.name}", flush=True)
    return {"mhalo_outside_int": mass_outside, "outside_int": budget["outside_int"],
            "unbinned_outside_int": unbinned, "snap": snaps.copy(), "z": budget["z"].copy()}
