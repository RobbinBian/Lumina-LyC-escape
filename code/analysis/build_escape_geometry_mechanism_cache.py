#!/usr/bin/env python3
"""Build escape/source/opacity geometry caches for LyC mechanism figures.

The cache is intentionally split into two layers:

* escape+source metrics, one compact file per snapshot;
* source-weighted LOS opacity metrics, one partial file per snapshot/task.

This lets the population/source figures be regenerated quickly while the more
expensive gas-column calculation runs through SLURM.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Iterable

import h5py
try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import SIMPATH_Z_HIGH, get_simpath  # noqa: E402


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "escape_geometry_mechanism"
PARTIAL_DIR = CACHE_DIR / "los_partials"
F_ESC_CLOUD = 0.18
SNAPSHOTS_WITH_MAPS = (48, 57, 74, 80, 92, 97, 102, 106, 111, 116, 121, 126, 131)
N_SIDE_MAP = 10
N_PIX_MAP = 12 * N_SIDE_MAP * N_SIDE_MAP
MAP_CHUNK = 4096
MATCH_CHUNK = 1_000_000
SOURCE_CHUNK = 8192
GAS_CHUNK = 16384
M_PROTON_G = 1.67262192369e-24
MSUN_G = 1.98847e33
KPC_CM = 3.0856775814913673e21
HYDROGEN_MASSFRAC = 0.76
SIGMA_HI_912 = 6.30e-18
SOURCE_STATUS_OK = 0
SOURCE_STATUS_NO_SOURCE = 1
SOURCE_STATUS_MISSING_PID = 2
SOURCE_STATUS_COUNT_MISMATCH = 3
SOURCE_STATUS_UNMATCHED = 4
SOURCE_STATUS_MISSING_FILE = 5


@dataclass
class SnapshotMeta:
    box_code: float
    a: float
    h: float
    int_scale: float
    coord_factor: float
    box_phys_pkpc: float
    mass_unit_msun: float
    unit_mass_g: float
    unit_length_cm: float


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def simpath_for_snap(snap: int) -> Path:
    return Path(get_simpath(int(snap)))


def snapshot_path(snap: int, base_path: Path | str | None = None) -> Path:
    base = Path(base_path) if base_path is not None else simpath_for_snap(snap)
    return base / f"snap_{snap:03d}.hdf5"


def fof_path(snap: int, base_path: Path | str | None = None) -> Path:
    base = Path(base_path) if base_path is not None else simpath_for_snap(snap)
    return base / f"fof_subhalo_tab_{snap:03d}.hdf5"


def split_gas_path(snap: int, field: str, base_path: Path | str | None = None) -> Path:
    base = Path(base_path) if base_path is not None else simpath_for_snap(snap)
    return base / "PartType0" / f"{field}_{snap:03d}.hdf5"


def parttype4_path(snap: int, base_path: Path | str | None = None) -> Path:
    base = Path(base_path) if base_path is not None else simpath_for_snap(snap)
    split = base / "PartType4" / f"PartType4_{snap:03d}.hdf5"
    return split if split.exists() else snapshot_path(snap, base)


def escape_source_cache_path(snap: int) -> Path:
    return CACHE_DIR / f"escape_source_geometry_snap{snap:03d}_v1.npz"


def los_partial_path(snap: int, task_id: int) -> Path:
    return PARTIAL_DIR / f"los_geometry_snap{snap:03d}_task{task_id:04d}_v1.npz"


def los_merged_path(snap: int) -> Path:
    return CACHE_DIR / f"los_geometry_snap{snap:03d}_v1.npz"


def read_snapshot_meta(snap: int, base_path: Path | str | None = None) -> SnapshotMeta:
    with h5py.File(snapshot_path(snap, base_path), "r", rdcc_nbytes=32 * 1024 * 1024) as handle:
        header = handle["Header"].attrs
        params = handle["Parameters"].attrs
        box_code = float(header["BoxSize"])
        a = float(header["Time"])
        h = float(params["HubbleParam"])
        int_scale = float(header.get("IntToCoordFactor", box_code / (2**32)))
        unit_mass_g = float(params["UnitMass_in_g"])
        unit_length_cm = float(params["UnitLength_in_cm"])
    return SnapshotMeta(
        box_code=box_code,
        a=a,
        h=h,
        int_scale=int_scale,
        coord_factor=int_scale * a / h,
        box_phys_pkpc=box_code * a / h,
        mass_unit_msun=1.0e10 / h,
        unit_mass_g=unit_mass_g,
        unit_length_cm=unit_length_cm,
    )


def minimal_image(delta: np.ndarray, box_phys_pkpc: float) -> np.ndarray:
    return delta - box_phys_pkpc * np.round(delta / box_phys_pkpc)


def read_rows_by_runs(ds: h5py.Dataset, rows: np.ndarray, max_gap: int = 64) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return np.empty((0,) + ds.shape[1:], dtype=ds.dtype)
    if rows.size == 1:
        return np.asarray(ds[int(rows[0]) : int(rows[0]) + 1])
    order = np.argsort(rows)
    sorted_rows = rows[order]
    out_sorted = np.empty((rows.size,) + ds.shape[1:], dtype=ds.dtype)
    breaks = np.flatnonzero(np.diff(sorted_rows) > max_gap) + 1
    starts = np.concatenate(([0], breaks))
    stops = np.concatenate((breaks, [rows.size]))
    for start, stop in zip(starts, stops):
        lo = int(sorted_rows[start])
        hi = int(sorted_rows[stop - 1]) + 1
        block = np.asarray(ds[lo:hi])
        out_sorted[start:stop] = block[sorted_rows[start:stop] - lo]
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    return out_sorted[inv]


def read_gas_field(snap: int, field: str, start: int, count: int) -> np.ndarray:
    if count <= 0:
        return np.empty(0)
    slc = slice(int(start), int(start + count))
    split = split_gas_path(snap, field)
    if split.exists():
        with h5py.File(split, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            return np.asarray(handle[field][slc])
    with h5py.File(snapshot_path(snap), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        return np.asarray(handle[f"PartType0/{field}"][slc])


def read_star_field(
    snap: int,
    field: str,
    start: int,
    count: int,
    base_path: Path | str | None = None,
) -> np.ndarray:
    if count <= 0:
        return np.empty(0)
    slc = slice(int(start), int(start + count))
    with h5py.File(parttype4_path(snap, base_path), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        if field in handle:
            return np.asarray(handle[field][slc])
        return np.asarray(handle[f"PartType4/{field}"][slc])


def gas_fields_available(snap: int) -> bool:
    split = split_gas_path(snap, "IntCoordinates")
    if split.exists():
        required = ("IntCoordinates", "Masses", "HII_Fraction")
        return all(split_gas_path(snap, field).exists() for field in required)
    try:
        with h5py.File(snapshot_path(snap), "r") as handle:
            return all(f"PartType0/{field}" in handle for field in ("IntCoordinates", "Masses", "HII_Fraction"))
    except OSError:
        return False


def ring_pixel_centers(nside: int = N_SIDE_MAP) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    cos_lat = np.cos(lat_arr)
    vec = np.column_stack((cos_lat * np.cos(lon_arr), cos_lat * np.sin(lon_arr), np.sin(lat_arr)))
    return lon_arr, lat_arr, vec


_PIXEL_VECTORS = ring_pixel_centers(N_SIDE_MAP)[2]
_PIXEL_SOLID_ANGLE = 4.0 * np.pi / N_PIX_MAP


def normalize_vectors(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vec = np.asarray(vec, dtype=np.float64)
    norm = np.linalg.norm(vec, axis=1)
    good = np.isfinite(norm) & (norm > 0.0)
    out = np.zeros_like(vec, dtype=np.float64)
    out[good] = vec[good] / norm[good, None]
    return out, good


def gini(values: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))
    total = float(np.sum(x))
    if x.size == 0 or total <= 0.0:
        return np.nan
    idx = np.arange(1, x.size + 1, dtype=np.float64)
    return float(2.0 * np.sum(idx * x) / (x.size * total) - (x.size + 1.0) / x.size)


def a50(values: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))[::-1]
    total = float(np.sum(x))
    if x.size == 0 or total <= 0.0:
        return np.nan
    csum = np.cumsum(x)
    return float((np.searchsorted(csum, 0.5 * total, side="left") + 1) / x.size)


def top_fraction(values: np.ndarray, fraction: float = 0.10) -> float:
    x = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))[::-1]
    total = float(np.sum(x))
    if x.size == 0 or total <= 0.0:
        return np.nan
    k = max(1, int(np.ceil(fraction * x.size)))
    return float(np.sum(x[:k]) / total)


def angular_moments(values: np.ndarray) -> tuple[float, float, np.ndarray]:
    x = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    total = float(np.sum(x))
    if x.size != N_PIX_MAP or total <= 0.0:
        return np.nan, np.nan, np.full(3, np.nan, dtype=np.float64)
    weight = x / total
    dipole_vec = np.sum(weight[:, None] * _PIXEL_VECTORS, axis=0)
    dipole = float(np.linalg.norm(dipole_vec))
    tensor = np.einsum("i,ij,ik->jk", weight, _PIXEL_VECTORS, _PIXEL_VECTORS) - np.eye(3) / 3.0
    eig = np.linalg.eigvalsh(tensor)
    quadrupole = float(eig[-1] - eig[0])
    return dipole, quadrupole, dipole_vec


def angular_metrics(values: np.ndarray) -> dict[str, float | np.ndarray]:
    dipole, quadrupole, dipole_vec = angular_moments(values)
    return {
        "dipole": dipole,
        "quadrupole": quadrupole,
        "dipole_vec": dipole_vec,
        "a50": a50(values),
        "gini": gini(values),
        "top10": top_fraction(values, 0.10),
    }


def assign_healpix_weights(vectors: np.ndarray, weights: np.ndarray) -> np.ndarray:
    unit, good = normalize_vectors(vectors)
    weights = np.asarray(weights, dtype=np.float64)
    out = np.zeros(N_PIX_MAP, dtype=np.float64)
    if not np.any(good):
        return out
    unit = unit[good]
    weights = weights[good]
    for start in range(0, unit.shape[0], SOURCE_CHUNK):
        stop = min(start + SOURCE_CHUNK, unit.shape[0])
        pix = np.argmax(unit[start:stop] @ _PIXEL_VECTORS.T, axis=1)
        out += np.bincount(pix, weights=weights[start:stop], minlength=N_PIX_MAP)
    return out


def scalar_indices_for_massive(handle: h5py.File, massive_gid: np.ndarray) -> np.ndarray:
    gid_ds = handle["gid"]
    order = np.argsort(massive_gid)
    targets = massive_gid[order]
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    for start in range(0, int(gid_ds.shape[0]), MATCH_CHUNK):
        stop = min(start + MATCH_CHUNK, int(gid_ds.shape[0]))
        gids = np.asarray(gid_ds[start:stop], dtype=np.int64)
        if gids.size == 0:
            continue
        lo = int(np.searchsorted(targets, gids[0], side="left"))
        hi = int(np.searchsorted(targets, gids[-1], side="right"))
        if hi > lo:
            loc = np.searchsorted(gids, targets[lo:hi])
            ok = (loc < gids.size) & (gids[loc] == targets[lo:hi])
            matched_sorted[np.arange(lo, hi, dtype=np.int64)[ok]] = start + loc[ok]
        if int(gids[-1]) >= int(targets[-1]):
            break
    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    idx = matched_sorted[unsort]
    if np.any(idx < 0):
        raise RuntimeError(f"Could not match {int(np.count_nonzero(idx < 0))} massive_gid rows")
    return idx


def source_rows_for_gids(handle: h5py.File, gids: np.ndarray) -> np.ndarray:
    star_gid = np.asarray(handle["stars/gid"][:], dtype=np.int64)
    if np.all(star_gid[:-1] <= star_gid[1:]):
        rows = np.searchsorted(star_gid, gids)
        ok = (rows < star_gid.size) & (star_gid[np.clip(rows, 0, star_gid.size - 1)] == gids)
        return np.where(ok, rows, -1).astype(np.int64)
    lookup = {int(g): i for i, g in enumerate(star_gid)}
    return np.asarray([lookup.get(int(g), -1) for g in gids], dtype=np.int64)


def read_catalog_source_arrays(
    handle: h5py.File,
    source_row: int,
    *,
    need_ids: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, int]:
    if source_row < 0 or source_row + 1 >= int(handle["stars/offset"].shape[0]):
        return None, np.empty(0, dtype=np.float64), SOURCE_STATUS_NO_SOURCE
    offset = handle["stars/offset"]
    start = int(offset[source_row])
    stop = int(offset[source_row + 1])
    if stop <= start:
        return None, np.empty(0, dtype=np.float64), SOURCE_STATUS_NO_SOURCE
    n_weight = int(handle["stars/Ndot_int"].shape[0])
    stop = min(stop, n_weight)
    if stop <= start:
        return None, np.empty(0, dtype=np.float64), SOURCE_STATUS_NO_SOURCE
    weights = np.asarray(handle["stars/Ndot_int"][start:stop], dtype=np.float64)
    ids = None
    if need_ids:
        if "stars/particle_ids" not in handle:
            return None, weights, SOURCE_STATUS_MISSING_PID
        n_id = int(handle["stars/particle_ids"].shape[0])
        id_stop = min(stop, n_id)
        if id_stop - start != weights.size:
            return None, weights, SOURCE_STATUS_MISSING_PID
        ids = np.asarray(handle["stars/particle_ids"][start:id_stop], dtype=np.uint64)
    return ids, weights, SOURCE_STATUS_OK


def source_positions_for_halo(
    snap: int,
    cat: h5py.File,
    fof: h5py.File,
    meta: SnapshotMeta,
    gid: int,
    source_row: int,
    *,
    recover_missing_ids: bool,
    source_base_path: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    needs_recovery = snap == 121 and "stars/particle_ids" not in cat
    ids, weights, status = read_catalog_source_arrays(cat, source_row, need_ids=not needs_recovery)
    if status == SOURCE_STATUS_NO_SOURCE:
        return np.empty((0, 3), dtype=np.float64), weights, status
    if status == SOURCE_STATUS_MISSING_PID and not needs_recovery:
        return np.empty((0, 3), dtype=np.float64), weights, status

    group = fof["Group"]
    star_offset = int(group["GroupOffsetType"][gid, 4])
    star_len = int(group["GroupLenType"][gid, 4])
    if star_len <= 0:
        return np.empty((0, 3), dtype=np.float64), weights, SOURCE_STATUS_NO_SOURCE

    coords_all = read_star_field(snap, "IntCoordinates", star_offset, star_len, base_path=source_base_path).astype(
        np.float64
    ) * meta.coord_factor
    aform = read_star_field(snap, "GFM_StellarFormationTime", star_offset, star_len, base_path=source_base_path).astype(
        np.float64
    )
    center = (np.asarray(group["GroupPos"][gid], dtype=np.float64) % meta.box_code) * meta.a / meta.h
    rvir = float(group["Group_R_Crit200"][gid]) * meta.a / meta.h
    dr_all = minimal_image(coords_all - center, meta.box_phys_pkpc)
    in_rvir = (aform > 0.0) & (np.linalg.norm(dr_all, axis=1) <= rvir)

    if needs_recovery:
        if not recover_missing_ids:
            return np.empty((0, 3), dtype=np.float64), weights, SOURCE_STATUS_MISSING_PID
        coords = coords_all[in_rvir]
        if coords.shape[0] != weights.size:
            return np.empty((0, 3), dtype=np.float64), weights, SOURCE_STATUS_COUNT_MISMATCH
        return coords, weights, SOURCE_STATUS_OK

    assert ids is not None
    star_ids = read_star_field(snap, "ParticleIDs", star_offset, star_len, base_path=source_base_path).astype(np.uint64)
    order = np.argsort(star_ids)
    sorted_ids = star_ids[order]
    loc = np.searchsorted(sorted_ids, ids)
    ok = (loc < sorted_ids.size) & (sorted_ids[np.clip(loc, 0, sorted_ids.size - 1)] == ids)
    if not np.any(ok):
        return np.empty((0, 3), dtype=np.float64), weights, SOURCE_STATUS_UNMATCHED
    matched = order[loc[ok]]
    keep = in_rvir[matched]
    if not np.any(keep):
        return np.empty((0, 3), dtype=np.float64), weights[ok], SOURCE_STATUS_UNMATCHED
    return coords_all[matched][keep], weights[ok][keep], SOURCE_STATUS_OK


def source_metrics(
    snap: int,
    cat: h5py.File,
    fof: h5py.File,
    meta: SnapshotMeta,
    gid: int,
    source_row: int,
    *,
    recover_missing_ids: bool,
    fallback_fof: h5py.File | None = None,
    fallback_meta: SnapshotMeta | None = None,
    fallback_base_path: Path | str | None = None,
) -> dict[str, float | np.ndarray | int]:
    coords, weights, status = source_positions_for_halo(
        snap, cat, fof, meta, gid, source_row, recover_missing_ids=recover_missing_ids
    )
    path_flag = 0
    if (
        status == SOURCE_STATUS_UNMATCHED
        and fallback_fof is not None
        and fallback_meta is not None
        and fallback_base_path is not None
    ):
        fallback_coords, fallback_weights, fallback_status = source_positions_for_halo(
            snap,
            cat,
            fallback_fof,
            fallback_meta,
            gid,
            source_row,
            recover_missing_ids=recover_missing_ids,
            source_base_path=fallback_base_path,
        )
        if fallback_status == SOURCE_STATUS_OK:
            coords, weights, status = fallback_coords, fallback_weights, fallback_status
            meta = fallback_meta
            fof = fallback_fof
            path_flag = 1
    weights_all = np.asarray(weights, dtype=np.float64)
    good = np.isfinite(weights_all) & (weights_all > 0.0)
    if coords.shape[0] == weights_all.shape[0]:
        coords = coords[good]
    weights = weights_all[good]
    if status != SOURCE_STATUS_OK or coords.shape[0] == 0 or weights.size == 0:
        return {
            "status": status,
            "path_flag": path_flag,
            "n_src": float(weights.size),
            "neff_src": np.nan,
            "d_src": np.nan,
            "q_src": np.nan,
            "a50_src": np.nan,
            "gini_src": np.nan,
            "top10_src": np.nan,
            "r_src_r200": np.nan,
            "src_dipole_vec": np.full(3, np.nan),
        }

    group = fof["Group"]
    center = (np.asarray(group["GroupPos"][gid], dtype=np.float64) % meta.box_code) * meta.a / meta.h
    rvir = float(group["Group_R_Crit200"][gid]) * meta.a / meta.h
    dr = minimal_image(coords - center, meta.box_phys_pkpc)
    direction_map = assign_healpix_weights(dr, weights)
    metrics = angular_metrics(direction_map)
    sumw = float(np.sum(weights))
    neff = sumw * sumw / float(np.sum(weights * weights)) if sumw > 0.0 else np.nan
    r_src = np.linalg.norm(np.sum(weights[:, None] * dr, axis=0) / sumw) / rvir if sumw > 0.0 and rvir > 0.0 else np.nan
    return {
        "status": status,
        "path_flag": path_flag,
        "n_src": float(weights.size),
        "neff_src": float(neff),
        "d_src": metrics["dipole"],
        "q_src": metrics["quadrupole"],
        "a50_src": metrics["a50"],
        "gini_src": metrics["gini"],
        "top10_src": metrics["top10"],
        "r_src_r200": float(r_src),
        "src_dipole_vec": np.asarray(metrics["dipole_vec"], dtype=np.float64),
    }


def cos_between(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 0.0 or nb <= 0.0 or not np.isfinite(na) or not np.isfinite(nb):
        return np.nan
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def compute_escape_source_cache(
    snap: int,
    *,
    force: bool = False,
    max_halos: int | None = None,
    recover_missing_ids: bool = True,
    compute_source: bool = True,
) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out = escape_source_cache_path(snap)
    if out.exists() and not force:
        print(f"[exists] {out}", flush=True)
        return out

    path = catalog_path(snap)
    if not path.exists():
        raise FileNotFoundError(path)

    meta = read_snapshot_meta(snap) if compute_source else None
    fof_handle = h5py.File(fof_path(snap), "r", rdcc_nbytes=128 * 1024 * 1024) if compute_source else None
    fallback_base = Path(SIMPATH_Z_HIGH)
    current_base = simpath_for_snap(snap)
    use_fallback = (
        compute_source
        and current_base.resolve() != fallback_base.resolve()
        and snapshot_path(snap, fallback_base).exists()
        and fof_path(snap, fallback_base).exists()
    )
    fallback_meta = read_snapshot_meta(snap, fallback_base) if use_fallback else None
    fallback_fof_handle = (
        h5py.File(fof_path(snap, fallback_base), "r", rdcc_nbytes=128 * 1024 * 1024) if use_fallback else None
    )
    if use_fallback:
        print(f"[source] snap{snap:03d}: legacy source fallback enabled -> {fallback_base}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as cat:
        fof = fof_handle
        if "map" not in cat or "massive_gid" not in cat:
            raise RuntimeError(f"snap{snap:03d} has no map/massive_gid")
        redshift = float(cat.attrs["Redshift"])
        hubble = float(cat.attrs["HubbleParam"])
        massive_gid = np.asarray(cat["massive_gid"][:], dtype=np.int64)
        if max_halos is not None:
            massive_gid = massive_gid[: int(max_halos)]
        scalar_idx = scalar_indices_for_massive(cat, massive_gid)
        n = massive_gid.size
        source_rows = (
            source_rows_for_gids(cat, massive_gid)
            if compute_source and "stars" in cat
            else np.full(n, -1, dtype=np.int64)
        )

        payload: dict[str, np.ndarray] = {
            "snap": np.asarray(snap, dtype=np.int32),
            "z": np.asarray(redshift, dtype=np.float64),
            "h": np.asarray(hubble, dtype=np.float64),
            "gid": massive_gid,
            "scalar_idx": scalar_idx,
            "log_mhalo": np.log10(np.asarray(cat["M_200"][scalar_idx], dtype=np.float64) * 1.0e10 / hubble),
            "log_mstar": np.log10(np.clip(np.asarray(cat["M_stars"][scalar_idx], dtype=np.float64) * 1.0e10 / hubble, 1.0, None)),
            "log_ndot": np.log10(np.clip(np.asarray(cat["Ndot_int"][scalar_idx], dtype=np.float64), 1.0, None)),
            "fesc": F_ESC_CLOUD * np.clip(np.asarray(cat["f_esc"][scalar_idx], dtype=np.float64), 0.0, 1.0),
            "source_row": source_rows,
            "source_status": np.full(n, -1, dtype=np.int16),
            "source_path_flag": np.full(n, -1, dtype=np.int16),
            "n_src": np.full(n, np.nan, dtype=np.float64),
            "neff_src": np.full(n, np.nan, dtype=np.float64),
            "d_src": np.full(n, np.nan, dtype=np.float64),
            "q_src": np.full(n, np.nan, dtype=np.float64),
            "a50_src": np.full(n, np.nan, dtype=np.float64),
            "gini_src": np.full(n, np.nan, dtype=np.float64),
            "top10_src": np.full(n, np.nan, dtype=np.float64),
            "r_src_r200": np.full(n, np.nan, dtype=np.float64),
            "src_dipole_vec": np.full((n, 3), np.nan, dtype=np.float64),
            "d_esc": np.full(n, np.nan, dtype=np.float64),
            "q_esc": np.full(n, np.nan, dtype=np.float64),
            "a50_esc": np.full(n, np.nan, dtype=np.float64),
            "gini_esc": np.full(n, np.nan, dtype=np.float64),
            "top10_esc": np.full(n, np.nan, dtype=np.float64),
            "esc_dipole_vec": np.full((n, 3), np.nan, dtype=np.float64),
            "cos_esc_src": np.full(n, np.nan, dtype=np.float64),
            "has_gas_fields": np.asarray(gas_fields_available(snap), dtype=bool),
            "has_source_metrics": np.asarray(compute_source, dtype=bool),
        }

        maps = cat["map"]
        for start in range(0, n, MAP_CHUNK):
            stop = min(start + MAP_CHUNK, n)
            map_chunk = F_ESC_CLOUD * np.clip(np.asarray(maps[start:stop], dtype=np.float64), 0.0, None)
            for offset, row_values in enumerate(map_chunk):
                i = start + offset
                metric = angular_metrics(row_values)
                payload["d_esc"][i] = metric["dipole"]
                payload["q_esc"][i] = metric["quadrupole"]
                payload["a50_esc"][i] = metric["a50"]
                payload["gini_esc"][i] = metric["gini"]
                payload["top10_esc"][i] = metric["top10"]
                payload["esc_dipole_vec"][i] = metric["dipole_vec"]
            print(f"[escape] snap{snap:03d}: {stop:,}/{n:,}", flush=True)

        if compute_source:
            assert fof is not None and meta is not None
            for i, gid in enumerate(massive_gid):
                sm = source_metrics(
                    snap,
                    cat,
                    fof,
                    meta,
                    int(gid),
                    int(source_rows[i]),
                    recover_missing_ids=recover_missing_ids,
                    fallback_fof=fallback_fof_handle,
                    fallback_meta=fallback_meta,
                    fallback_base_path=fallback_base if use_fallback else None,
                )
                payload["source_status"][i] = int(sm["status"])
                payload["source_path_flag"][i] = int(sm["path_flag"])
                for key in ("n_src", "neff_src", "d_src", "q_src", "a50_src", "gini_src", "top10_src", "r_src_r200"):
                    payload[key][i] = float(sm[key])
                payload["src_dipole_vec"][i] = np.asarray(sm["src_dipole_vec"], dtype=np.float64)
                payload["cos_esc_src"][i] = cos_between(payload["esc_dipole_vec"][i], payload["src_dipole_vec"][i])
                if (i + 1) % 1000 == 0 or i + 1 == n:
                    ok = int(np.count_nonzero(payload["source_status"][: i + 1] == SOURCE_STATUS_OK))
                    print(f"[source] snap{snap:03d}: {i + 1:,}/{n:,}; ok={ok:,}", flush=True)

    if fof_handle is not None:
        fof_handle.close()
    if fallback_fof_handle is not None:
        fallback_fof_handle.close()

    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)
    return out


def load_escape_source_cache(snap: int) -> dict[str, np.ndarray]:
    path = escape_source_cache_path(snap)
    if not path.exists():
        compute_escape_source_cache(snap)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def dust_to_metal_from_z(z: float) -> float:
    # Same simple high-z DTM convention used in existing raytrace diagnostics.
    return max(0.0, min(0.4, 0.18 / 0.8))


def kappa_912_from_catalog(snap: int) -> float:
    try:
        with h5py.File(catalog_path(snap), "r") as handle:
            if "dust/kappa" not in handle:
                return np.nan
            kappa = np.asarray(handle["dust/kappa"][:], dtype=np.float64)
            if kappa.size == 0:
                return np.nan
            if "frequency/bin_edges_eV" in handle and kappa.size > 1:
                edges = np.asarray(handle["frequency/bin_edges_eV"][:], dtype=np.float64)
                if edges.size == kappa.size + 1:
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    idx = int(np.nanargmin(np.abs(centers - 13.6)))
                    return float(kappa[idx])
            return float(kappa[0])
    except Exception:
        return np.nan


def load_halo_gas(
    snap: int,
    fof: h5py.File,
    meta: SnapshotMeta,
    gid: int,
    *,
    include_dust: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group = fof["Group"]
    gas_offset = int(group["GroupOffsetType"][gid, 0])
    gas_len = int(group["GroupLenType"][gid, 0])
    if gas_len <= 0:
        return np.empty((0, 3)), np.empty(0), np.empty(0)
    center = (np.asarray(group["GroupPos"][gid], dtype=np.float64) % meta.box_code) * meta.a / meta.h
    rvir = float(group["Group_R_Crit200"][gid]) * meta.a / meta.h
    coords = read_gas_field(snap, "IntCoordinates", gas_offset, gas_len).astype(np.float64) * meta.coord_factor
    mass_msun = read_gas_field(snap, "Masses", gas_offset, gas_len).astype(np.float64) * meta.mass_unit_msun
    hii = np.clip(read_gas_field(snap, "HII_Fraction", gas_offset, gas_len).astype(np.float64), 0.0, 1.0)
    dr = minimal_image(coords - center, meta.box_phys_pkpc)
    dist = np.linalg.norm(dr, axis=1)
    keep = (dist <= rvir) & np.isfinite(mass_msun) & (mass_msun > 0.0) & np.isfinite(hii)
    if not np.any(keep):
        return np.empty((0, 3)), np.empty(0), np.empty(0)
    neutral_atoms = mass_msun[keep] * MSUN_G * HYDROGEN_MASSFRAC * (1.0 - hii[keep]) / M_PROTON_G
    dust_mass_g = np.zeros_like(neutral_atoms)
    if include_dust and split_gas_path(snap, "GFM_Metallicity").exists():
        metallicity = read_gas_field(snap, "GFM_Metallicity", gas_offset, gas_len).astype(np.float64)[keep]
        dust_mass_g = mass_msun[keep] * MSUN_G * np.clip(metallicity, 0.0, None)
    return coords[keep], neutral_atoms, dust_mass_g


def source_weighted_los_maps(
    snap: int,
    cat: h5py.File,
    fof: h5py.File,
    meta: SnapshotMeta,
    gid: int,
    source_row: int,
    esc_dipole_vec: np.ndarray,
    *,
    max_sources: int | None,
    min_source_weight_fraction: float,
    recover_missing_ids: bool,
) -> dict[str, float | np.ndarray | int]:
    coords, weights, status = source_positions_for_halo(
        snap, cat, fof, meta, gid, source_row, recover_missing_ids=recover_missing_ids
    )
    if status != SOURCE_STATUS_OK or coords.shape[0] == 0:
        return {"status": status}
    good = np.isfinite(weights) & (weights > 0.0)
    coords = coords[good]
    weights = weights[good]
    if coords.shape[0] == 0 or weights.size == 0:
        return {"status": SOURCE_STATUS_NO_SOURCE}
    order = np.argsort(weights)[::-1]
    total_weight = float(np.sum(weights))
    if max_sources is not None and max_sources > 0:
        keep_n = min(int(max_sources), order.size)
    else:
        keep_n = order.size
    if 0.0 < min_source_weight_fraction < 1.0:
        csum = np.cumsum(weights[order]) / total_weight
        keep_n = min(keep_n, int(np.searchsorted(csum, min_source_weight_fraction, side="left") + 1))
    chosen = order[:keep_n]
    coords = coords[chosen]
    weights = weights[chosen]
    weight_fraction = float(np.sum(weights) / total_weight) if total_weight > 0.0 else np.nan

    gas_coords, neutral_atoms, dust_mass_g = load_halo_gas(snap, fof, meta, gid, include_dust=True)
    if gas_coords.shape[0] == 0:
        return {"status": SOURCE_STATUS_UNMATCHED}

    kappa_912 = kappa_912_from_catalog(snap)
    dtm = dust_to_metal_from_z(float(cat.attrs["Redshift"]))
    trans = np.zeros(N_PIX_MAP, dtype=np.float64)
    trans_dust = np.zeros(N_PIX_MAP, dtype=np.float64)
    source_sum = float(np.sum(weights))
    for coord, weight in zip(coords, weights):
        column_atoms = np.zeros(N_PIX_MAP, dtype=np.float64)
        column_dust = np.zeros(N_PIX_MAP, dtype=np.float64)
        for start in range(0, gas_coords.shape[0], GAS_CHUNK):
            stop = min(start + GAS_CHUNK, gas_coords.shape[0])
            dr = minimal_image(gas_coords[start:stop] - coord, meta.box_phys_pkpc)
            dist2_pkpc = np.sum(dr * dr, axis=1)
            ok = np.isfinite(dist2_pkpc) & (dist2_pkpc > 1.0e-6)
            if not np.any(ok):
                continue
            unit, good = normalize_vectors(dr[ok])
            if not np.any(good):
                continue
            idx_local = np.flatnonzero(ok)[good]
            unit = unit[good]
            pix = np.argmax(unit @ _PIXEL_VECTORS.T, axis=1)
            dist2_cm = dist2_pkpc[idx_local] * KPC_CM * KPC_CM
            area_cm2 = _PIXEL_SOLID_ANGLE * dist2_cm
            column_atoms += np.bincount(
                pix,
                weights=neutral_atoms[start:stop][idx_local] / area_cm2,
                minlength=N_PIX_MAP,
            )
            if np.isfinite(kappa_912):
                column_dust += np.bincount(
                    pix,
                    weights=dtm * dust_mass_g[start:stop][idx_local] / area_cm2,
                    minlength=N_PIX_MAP,
                )
        tau_hi = SIGMA_HI_912 * column_atoms
        tau_dust = kappa_912 * column_dust if np.isfinite(kappa_912) else np.zeros_like(tau_hi)
        trans += weight * np.exp(-np.clip(tau_hi, 0.0, 700.0))
        trans_dust += weight * np.exp(-np.clip(tau_hi + tau_dust, 0.0, 700.0))
    trans = np.divide(trans, source_sum, out=np.zeros_like(trans), where=source_sum > 0.0)
    trans_dust = np.divide(trans_dust, source_sum, out=np.zeros_like(trans_dust), where=source_sum > 0.0)
    tau_eff = -np.log(np.clip(trans, 1.0e-300, 1.0))
    tau_eff_dust = -np.log(np.clip(trans_dust, 1.0e-300, 1.0))

    metrics = angular_metrics(trans)
    metrics_dust = angular_metrics(trans_dust)
    finite_tau = np.isfinite(tau_eff)
    finite_tau_dust = np.isfinite(tau_eff_dust)
    p10 = float(np.nanpercentile(tau_eff[finite_tau], 10.0)) if np.any(finite_tau) else np.nan
    p90 = float(np.nanpercentile(tau_eff[finite_tau], 90.0)) if np.any(finite_tau) else np.nan
    contrast = p90 / max(p10, 1.0e-6) if np.isfinite(p90) and np.isfinite(p10) else np.nan
    return {
        "status": SOURCE_STATUS_OK,
        "n_src_los": int(coords.shape[0]),
        "source_weight_fraction_los": weight_fraction,
        "n_gas_los": int(gas_coords.shape[0]),
        "d_lowtau": metrics["dipole"],
        "q_lowtau": metrics["quadrupole"],
        "fomega_tau_lt1": float(np.nanmean(tau_eff < 1.0)),
        "tau_contrast_p90_p10": contrast,
        "cos_esc_lowtau": cos_between(esc_dipole_vec, np.asarray(metrics["dipole_vec"])),
        "d_lowtau_dust": metrics_dust["dipole"],
        "fomega_taudust_lt1": float(np.nanmean(tau_eff_dust < 1.0)) if np.any(finite_tau_dust) else np.nan,
        "cos_esc_lowtau_dust": cos_between(esc_dipole_vec, np.asarray(metrics_dust["dipole_vec"])),
    }


def compute_los_partial(
    snap: int,
    *,
    task_id: int,
    num_tasks: int,
    force: bool = False,
    max_halos: int | None = None,
    max_sources: int | None = 128,
    min_source_weight_fraction: float = 0.95,
    recover_missing_ids: bool = True,
) -> Path:
    PARTIAL_DIR.mkdir(parents=True, exist_ok=True)
    out = los_partial_path(snap, task_id)
    if out.exists() and not force:
        print(f"[exists] {out}", flush=True)
        return out
    if not gas_fields_available(snap):
        raise RuntimeError(f"snap{snap:03d} has no gas fields for LOS opacity")

    esc = load_escape_source_cache(snap)
    rows = np.arange(esc["gid"].size, dtype=np.int64)
    rows = rows[rows % int(num_tasks) == int(task_id)]
    if max_halos is not None:
        rows = rows[: int(max_halos)]
    n = rows.size
    fields = (
        "d_lowtau",
        "q_lowtau",
        "fomega_tau_lt1",
        "tau_contrast_p90_p10",
        "cos_esc_lowtau",
        "d_lowtau_dust",
        "fomega_taudust_lt1",
        "cos_esc_lowtau_dust",
        "source_weight_fraction_los",
        "n_src_los",
        "n_gas_los",
    )
    payload: dict[str, np.ndarray] = {
        "snap": np.asarray(snap, dtype=np.int32),
        "task_id": np.asarray(task_id, dtype=np.int32),
        "num_tasks": np.asarray(num_tasks, dtype=np.int32),
        "z": np.asarray(esc["z"], dtype=np.float64),
        "gid": np.asarray(esc["gid"][rows], dtype=np.int64),
        "row": rows,
        "los_status": np.full(n, -1, dtype=np.int16),
        "max_sources": np.asarray(-1 if max_sources is None else max_sources, dtype=np.int32),
        "min_source_weight_fraction": np.asarray(min_source_weight_fraction, dtype=np.float64),
    }
    for field in fields:
        dtype = np.float64
        if field in ("n_src_los", "n_gas_los"):
            dtype = np.float64
        payload[field] = np.full(n, np.nan, dtype=dtype)

    meta = read_snapshot_meta(snap)
    with h5py.File(catalog_path(snap), "r", rdcc_nbytes=256 * 1024 * 1024) as cat, h5py.File(
        fof_path(snap), "r", rdcc_nbytes=128 * 1024 * 1024
    ) as fof:
        source_rows = np.asarray(esc["source_row"], dtype=np.int64)
        gids = np.asarray(esc["gid"], dtype=np.int64)
        esc_vec = np.asarray(esc["esc_dipole_vec"], dtype=np.float64)
        for out_i, row in enumerate(rows):
            gid = int(gids[row])
            result = source_weighted_los_maps(
                snap,
                cat,
                fof,
                meta,
                gid,
                int(source_rows[row]),
                esc_vec[row],
                max_sources=max_sources,
                min_source_weight_fraction=min_source_weight_fraction,
                recover_missing_ids=recover_missing_ids,
            )
            payload["los_status"][out_i] = int(result.get("status", SOURCE_STATUS_UNMATCHED))
            for field in fields:
                if field in result:
                    payload[field][out_i] = float(result[field])
            if (out_i + 1) % 10 == 0 or out_i + 1 == n:
                ok = int(np.count_nonzero(payload["los_status"][: out_i + 1] == SOURCE_STATUS_OK))
                print(f"[los] snap{snap:03d} task {task_id}/{num_tasks}: {out_i + 1:,}/{n:,}; ok={ok:,}", flush=True)

    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)
    return out


def merge_los_partials(snap: int, *, force: bool = False) -> Path:
    out = los_merged_path(snap)
    if out.exists() and not force:
        print(f"[exists] {out}", flush=True)
        return out
    parts = sorted(PARTIAL_DIR.glob(f"los_geometry_snap{snap:03d}_task*_v1.npz"))
    if not parts:
        raise FileNotFoundError(f"No LOS partials found for snap{snap:03d}")
    arrays: dict[str, list[np.ndarray]] = {}
    scalar: dict[str, np.ndarray] = {}
    for path in parts:
        with np.load(path, allow_pickle=False) as data:
            for key in data.files:
                arr = data[key]
                if arr.shape == ():
                    scalar.setdefault(key, arr)
                else:
                    arrays.setdefault(key, []).append(arr)
    payload: dict[str, np.ndarray] = dict(scalar)
    for key, chunks in arrays.items():
        payload[key] = np.concatenate(chunks)
    if "gid" in payload:
        order = np.argsort(payload["gid"])
        for key, arr in list(payload.items()):
            if arr.shape != () and arr.shape[0] == order.size:
                payload[key] = arr[order]
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(out)
    print(f"[write] {out} from {len(parts)} partials", flush=True)
    return out


def unit_checks() -> None:
    isotropic = np.ones(N_PIX_MAP)
    single = np.zeros(N_PIX_MAP)
    single[0] = 1.0
    opposite = np.zeros(N_PIX_MAP)
    opposite[0] = 1.0
    opposite[-1] = 1.0
    iso = angular_metrics(isotropic)
    one = angular_metrics(single)
    two = angular_metrics(opposite)
    assert iso["dipole"] < 1.0e-2, iso
    assert iso["gini"] < 1.0e-6, iso
    assert one["dipole"] > 0.9, one
    assert one["gini"] > 0.99, one
    assert one["a50"] <= 1.0 / N_PIX_MAP + 1.0e-12, one
    assert two["quadrupole"] > iso["quadrupole"], two
    print("[unit] angular metric checks passed", flush=True)


def parse_snaps(value: str | None) -> tuple[int, ...]:
    if value is None or value.strip().lower() in {"all", ""}:
        return SNAPSHOTS_WITH_MAPS
    return tuple(int(item) for item in value.replace(",", " ").split())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("escape-source", "los", "merge-los", "unit"), default="escape-source")
    parser.add_argument("--snaps", type=str, default="all", help="Comma/space separated snapshots or 'all'")
    parser.add_argument("--snap", type=int, default=None, help="Single snapshot for LOS mode")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-halos", type=int, default=None, help="Limit halos per snapshot/task for smoke tests")
    parser.add_argument("--max-sources", type=int, default=128, help="Top source cap per halo for LOS; <=0 uses all")
    parser.add_argument("--source-weight-fraction", type=float, default=0.95)
    parser.add_argument("--no-recover-missing-ids", action="store_true")
    parser.add_argument("--escape-only", action="store_true", help="Build only map-derived escape metrics; source columns stay empty.")
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode == "unit":
        unit_checks()
        return

    recover = not args.no_recover_missing_ids
    if args.mode == "escape-source":
        for snap in parse_snaps(args.snaps):
            path = catalog_path(snap)
            if not path.exists():
                print(f"[skip] missing {path}", flush=True)
                continue
            with h5py.File(path, "r") as handle:
                if "map" not in handle or "massive_gid" not in handle:
                    print(f"[skip] snap{snap:03d}: no map/massive_gid", flush=True)
                    continue
            compute_escape_source_cache(
                snap,
                force=args.force,
                max_halos=args.max_halos,
                recover_missing_ids=recover,
                compute_source=not args.escape_only,
            )
    elif args.mode == "los":
        if args.snap is None:
            raise SystemExit("--snap is required for --mode los")
        max_sources = None if args.max_sources <= 0 else int(args.max_sources)
        compute_los_partial(
            args.snap,
            task_id=args.task_id,
            num_tasks=args.num_tasks,
            force=args.force,
            max_halos=args.max_halos,
            max_sources=max_sources,
            min_source_weight_fraction=args.source_weight_fraction,
            recover_missing_ids=recover,
        )
    elif args.mode == "merge-los":
        snaps = (args.snap,) if args.snap is not None else parse_snaps(args.snaps)
        for snap in snaps:
            merge_los_partials(int(snap), force=args.force)


if __name__ == "__main__":
    main()
