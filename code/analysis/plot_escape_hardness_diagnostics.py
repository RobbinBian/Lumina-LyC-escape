#!/usr/bin/env python3
"""
Global escape-fraction and escaped-spectrum hardness diagnostics.

The full catalogs contain scalar total LyC escape fractions for every halo.
Strict spectral hardness ratios require the fine energy-bin photon rates, which
are stored for the massive spectral subsample only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import plot_sphinx_style_diagnostics as sphinx


HEI_EDGE_EV = 24.59
TARGET_Z = 6.0
MIN_BIN_COUNT = 8
MIN_EVOLUTION_N = 100
MIN_MULTI_Z_N = 1
MIN_MULTI_BIN_COUNT = 1
HARDNESS_CACHE = sphinx.CACHE_DIR / "escape_hardness_massive_spectral_v3.npz"
FULL_COLUMN_INDEX_THRESHOLD = 20_000
INDEX_SLICE_SPAN_THRESHOLD = 5_000_000
COMPUTE_ZSTAR_RELATION = True

PROPERTY_KEYS = ("mhalo", "mstar", "sfr", "ssfr200", "sigma_gas_vir", "ngas_mean", "zstar_lyc")

COL_FULL = "#111111"
COL_MASSIVE = "#d9483b"
COL_HARD = "#1f5fbf"
COL_INT = "0.45"


@dataclass(frozen=True)
class MassiveSnapData:
    snap: int
    z: float
    idx: np.ndarray
    ndot_int: np.ndarray
    ndot_esc: np.ndarray
    ndot_int_hard: np.ndarray
    ndot_esc_hard: np.ndarray
    logs: dict[str, np.ndarray]


def prop_by_key(key: str) -> sphinx.PropertySpec:
    for prop in sphinx.PROPERTIES:
        if prop.key == key:
            return prop
    raise KeyError(key)


def catalog_path(snap: int) -> Path:
    return sphinx.CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def scalar_indices_for_massive(handle: h5py.File) -> np.ndarray:
    gid_ds = handle["gid"]
    massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
    if massive_gid.size == 0:
        return np.zeros(0, dtype=np.int64)

    order = np.argsort(massive_gid)
    targets = massive_gid[order]
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    chunk_size = 1_000_000
    last_gid = None

    for start in range(0, int(gid_ds.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(gid_ds.shape[0]))
        gids = np.asarray(gid_ds[start:stop], dtype=np.int64)
        if gids.size == 0:
            continue
        if last_gid is not None and gids[0] < last_gid:
            raise RuntimeError("gid dataset is not globally sorted")
        if gids.size > 1 and not np.all(gids[1:] >= gids[:-1]):
            raise RuntimeError("gid dataset is not sorted within chunk")
        last_gid = int(gids[-1])

        lo = int(np.searchsorted(targets, gids[0], side="left"))
        hi = int(np.searchsorted(targets, gids[-1], side="right"))
        if hi > lo:
            loc = np.searchsorted(gids, targets[lo:hi])
            ok = (loc < gids.size) & (gids[loc] == targets[lo:hi])
            target_pos = np.arange(lo, hi, dtype=np.int64)[ok]
            matched_sorted[target_pos] = start + loc[ok]
        if last_gid >= int(targets[-1]):
            break

    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    idx = matched_sorted[unsort]
    if np.any(idx < 0):
        missing = int(np.count_nonzero(idx < 0))
        raise RuntimeError(f"Could not match {missing} massive_gid entries")
    return idx


def read_indexed_float(handle: h5py.File, name: str, idx: np.ndarray) -> np.ndarray:
    dataset = handle[name]
    if idx.size == 0:
        return np.zeros(0, dtype=np.float64)
    if np.all(idx[1:] >= idx[:-1]):
        lo = int(idx[0])
        hi = int(idx[-1]) + 1
        if hi - lo <= INDEX_SLICE_SPAN_THRESHOLD:
            values = np.asarray(dataset[lo:hi], dtype=np.float64)
            return values[idx - lo]
    if idx.size >= FULL_COLUMN_INDEX_THRESHOLD:
        values = np.asarray(dataset[:], dtype=np.float64)
        return values[idx]
    return np.asarray(dataset[idx], dtype=np.float64)


def read_massive_property_logs(handle: h5py.File, idx: np.ndarray) -> dict[str, np.ndarray]:
    z = float(handle.attrs["Redshift"])
    h = float(handle.attrs["HubbleParam"])
    mass_unit = 1.0e10 / h

    mhalo = read_indexed_float(handle, "M_200", idx) * mass_unit
    mstar = read_indexed_float(handle, "M_stars", idx) * mass_unit
    mgas = read_indexed_float(handle, "M_gas", idx) * mass_unit
    rvir = read_indexed_float(handle, "R_200", idx) / h / (1.0 + z)
    sfr = read_indexed_float(handle, "SFR_200", idx)

    area_vir = np.pi * rvir**2
    sigma_gas = np.divide(
        mgas,
        area_vir,
        out=np.full_like(mgas, np.nan),
        where=area_vir > 0.0,
    )
    rvir_cm = rvir * sphinx.KPC_CM
    volume_cm3 = (4.0 / 3.0) * np.pi * rvir_cm**3
    ngas = np.divide(
        mgas * sphinx.MSUN_G,
        volume_cm3 * sphinx.M_PROTON_G,
        out=np.full_like(mgas, np.nan),
        where=volume_cm3 > 0.0,
    )

    out = {}
    for key, arr in (
        ("mhalo", mhalo),
        ("mstar", mstar),
        ("sfr", sfr),
        ("sigma_gas_vir", sigma_gas),
        ("ngas_mean", ngas),
    ):
        vals = np.full_like(arr, np.nan, dtype=np.float64)
        ok = np.isfinite(arr) & (arr > 0.0)
        vals[ok] = np.log10(arr[ok])
        out[key] = vals
    ssfr = np.full_like(sfr, np.nan, dtype=np.float64)
    ok_ssfr = np.isfinite(sfr) & np.isfinite(mstar) & (sfr > 0.0) & (mstar > 0.0)
    ssfr[ok_ssfr] = np.log10(sfr[ok_ssfr] / mstar[ok_ssfr] * 1.0e9)
    out["ssfr200"] = ssfr
    return out


def star_table_indices_for_gids(handle: h5py.File, gids: np.ndarray) -> np.ndarray:
    out = np.full(gids.size, -1, dtype=np.int64)
    if gids.size == 0 or "stars" not in handle or "gid" not in handle["stars"]:
        return out

    order = np.argsort(gids)
    targets = np.asarray(gids[order], dtype=np.int64)
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    gid_ds = handle["stars/gid"]
    chunk_size = 1_000_000
    matched = 0

    for start in range(0, int(gid_ds.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(gid_ds.shape[0]))
        chunk = np.asarray(gid_ds[start:stop], dtype=np.int64)
        pos = np.searchsorted(targets, chunk)
        in_range = pos < targets.size
        if not np.any(in_range):
            continue
        pos_in = pos[in_range]
        chunk_in = chunk[in_range]
        hit = targets[pos_in] == chunk_in
        if not np.any(hit):
            continue
        target_pos = pos_in[hit]
        was_missing = matched_sorted[target_pos] < 0
        matched_sorted[target_pos] = start + np.nonzero(in_range)[0][hit]
        matched += int(np.count_nonzero(was_missing))
        if matched >= targets.size:
            break

    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    return matched_sorted[unsort]


def lyc_weighted_zstar_log_for_gids(handle: h5py.File, snap: int, gids: np.ndarray) -> np.ndarray:
    out = np.full(gids.size, np.nan, dtype=np.float64)
    required = ("stars/gid", "stars/offset", "stars/Ndot_int")
    if gids.size == 0 or any(key not in handle for key in required):
        return out

    pt4_path = sphinx.parttype4_path(snap)
    fof = sphinx.fof_path(snap)
    snap_file = sphinx.snapshot_path(snap)
    if pt4_path is None or not fof.exists() or not snap_file.exists():
        print(f"  [skip zstar] snap{snap:03d}: missing FoF/snapshot/PartType4 inputs", flush=True)
        return out

    star_rows = star_table_indices_for_gids(handle, np.asarray(gids, dtype=np.int64))
    valid = star_rows >= 0
    if not np.any(valid):
        print(f"  [skip zstar] snap{snap:03d}: could not match massive gids in stars/gid", flush=True)
        return out
    if np.count_nonzero(~valid):
        print(f"  [zstar] snap{snap:03d}: missing {np.count_nonzero(~valid):,}/{gids.size:,} massive gids", flush=True)

    source_offsets = np.asarray(handle["stars/offset"][:], dtype=np.int64)
    n_weight = int(handle["stars/Ndot_int"].shape[0])
    n_source = min(int(source_offsets[-1]), n_weight)
    if n_source <= 0:
        return out

    valid_original = np.nonzero(valid)[0]
    gids_valid = np.asarray(gids[valid], dtype=np.int64)
    rows_valid = star_rows[valid]
    ok_row = rows_valid + 1 < source_offsets.size
    if not np.any(ok_row):
        return out
    valid_original = valid_original[ok_row]
    gids_valid = gids_valid[ok_row]
    rows_valid = rows_valid[ok_row]

    order = np.argsort(gids_valid)
    gids_s = gids_valid[order]
    rows_s = rows_valid[order]
    original_s = valid_original[order]
    starts_s = np.minimum(source_offsets[rows_s], n_source)
    stops_s = np.minimum(source_offsets[rows_s + 1], n_source)
    counts_s = np.maximum(stops_s - starts_s, 0).astype(np.int64)
    total_source = int(np.sum(counts_s))
    if total_source <= 0:
        return out

    print(
        f"  [zstar-fof] snap{snap:03d}: {gids_s.size:,} massive halos / {total_source:,} source stars",
        flush=True,
    )
    box_code, a_over_h, int_scale = sphinx.coord_scalars(snap)
    box_phys_kpc = box_code * a_over_h
    coord_factor = int_scale * a_over_h

    processed = 0
    matched_source = 0
    with h5py.File(fof, "r", rdcc_nbytes=256 * 1024 * 1024) as fg, h5py.File(
        pt4_path, "r", rdcc_nbytes=512 * 1024 * 1024
    ) as pt4:
        len_ds = fg["Group/GroupLenType"]
        off_ds = fg["Group/GroupOffsetType"]
        pos_ds = fg["Group/GroupPos"]
        r200_ds = fg["Group/Group_R_Crit200"]
        coord_ds = pt4["IntCoordinates"]
        aform_ds = pt4["GFM_StellarFormationTime"]
        z_ds = pt4["GFM_Metallicity"]

        cat_pos = 0
        last_report = 0
        gid_stop = int(gids_s[-1]) + 1
        while cat_pos < gids_s.size:
            gid0 = int(gids_s[cat_pos])
            gid1 = sphinx.choose_gid_window(len_ds, off_ds, gid0, gid_stop)
            cat_stop = int(np.searchsorted(gids_s, gid1, side="left"))
            if cat_stop <= cat_pos:
                cat_stop = cat_pos + 1
                gid1 = int(gids_s[cat_stop - 1]) + 1

            counts = counts_s[cat_pos:cat_stop]
            source_count = int(np.sum(counts))
            if source_count == 0:
                cat_pos = cat_stop
                continue

            group_lens = np.asarray(len_ds[gid0:gid1, 4], dtype=np.int64)
            group_offsets = np.asarray(off_ds[gid0:gid1, 4], dtype=np.int64)
            if group_lens.size == 0 or not np.any(group_lens > 0):
                cat_pos = cat_stop
                continue

            nonzero = group_lens > 0
            star_min = int(np.min(group_offsets[nonzero]))
            star_max = int(np.max(group_offsets[nonzero] + group_lens[nonzero]))
            star_idx = np.arange(star_min, star_max, dtype=np.int64)
            group_end = group_offsets + group_lens
            owner = np.searchsorted(group_offsets, star_idx, side="right") - 1
            owner_safe = np.minimum(owner, group_lens.size - 1)
            owned = (owner >= 0) & (owner < group_lens.size) & (star_idx < group_end[owner_safe])
            selected_local = np.zeros(group_lens.size, dtype=bool)
            local_gid = (gids_s[cat_pos:cat_stop] - gid0).astype(np.int64)
            in_window = (local_gid >= 0) & (local_gid < group_lens.size)
            selected_local[local_gid[in_window]] = True

            aform = np.asarray(aform_ds[star_min:star_max])
            candidate = owned & selected_local[owner_safe] & (aform > 0.0)
            if not np.any(candidate):
                print(f"    [zstar-fof] snap{snap:03d}: no reconstructed stars for gids {gid0}:{gid1}", flush=True)
                cat_pos = cat_stop
                continue

            owner_c = owner_safe[candidate]
            coord_window = np.asarray(coord_ds[star_min:star_max])
            z_window = np.asarray(z_ds[star_min:star_max], dtype=np.float64)
            coords = coord_window[candidate].astype(np.float64) * coord_factor
            centers = (np.asarray(pos_ds[gid0:gid1]) % box_code) * a_over_h
            r200 = np.asarray(r200_ds[gid0:gid1], dtype=np.float64) * a_over_h
            dr = coords - centers[owner_c]
            dr -= box_phys_kpc * np.round(dr / box_phys_kpc)
            in_r200 = np.linalg.norm(dr, axis=1) < r200[owner_c]
            z_selected = z_window[candidate][in_r200]
            owner_selected = owner_c[in_r200]

            source_start = int(np.min(starts_s[cat_pos:cat_stop][counts > 0]))
            source_stop = int(np.max(stops_s[cat_pos:cat_stop][counts > 0]))
            weight_block = np.asarray(handle["stars/Ndot_int"][source_start:source_stop], dtype=np.float64)

            left = np.searchsorted(owner_selected, local_gid, side="left")
            right = np.searchsorted(owner_selected, local_gid, side="right")
            mismatch = 0
            filled = 0
            starts_win = starts_s[cat_pos:cat_stop]
            stops_win = stops_s[cat_pos:cat_stop]
            original_win = original_s[cat_pos:cat_stop]
            for i, (start, stop, count) in enumerate(zip(starts_win, stops_win, counts)):
                if count <= 0 or stop <= start:
                    continue
                z_i = z_selected[int(left[i]) : int(right[i])]
                if z_i.size != int(count):
                    mismatch += 1
                    continue
                weights_i = weight_block[int(start - source_start) : int(stop - source_start)]
                good = np.isfinite(weights_i) & (weights_i > 0.0) & np.isfinite(z_i) & (z_i > 0.0)
                sum_w = float(np.sum(weights_i[good]))
                if sum_w <= 0.0:
                    continue
                z_lyc = float(np.sum(weights_i[good] * z_i[good]) / sum_w)
                z_solar = z_lyc / sphinx.SOLAR_Z
                if np.isfinite(z_solar) and z_solar > 0.0:
                    out[int(original_win[i])] = np.log10(z_solar)
                    matched_source += int(count)
                    filled += 1

            if mismatch:
                print(
                    f"    [zstar-fof] snap{snap:03d}: skipped {mismatch:,}/{counts.size:,} "
                    f"halos with source-count mismatch in gids {gid0}:{gid1}",
                    flush=True,
                )
            processed = cat_stop
            cat_pos = cat_stop
            if processed == gids_s.size or processed - last_report >= 5_000:
                print(
                    f"    [zstar-fof] snap{snap:03d}: {processed:,}/{gids_s.size:,} halos; "
                    f"{matched_source:,}/{total_source:,} source stars",
                    flush=True,
                )
                last_report = processed

    good_halo = int(np.count_nonzero(np.isfinite(out)))
    print(f"  [zstar-fof] snap{snap:03d}: filled {good_halo:,}/{gids.size:,} halos", flush=True)
    return out


def lyc_weighted_zstar_log_for_indices(handle: h5py.File, snap: int, idx: np.ndarray) -> np.ndarray:
    out = np.full(idx.size, np.nan, dtype=np.float64)
    if idx.size == 0 or "stars" not in handle or "particle_ids" not in handle["stars"]:
        return out

    offsets = np.asarray(handle["stars/offset"][:], dtype=np.int64)
    if offsets.size <= int(np.max(idx)) + 1:
        return out

    n_source = min(
        int(offsets[-1]),
        int(handle["stars/particle_ids"].shape[0]),
        int(handle["stars/Ndot_int"].shape[0]),
    )
    if n_source <= 0:
        return out

    starts = np.minimum(offsets[idx], n_source)
    stops = np.minimum(offsets[idx + 1], n_source)
    counts = np.maximum(stops - starts, 0)
    total = int(np.sum(counts))
    if total <= 0:
        return out

    source_ids = np.empty(total, dtype=np.uint64)
    source_weight = np.empty(total, dtype=np.float64)
    local_offsets = np.zeros(idx.size + 1, dtype=np.int64)
    np.cumsum(counts, out=local_offsets[1:])
    for i, (start, stop) in enumerate(zip(starts, stops)):
        if stop <= start:
            continue
        lo = int(local_offsets[i])
        hi = int(local_offsets[i + 1])
        source_ids[lo:hi] = np.asarray(handle["stars/particle_ids"][start:stop], dtype=np.uint64)
        source_weight[lo:hi] = np.asarray(handle["stars/Ndot_int"][start:stop], dtype=np.float64)

    pt4_path = sphinx.parttype4_path(snap)
    if pt4_path is None:
        print(f"  [skip zstar] snap{snap:03d}: missing PartType4", flush=True)
        return out

    order = np.argsort(source_ids)
    sorted_ids = source_ids[order]
    source_z = np.full(total, np.nan, dtype=np.float32)
    matched = 0
    with h5py.File(pt4_path, "r", rdcc_nbytes=256 * 1024 * 1024) as pt4:
        if "ParticleIDs" not in pt4 or "GFM_Metallicity" not in pt4:
            return out
        star_ids_ds = pt4["ParticleIDs"]
        star_z_ds = pt4["GFM_Metallicity"]
        n_star = int(star_ids_ds.shape[0])
        for start in range(0, n_star, sphinx.STAR_MATCH_CHUNK):
            stop = min(start + sphinx.STAR_MATCH_CHUNK, n_star)
            star_ids = np.asarray(star_ids_ds[start:stop], dtype=np.uint64)
            pos = np.searchsorted(sorted_ids, star_ids)
            ok = (pos < total) & (sorted_ids[np.clip(pos, 0, total - 1)] == star_ids)
            if not np.any(ok):
                continue
            source_pos = order[pos[ok]]
            source_z[source_pos] = np.asarray(star_z_ds[start:stop], dtype=np.float32)[ok]
            matched += int(np.count_nonzero(ok))
            if matched >= total:
                break

    good = (
        np.isfinite(source_weight)
        & (source_weight > 0.0)
        & np.isfinite(source_z)
        & (source_z > 0.0)
    )
    weighted = np.where(good, source_weight, 0.0)
    weighted_z = np.where(good, source_weight * source_z.astype(np.float64), 0.0)
    nonempty = counts > 0
    starts_local = local_offsets[:-1][nonempty]
    sum_w = np.zeros(idx.size, dtype=np.float64)
    sum_wz = np.zeros(idx.size, dtype=np.float64)
    if starts_local.size:
        sum_w[nonempty] = np.add.reduceat(weighted, starts_local)
        sum_wz[nonempty] = np.add.reduceat(weighted_z, starts_local)
    z_lyc = np.divide(sum_wz, sum_w, out=np.full(idx.size, np.nan, dtype=np.float64), where=sum_w > 0.0)
    z_solar = z_lyc / sphinx.SOLAR_Z
    ok = np.isfinite(z_solar) & (z_solar > 0.0)
    out[ok] = np.log10(z_solar[ok])
    print(f"  [zstar] snap{snap:03d}: matched {matched:,}/{total:,} source stars", flush=True)
    return out


def read_massive_snap(snap: int) -> MassiveSnapData | None:
    path = catalog_path(snap)
    if not path.exists():
        return None
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        if "bin_Ndot" not in handle or "bin_f_esc" not in handle or "massive_gid" not in handle:
            return None
        z = float(handle.attrs["Redshift"])
        massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
        idx = scalar_indices_for_massive(handle)
        if idx.size == 0:
            return None

        edges = np.asarray(handle["bin_edges_eV"], dtype=np.float64)
        hard = edges[:-1] >= HEI_EDGE_EV
        ndot_bin = np.asarray(handle["bin_Ndot"], dtype=np.float64)
        fesc_bin = np.clip(np.asarray(handle["bin_f_esc"], dtype=np.float64), 0.0, None)
        ndot_esc_bin = ndot_bin * fesc_bin * sphinx.F_ESC_CLOUD

        ndot_int = np.sum(ndot_bin, axis=1)
        ndot_esc = np.sum(ndot_esc_bin, axis=1)
        ndot_int_hard = np.sum(ndot_bin[:, hard], axis=1)
        ndot_esc_hard = np.sum(ndot_esc_bin[:, hard], axis=1)
        logs = read_massive_property_logs(handle, idx)
        if COMPUTE_ZSTAR_RELATION:
            logs["zstar_lyc"] = lyc_weighted_zstar_log_for_gids(handle, snap, massive_gid)
        else:
            logs["zstar_lyc"] = np.full(idx.size, np.nan, dtype=np.float64)
    return MassiveSnapData(snap, z, idx, ndot_int, ndot_esc, ndot_int_hard, ndot_esc_hard, logs)


def build_massive_cache() -> dict[str, np.ndarray]:
    sphinx.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {"snaps": np.asarray(sphinx.SNAPS, dtype=np.int32)}
    for snap in sphinx.SNAPS:
        data = read_massive_snap(int(snap))
        if data is None:
            continue
        prefix = f"snap{data.snap:03d}"
        print(f"[read] {prefix} massive spectral N={data.idx.size:,}", flush=True)
        payload[f"{prefix}_z"] = np.asarray(data.z, dtype=np.float64)
        payload[f"{prefix}_n_massive"] = np.asarray(data.idx.size, dtype=np.int64)
        payload[f"{prefix}_ndot_int"] = data.ndot_int
        payload[f"{prefix}_ndot_esc"] = data.ndot_esc
        payload[f"{prefix}_ndot_int_hard"] = data.ndot_int_hard
        payload[f"{prefix}_ndot_esc_hard"] = data.ndot_esc_hard
        for key, vals in data.logs.items():
            payload[f"{prefix}_{key}_log"] = vals

    tmp = HARDNESS_CACHE.with_name(f"{HARDNESS_CACHE.stem}.tmp{HARDNESS_CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(HARDNESS_CACHE)
    print(f"[write] {HARDNESS_CACHE}", flush=True)
    return payload


def load_massive_cache(force: bool = False) -> dict[str, np.ndarray]:
    if not force and HARDNESS_CACHE.exists():
        with np.load(HARDNESS_CACHE, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    return build_massive_cache()


def full_catalog_global_fesc(stats: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    for snap in np.asarray(stats["snaps"], dtype=int):
        key = f"snap{snap:03d}_mhalo_int_hist"
        if key not in stats:
            continue
        int_sum = float(np.sum(stats[key]))
        esc_sum = float(np.sum(stats[f"snap{snap:03d}_mhalo_esc_hist"]))
        if int_sum > 0.0:
            rows.append((float(stats[f"snap{snap:03d}_z"]), esc_sum / int_sum))
    rows.sort(reverse=True)
    return np.asarray([row[0] for row in rows]), np.asarray([row[1] for row in rows])


def massive_global_rows(cache: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    rows = []
    for snap in np.asarray(cache["snaps"], dtype=int):
        prefix = f"snap{snap:03d}"
        if f"{prefix}_ndot_int" not in cache:
            continue
        int_sum = float(np.sum(cache[f"{prefix}_ndot_int"]))
        esc_sum = float(np.sum(cache[f"{prefix}_ndot_esc"]))
        int_hard = float(np.sum(cache[f"{prefix}_ndot_int_hard"]))
        esc_hard = float(np.sum(cache[f"{prefix}_ndot_esc_hard"]))
        rows.append(
            (
                float(cache[f"{prefix}_z"]),
                int(cache[f"{prefix}_n_massive"]),
                esc_sum / int_sum if int_sum > 0.0 else np.nan,
                esc_hard / esc_sum if esc_sum > 0.0 else np.nan,
                int_hard / int_sum if int_sum > 0.0 else np.nan,
            )
        )
    rows.sort(reverse=True)
    return {
        "z": np.asarray([row[0] for row in rows]),
        "n": np.asarray([row[1] for row in rows], dtype=int),
        "fesc": np.asarray([row[2] for row in rows]),
        "hard_esc": np.asarray([row[3] for row in rows]),
        "hard_int": np.asarray([row[4] for row in rows]),
    }


def plot_global_evolution(stats: dict[str, np.ndarray], cache: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    z_full, fesc_full = full_catalog_global_fesc(stats)
    rows = massive_global_rows(cache)

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.20))
    ax, axh = axes

    ax.plot(z_full, fesc_full, color=COL_FULL, lw=1.75, marker="o", ms=2.8, label="full catalog")
    stable = rows["n"] >= MIN_EVOLUTION_N
    ax.plot(
        rows["z"][stable],
        rows["fesc"][stable],
        color=COL_MASSIVE,
        lw=1.55,
        marker="s",
        ms=2.8,
        label=rf"massive spectral sample ($N\geq{MIN_EVOLUTION_N}$)",
    )
    ax.set_ylabel(r"$\sum\dot N_{\rm esc}(>13.6{\rm\,eV})/\sum\dot N_{\rm int}(>13.6{\rm\,eV})$")
    ax.set_ylim(0.0, max(0.20, 1.15 * float(np.nanmax(fesc_full))))

    axh.plot(
        rows["z"][stable],
        rows["hard_esc"][stable],
        color=COL_HARD,
        lw=1.75,
        marker="s",
        ms=2.8,
        label=r"escaped",
    )
    axh.plot(
        rows["z"][stable],
        rows["hard_int"][stable],
        color=COL_INT,
        lw=1.25,
        ls="--",
        marker="o",
        ms=2.4,
        label=r"intrinsic",
    )
    axh.set_ylabel(r"$\sum\dot N(>24.59{\rm\,eV})/\sum\dot N(>13.6{\rm\,eV})$")
    axh.set_ylim(0.12, 0.30)

    for axis in axes:
        axis.set_xlim(max(float(np.nanmax(z_full)), float(np.nanmax(rows["z"]))) + 0.35, 4.45)
        axis.set_xlabel("Redshift")
        axis.grid(True, which="major", color="0.84", lw=0.42)
        axis.tick_params(which="both", direction="in", top=True, right=True)

    ax.legend(loc="upper left", handlelength=2.0)
    axh.legend(loc="lower left", handlelength=2.0)
    axh.text(
        0.05,
        0.94,
        rf"HeI edge = {HEI_EDGE_EV:.2f} eV",
        transform=axh.transAxes,
        ha="left",
        va="top",
        fontsize=7.0,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0},
    )

    fig.subplots_adjust(left=0.105, right=0.975, bottom=0.17, top=0.960, wspace=0.36)
    out = sphinx.OUT_DIR / "fig07m_global_escape_hardness_evolution.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def select_snap_nearest_z(cache: dict[str, np.ndarray], target_z: float = TARGET_Z) -> int:
    rows = []
    for snap in np.asarray(cache["snaps"], dtype=int):
        key = f"snap{snap:03d}_z"
        if key in cache and f"snap{snap:03d}_ndot_int" in cache:
            rows.append((abs(float(cache[key]) - target_z), int(snap)))
    if not rows:
        raise RuntimeError("No massive spectral snapshots found")
    return min(rows)[1]


def select_multi_z_snaps(cache: dict[str, np.ndarray], min_n: int = MIN_MULTI_Z_N) -> list[int]:
    rows = []
    for snap in np.asarray(cache["snaps"], dtype=int):
        prefix = f"snap{snap:03d}"
        if f"{prefix}_z" not in cache or f"{prefix}_ndot_int" not in cache:
            continue
        n = int(cache.get(f"{prefix}_n_massive", np.asarray(0)))
        if n >= min_n:
            rows.append((float(cache[f"{prefix}_z"]), int(snap)))
    rows.sort(reverse=True)
    return [snap for _, snap in rows]


def property_log_xlim_for_snaps(
    cache: dict[str, np.ndarray],
    snaps: list[int],
    key: str,
    prop: sphinx.PropertySpec,
) -> tuple[float, float]:
    values = []
    for snap in snaps:
        x_key = f"snap{snap:03d}_{key}_log"
        if x_key not in cache:
            continue
        x = np.asarray(cache[x_key], dtype=float)
        x = x[np.isfinite(x)]
        if x.size:
            values.append(x)
    if not values:
        return sphinx.PLOT_XLIM_LOG.get(key, (prop.edges[0], prop.edges[-1]))

    x = np.concatenate(values)
    lo = float(np.nanmin(x))
    hi = float(np.nanmax(x))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return sphinx.PLOT_XLIM_LOG.get(key, (prop.edges[0], prop.edges[-1]))
    if np.isclose(lo, hi):
        lo -= 0.3
        hi += 0.3
    span = hi - lo
    pad = max(0.08, 0.06 * span)
    return max(float(prop.edges[0]), lo - pad), min(float(prop.edges[-1]), hi + pad)


def padded_ylim(values: list[np.ndarray], floor: float, ceiling: float) -> tuple[float, float]:
    finite = [np.asarray(v, dtype=float)[np.isfinite(v)] for v in values if np.asarray(v).size]
    finite = [v for v in finite if v.size]
    if not finite:
        return floor, ceiling
    y = np.concatenate(finite)
    lo = float(np.nanmin(y))
    hi = float(np.nanmax(y))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return floor, ceiling
    if np.isclose(lo, hi):
        lo -= 0.02
        hi += 0.02
    span = hi - lo
    pad = max(0.01, 0.08 * span)
    return max(floor, lo - pad), min(ceiling, hi + pad)


def robust_padded_ylim(
    values: list[np.ndarray],
    floor: float,
    ceiling: float,
    qlo: float = 2.0,
    qhi: float = 98.0,
) -> tuple[float, float]:
    finite = [np.asarray(v, dtype=float)[np.isfinite(v)] for v in values if np.asarray(v).size]
    finite = [v for v in finite if v.size]
    if not finite:
        return floor, ceiling
    y = np.concatenate(finite)
    lo, hi = np.nanpercentile(y, [qlo, qhi])
    lo = float(lo)
    hi = float(hi)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return floor, ceiling
    if np.isclose(lo, hi):
        lo -= 0.02
        hi += 0.02
    span = hi - lo
    pad = max(0.006, 0.08 * span)
    return max(floor, lo - pad), min(ceiling, hi + pad)


def multi_z_min_bin_count(n_obj: int) -> int:
    if n_obj < 20:
        return 1
    if n_obj < 100:
        return 3
    return min(30, max(6, int(round(0.005 * n_obj))))


def multi_z_smooth_window(n_obj: int) -> int:
    if n_obj < 20:
        return 1
    if n_obj < 100:
        return 3
    return 5


def smooth_binned_ratio(ratio: np.ndarray, count: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return ratio
    out = np.full_like(ratio, np.nan, dtype=np.float64)
    half = window // 2
    finite = np.flatnonzero(np.isfinite(ratio))
    for i in finite:
        lo = max(0, int(i) - half)
        hi = min(ratio.size, int(i) + half + 1)
        ok = np.isfinite(ratio[lo:hi]) & np.isfinite(count[lo:hi]) & (count[lo:hi] > 0.0)
        if np.count_nonzero(ok) >= 2:
            out[i] = np.average(ratio[lo:hi][ok], weights=count[lo:hi][ok])
        else:
            out[i] = ratio[i]
    return out


def binned_ratio(
    x: np.ndarray,
    num: np.ndarray,
    den: np.ndarray,
    edges: np.ndarray,
    min_count: int = MIN_BIN_COUNT,
) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(x) & np.isfinite(num) & np.isfinite(den) & (den > 0.0)
    ok &= (x >= edges[0]) & (x <= edges[-1])
    count = np.histogram(x[ok], bins=edges)[0].astype(np.float64)
    num_hist = np.histogram(x[ok], bins=edges, weights=num[ok])[0]
    den_hist = np.histogram(x[ok], bins=edges, weights=den[ok])[0]
    ratio = np.divide(num_hist, den_hist, out=np.full_like(num_hist, np.nan), where=den_hist > 0.0)
    ratio[count < min_count] = np.nan
    return ratio, count


def plot_property_relations(cache: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    snap = select_snap_nearest_z(cache)
    prefix = f"snap{snap:03d}"
    z = float(cache[f"{prefix}_z"])
    ndot_int = np.asarray(cache[f"{prefix}_ndot_int"], dtype=float)
    ndot_esc = np.asarray(cache[f"{prefix}_ndot_esc"], dtype=float)
    ndot_esc_hard = np.asarray(cache[f"{prefix}_ndot_esc_hard"], dtype=float)

    fig, axes = plt.subplots(2, len(PROPERTY_KEYS), figsize=(13.15, 4.55), sharey="row")
    fesc_values: list[np.ndarray] = []
    hard_values: list[np.ndarray] = []

    for col, key in enumerate(PROPERTY_KEYS):
        prop = prop_by_key(key)
        centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        xplot = 10.0**centers
        xlim = property_log_xlim_for_snaps(cache, [snap], key, prop)
        x = np.asarray(cache[f"{prefix}_{key}_log"], dtype=float)

        ax = axes[0, col]
        axh = axes[1, col]
        has_values = np.any(np.isfinite(x))
        if has_values:
            fesc, count = binned_ratio(x, ndot_esc, ndot_int, prop.edges)
            hard, _ = binned_ratio(x, ndot_esc_hard, ndot_esc, prop.edges)
            fesc_values.append(fesc[np.isfinite(fesc)])
            hard_values.append(hard[np.isfinite(hard)])
            ax.plot(xplot, fesc, color=COL_MASSIVE, lw=1.45)
            axh.plot(xplot, hard, color=COL_HARD, lw=1.45)
        else:
            for axis in (ax, axh):
                axis.text(
                    0.50,
                    0.50,
                    "requires\nper-halo\n$Z_\\star$ cache",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="0.40",
                )

        for axis in (ax, axh):
            axis.set_xscale("log")
            axis.set_xlim(10.0**xlim[0], 10.0**xlim[1])
            axis.grid(True, which="major", color="0.84", lw=0.38)
            axis.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(labelbottom=False)
        axh.set_xlabel(prop.label)
        ax.text(
            0.08,
            0.88,
            prop.cache_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
        )

    axes[0, 0].set_ylabel(r"Halo $f_{\rm esc}$")
    axes[1, 0].set_ylabel(r"Escaped hardness $H_{\rm esc}$")
    axes[0, 0].set_ylim(*padded_ylim(fesc_values, 0.0, 0.22))
    axes[1, 0].set_ylim(*padded_ylim(hard_values, 0.16, 0.32))
    axes[0, 0].legend(
        handles=[Line2D([0], [0], color=COL_MASSIVE, lw=1.45, label=r"$f_{\rm esc}$")],
        loc="lower left",
        fontsize=6.6,
        handlelength=1.8,
    )
    axes[1, 0].legend(
        handles=[Line2D([0], [0], color=COL_HARD, lw=1.45, label=r"escaped hardness")],
        loc="lower left",
        fontsize=6.6,
        handlelength=1.8,
    )
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.16, top=0.970, hspace=0.08, wspace=0.12)
    out = sphinx.OUT_DIR / "fig07n_escape_hardness_vs_properties_z6.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_property_relations_multi_z(cache: dict[str, np.ndarray]) -> Path:
    sphinx.setup_style()
    snaps = select_multi_z_snaps(cache)
    if not snaps:
        raise RuntimeError("No massive spectral snapshots pass the multi-redshift sample cut")

    full_stats = sphinx.load_stats(force=False)
    cmap, norm, _, z_ticks = sphinx.redshift_colormap(full_stats)
    z_by_snap = {snap: float(cache[f"snap{snap:03d}_z"]) for snap in snaps}

    fig, axes = plt.subplots(2, len(PROPERTY_KEYS), figsize=(13.95, 4.70), sharey="row")
    fesc_values: list[np.ndarray] = []
    hard_values: list[np.ndarray] = []
    fesc_main_values: list[np.ndarray] = []
    hard_main_values: list[np.ndarray] = []

    for col, key in enumerate(PROPERTY_KEYS):
        prop = prop_by_key(key)
        centers = 0.5 * (prop.edges[:-1] + prop.edges[1:])
        xplot = 10.0**centers
        xlim = property_log_xlim_for_snaps(cache, snaps, key, prop)

        ax = axes[0, col]
        axh = axes[1, col]
        has_values = False
        for snap in snaps:
            prefix = f"snap{snap:03d}"
            x_key = f"{prefix}_{key}_log"
            if x_key not in cache:
                continue
            x = np.asarray(cache[x_key], dtype=float)
            if not np.any(np.isfinite(x)):
                continue
            has_values = True
            ndot_int = np.asarray(cache[f"{prefix}_ndot_int"], dtype=float)
            ndot_esc = np.asarray(cache[f"{prefix}_ndot_esc"], dtype=float)
            ndot_esc_hard = np.asarray(cache[f"{prefix}_ndot_esc_hard"], dtype=float)
            n_massive = int(cache[f"{prefix}_n_massive"])
            min_count = multi_z_min_bin_count(n_massive)
            smooth_window = multi_z_smooth_window(n_massive)
            color = cmap(norm(z_by_snap[snap]))
            fesc, count_fesc = binned_ratio(x, ndot_esc, ndot_int, prop.edges, min_count=min_count)
            hard, count_hard = binned_ratio(x, ndot_esc_hard, ndot_esc, prop.edges, min_count=min_count)
            fesc = smooth_binned_ratio(fesc, count_fesc, smooth_window)
            hard = smooth_binned_ratio(hard, count_hard, smooth_window)
            fesc_values.append(fesc[np.isfinite(fesc)])
            hard_values.append(hard[np.isfinite(hard)])
            if n_massive >= 100:
                fesc_main_values.append(fesc[np.isfinite(fesc)])
                hard_main_values.append(hard[np.isfinite(hard)])
            if n_massive < 20:
                ax.plot(xplot, fesc, color=color, lw=0.0, marker="o", ms=2.0, alpha=0.82)
                axh.plot(xplot, hard, color=color, lw=0.0, marker="o", ms=2.0, alpha=0.82)
            elif n_massive < 100:
                ax.plot(xplot, fesc, color=color, lw=0.85, marker="o", ms=1.5, alpha=0.78)
                axh.plot(xplot, hard, color=color, lw=0.85, marker="o", ms=1.5, alpha=0.78)
            else:
                ax.plot(xplot, fesc, color=color, lw=1.25, alpha=0.94)
                axh.plot(xplot, hard, color=color, lw=1.25, alpha=0.94)

        if not has_values:
            for axis in (ax, axh):
                axis.text(
                    0.50,
                    0.50,
                    "requires\nper-halo\n$Z_\\star$ cache",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    color="0.40",
                )

        for axis in (ax, axh):
            axis.set_xscale("log")
            axis.set_xlim(10.0**xlim[0], 10.0**xlim[1])
            axis.grid(True, which="major", color="0.84", lw=0.38)
            axis.tick_params(which="both", direction="in", top=True, right=True)
        ax.tick_params(labelbottom=False)
        axh.set_xlabel(prop.label)
        ax.text(
            0.08,
            0.88,
            prop.cache_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
        )

    axes[0, 0].set_ylabel(r"Halo $f_{\rm esc}$")
    axes[1, 0].set_ylabel(r"Escaped hardness $H_{\rm esc}$")
    axes[0, 0].set_ylim(*robust_padded_ylim(fesc_main_values or fesc_values, 0.04, 0.18))
    axes[1, 0].set_ylim(*robust_padded_ylim(hard_main_values or hard_values, 0.20, 0.29))

    fig.subplots_adjust(left=0.072, right=0.925, bottom=0.16, top=0.970, hspace=0.08, wspace=0.12)

    cax = fig.add_axes([0.943, 0.075, 0.018, 0.870])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(r"Redshift $z$", labelpad=4)
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels([f"{z:.1f}" for z in z_ticks])

    out = sphinx.OUT_DIR / "fig07o_escape_hardness_vs_properties_multi_z.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def write_summary(stats: dict[str, np.ndarray], cache: dict[str, np.ndarray]) -> Path:
    rows = massive_global_rows(cache)
    snap = select_snap_nearest_z(cache)
    prefix = f"snap{snap:03d}"
    z_full, fesc_full = full_catalog_global_fesc(stats)
    z = float(cache[f"{prefix}_z"])
    nearest_full = int(np.nanargmin(np.abs(z_full - z)))
    summary = sphinx.OUT_DIR / "fig07m_escape_hardness_summary.txt"
    lines = [
        "Strict hardness uses massive spectral subsample with bin_Ndot/bin_f_esc.",
        f"target_z {TARGET_Z:.3f}",
        f"selected_snap {snap:03d}",
        f"selected_z {z:.8f}",
        f"full_catalog_fesc_near_z {fesc_full[nearest_full]:.8e}",
    ]
    row_idx = int(np.nanargmin(np.abs(rows["z"] - z)))
    lines.extend(
        [
            f"massive_spectral_N {rows['n'][row_idx]}",
            f"massive_spectral_fesc {rows['fesc'][row_idx]:.8e}",
            f"massive_spectral_escaped_hardness {rows['hard_esc'][row_idx]:.8e}",
            f"massive_spectral_intrinsic_hardness {rows['hard_int'][row_idx]:.8e}",
        ]
    )
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {summary}", flush=True)
    return summary


def plot_all(force: bool = False) -> list[Path]:
    stats = sphinx.load_stats(force=False)
    cache = load_massive_cache(force=force)
    outputs = [
        plot_global_evolution(stats, cache),
        plot_property_relations(cache),
        plot_property_relations_multi_z(cache),
        write_summary(stats, cache),
    ]
    return outputs


def main() -> None:
    plot_all(force=False)


if __name__ == "__main__":
    main()
