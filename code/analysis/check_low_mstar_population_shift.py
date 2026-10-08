#!/usr/bin/env python3
"""
Diagnose the low-stellar-mass fesc wiggle in fig01b.

The merged LyC catalogs do not contain official merger-tree descendant IDs.
This script therefore does two checks:

1. Full population statistics around the affected stellar-mass range.
2. Approximate adjacent-snapshot provenance for a random sample of current
   10^6--10^7 Msun galaxies using stellar-particle ID overlap.

The provenance check is not a merger tree.  It is meant only to distinguish
"already had old stars in the same/nearby mass bin" from "no matched old stars"
or "matched a lower-mass previous halo".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import gc
import importlib.util
import sys

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OVERVIEW = ROOT / "code" / "analysis" / "plot_global_emissivity_overview.py"
spec = importlib.util.spec_from_file_location("global_overview", OVERVIEW)
global_overview = importlib.util.module_from_spec(spec)
sys.modules["global_overview"] = global_overview
assert spec.loader is not None
spec.loader.exec_module(global_overview)


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VARIANT = "dtm"
F_ESC_CLOUD = 0.18
SNAPS_FOR_STATS = (48, 57, 74, 80, 92)
TRACK_PAIRS = ((57, 74), (74, 80), (80, 92))
MAX_TRACK_SAMPLE = 300_000
MIN_MATCH_IDS = 1
STAR_ROW_CHUNK = 900_000

MSTAR_BINS = (
    ("lt1e6", -np.inf, 6.0),
    ("1e6_1e63", 6.0, 6.3),
    ("1e63_1e67", 6.3, 6.7),
    ("1e67_1e7", 6.7, 7.0),
    ("1e6_1e7", 6.0, 7.0),
    ("1e7_1e8", 7.0, 8.0),
)


@dataclass
class SnapData:
    snap: int
    z: float
    volume: float
    gid: np.ndarray
    mstar: np.ndarray
    mhalo: np.ndarray
    sfr: np.ndarray
    ndot: np.ndarray
    fesc: np.ndarray
    nesc: np.ndarray
    age_myr: np.ndarray | None = None


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def finite_log10(values: np.ndarray, floor: float) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    return np.log10(np.clip(vals, floor, None))


def q50(values: np.ndarray) -> float:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.nanmedian(vals))


def p16_p50_p84(values: np.ndarray) -> tuple[float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan, np.nan, np.nan
    return tuple(float(x) for x in np.nanpercentile(vals, [16.0, 50.0, 84.0]))


def main_row_for_star_rows(handle: h5py.File) -> np.ndarray:
    main_gid = np.asarray(handle["gid"][:], dtype=np.int64)
    star_gid = np.asarray(handle["stars/gid"][:], dtype=np.int64)
    order = np.argsort(main_gid)
    pos = np.searchsorted(main_gid[order], star_gid)
    out = np.full(star_gid.size, -1, dtype=np.int64)
    ok = pos < order.size
    ok[ok] = main_gid[order[pos[ok]]] == star_gid[ok]
    out[ok] = order[pos[ok]]
    return out


def star_row_for_main_rows(handle: h5py.File, n_main: int) -> np.ndarray:
    owners = main_row_for_star_rows(handle)
    out = np.full(n_main, -1, dtype=np.int64)
    good = owners >= 0
    out[owners[good]] = np.flatnonzero(good)
    return out


def corrected_mstar(handle: h5py.File, snap: int, mass_unit: float) -> np.ndarray:
    mstar = np.asarray(handle["M_stars"][:], dtype=np.float64) * mass_unit
    missing = ~np.isfinite(mstar) | (mstar <= 0.0)

    fof_handle = None
    fpath = global_overview.fof_path(snap)
    if np.any(missing) and fpath is not None and fpath.exists():
        try:
            fof_handle = h5py.File(fpath, "r", rdcc_nbytes=192 * 1024 * 1024)
            if "Group/GroupMassType" in fof_handle:
                gids = np.asarray(handle["gid"][:], dtype=np.int64)
                idx = np.flatnonzero(missing)
                repaired = (
                    global_overview.read_group_mstar_raw(
                        fof_handle["Group/GroupMassType"], gids[idx]
                    )
                    * mass_unit
                )
                good = np.isfinite(repaired) & (repaired > 0.0)
                if np.any(good):
                    mstar[idx[good]] = repaired[good]
                    missing = ~np.isfinite(mstar) | (mstar <= 0.0)
        finally:
            if fof_handle is not None:
                fof_handle.close()

    if np.any(missing) and "stars/m_init_star" in handle:
        lookup = global_overview.build_star_minit_lookup(handle, snap)
        if lookup is not None:
            gids = np.asarray(handle["gid"][:], dtype=np.int64)
            idx = np.flatnonzero(missing)
            repaired = global_overview.read_star_minit_msun(lookup, gids[idx])
            good = np.isfinite(repaired) & (repaired > 0.0)
            if np.any(good):
                mstar[idx[good]] = repaired[good]
        del lookup
        gc.collect()

    return mstar


def lyc_weighted_age_myr(handle: h5py.File, n_main: int) -> np.ndarray | None:
    required = ("stars/offset", "stars/age_star", "stars/Ndot_int", "stars/gid")
    if not all(key in handle for key in required):
        return None

    offsets = np.asarray(handle["stars/offset"][:], dtype=np.int64)
    n_source = min(
        int(offsets[-1]),
        int(handle["stars/Ndot_int"].shape[0]),
        int(handle["stars/age_star"].shape[0]),
    )
    offsets = np.minimum(offsets, n_source)
    counts_all = np.diff(offsets)
    if not np.any(counts_all > 0):
        return None

    owners = main_row_for_star_rows(handle)
    out = np.full(n_main, np.nan, dtype=np.float64)
    n_star_rows = counts_all.size
    for row0 in range(0, n_star_rows, STAR_ROW_CHUNK):
        row1 = min(row0 + STAR_ROW_CHUNK, n_star_rows)
        flat0 = int(offsets[row0])
        flat1 = int(offsets[row1])
        if flat1 <= flat0:
            continue
        local_offsets = offsets[row0 : row1 + 1] - flat0
        counts = np.diff(local_offsets)
        nonempty = counts > 0
        if not np.any(nonempty):
            continue
        weights = np.asarray(handle["stars/Ndot_int"][flat0:flat1], dtype=np.float64)
        ages_myr = np.asarray(handle["stars/age_star"][flat0:flat1], dtype=np.float64) * 1.0e3
        starts = local_offsets[:-1][nonempty]
        sum_w = np.zeros(counts.size, dtype=np.float64)
        sum_aw = np.zeros(counts.size, dtype=np.float64)
        sum_w[nonempty] = np.add.reduceat(weights, starts).astype(np.float64)
        sum_aw[nonempty] = np.add.reduceat(weights * ages_myr, starts).astype(np.float64)
        row_age = np.divide(
            sum_aw,
            sum_w,
            out=np.full(counts.size, np.nan, dtype=np.float64),
            where=sum_w > 0.0,
        )
        owner_chunk = owners[row0:row1]
        good = owner_chunk >= 0
        out[owner_chunk[good]] = row_age[good]
    return out


def load_snap_data(snap: int, with_age: bool) -> SnapData:
    path = catalog_path(snap)
    with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        volume = global_overview.box_volume_cmpc3(handle)
        mass_unit = 1.0e10 / float(handle.attrs.get("HubbleParam", 1.0))
        gid = np.asarray(handle["gid"][:], dtype=np.int64)
        mstar = corrected_mstar(handle, snap, mass_unit)
        mhalo = np.asarray(handle["M_200"][:], dtype=np.float64) * mass_unit
        sfr = np.asarray(handle["SFR_200"][:], dtype=np.float64)
        ndot = np.asarray(handle["Ndot_int"][:], dtype=np.float64)
        fesc = F_ESC_CLOUD * np.asarray(handle["f_esc"][:], dtype=np.float64)
        fesc = np.clip(fesc, 0.0, F_ESC_CLOUD)
        nesc = ndot * fesc
        age = lyc_weighted_age_myr(handle, gid.size) if with_age else None

    return SnapData(
        snap=snap,
        z=z,
        volume=volume,
        gid=gid,
        mstar=mstar,
        mhalo=mhalo,
        sfr=sfr,
        ndot=ndot,
        fesc=fesc,
        nesc=nesc,
        age_myr=age,
    )


def bin_stats(data: SnapData) -> list[str]:
    lines: list[str] = []
    valid = np.isfinite(data.ndot) & (data.ndot > 0.0) & np.isfinite(data.mstar) & (data.mstar > 0.0)
    log_mstar = np.full(data.mstar.size, np.nan, dtype=np.float64)
    log_mstar[valid] = np.log10(data.mstar[valid])
    for name, lo, hi in MSTAR_BINS:
        sel = valid & (log_mstar >= lo) & (log_mstar < hi)
        if not np.any(sel):
            lines.append(
                f"{data.snap:03d} {data.z:.8f} {name} 0 nan nan nan nan nan nan nan nan nan nan nan nan"
            )
            continue
        nd = data.ndot[sel]
        ne = data.nesc[sel]
        fesc_w = float(np.sum(ne) / np.sum(nd))
        log_mhalo = finite_log10(data.mhalo[sel], 1.0)
        log_sfr = finite_log10(data.sfr[sel], 1.0e-6)
        ssfr = data.sfr[sel] / np.clip(data.mstar[sel], 1.0, None)
        log_ssfr = finite_log10(ssfr, 1.0e-14)
        age = data.age_myr[sel] if data.age_myr is not None else np.array([], dtype=np.float64)
        age16, age50, age84 = p16_p50_p84(age)
        lines.append(
            f"{data.snap:03d} {data.z:.8f} {name} {int(np.count_nonzero(sel))} "
            f"{np.sum(nd) / data.volume:.8e} {np.sum(ne) / data.volume:.8e} {fesc_w:.8f} "
            f"{q50(data.fesc[sel]):.8f} {q50(log_mhalo):.8f} {q50(log_sfr):.8f} "
            f"{q50(log_ssfr):.8f} {age16:.8f} {age50:.8f} {age84:.8f} "
            f"{q50(log_mstar[sel]):.8f}"
        )
    return lines


def previous_bin_label(mstar: float) -> str:
    if not np.isfinite(mstar) or mstar <= 0.0:
        return "prev_unresolved"
    logm = np.log10(mstar)
    if logm < 6.0:
        return "prev_lt1e6"
    if logm < 7.0:
        return "prev_1e6_1e7"
    if logm < 8.0:
        return "prev_1e7_1e8"
    return "prev_gt1e8"


def build_prev_star_index(prev_snap: int, prev_mstar: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    path = catalog_path(prev_snap)
    with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        owners_by_star_row = main_row_for_star_rows(handle).astype(np.int64)
        offsets = np.asarray(handle["stars/offset"][:], dtype=np.int64)
        n_source = min(int(offsets[-1]), int(handle["stars/particle_ids"].shape[0]))
        offsets = np.minimum(offsets, n_source)
        counts = np.diff(offsets)
        ids = np.asarray(handle["stars/particle_ids"][:n_source], dtype=np.uint64)
        owners = np.repeat(owners_by_star_row, counts).astype(np.int64)
    valid = (ids > 0) & (owners >= 0) & np.isfinite(prev_mstar[owners]) & (prev_mstar[owners] > 0.0)
    ids = ids[valid]
    owners = owners[valid]
    order = np.argsort(ids)
    return ids[order], owners[order]


def classify_previous_owner(
    ids: np.ndarray,
    prev_ids_sorted: np.ndarray,
    prev_owner_sorted: np.ndarray,
) -> tuple[int, int]:
    if ids.size == 0:
        return -1, 0
    ids = ids[ids > 0].astype(np.uint64, copy=False)
    if ids.size == 0:
        return -1, 0
    pos = np.searchsorted(prev_ids_sorted, ids)
    in_range = pos < prev_ids_sorted.size
    if not np.any(in_range):
        return -1, 0
    pos_ok = pos[in_range]
    ids_ok = ids[in_range]
    matched = prev_ids_sorted[pos_ok] == ids_ok
    if not np.any(matched):
        return -1, 0
    owners = prev_owner_sorted[pos_ok[matched]]
    owners = owners[owners >= 0]
    if owners.size < MIN_MATCH_IDS:
        return -1, int(owners.size)
    unique, counts = np.unique(owners, return_counts=True)
    winner = int(unique[np.argmax(counts)])
    return winner, int(np.max(counts))


def provenance_sample(prev: SnapData, cur: SnapData) -> list[str]:
    print(f"[track {prev.snap:03d}->{cur.snap:03d}] building previous star index", flush=True)
    prev_ids, prev_owner = build_prev_star_index(prev.snap, prev.mstar)
    print(f"[track {prev.snap:03d}->{cur.snap:03d}] previous IDs={prev_ids.size:,}", flush=True)

    valid = np.isfinite(cur.mstar) & (cur.mstar > 0.0) & np.isfinite(cur.ndot) & (cur.ndot > 0.0)
    log_mstar = np.full(cur.mstar.size, np.nan, dtype=np.float64)
    log_mstar[valid] = np.log10(cur.mstar[valid])
    target_rows = np.flatnonzero(valid & (log_mstar >= 6.0) & (log_mstar < 7.0))
    if target_rows.size > MAX_TRACK_SAMPLE:
        rng = np.random.default_rng(prev.snap * 10_000 + cur.snap)
        target_rows = np.sort(rng.choice(target_rows, size=MAX_TRACK_SAMPLE, replace=False))

    print(f"[track {prev.snap:03d}->{cur.snap:03d}] sample={target_rows.size:,}", flush=True)
    with h5py.File(catalog_path(cur.snap), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        star_row_for_main = star_row_for_main_rows(handle, cur.gid.size)
        offsets = np.asarray(handle["stars/offset"][:], dtype=np.int64)
        particle_ids = handle["stars/particle_ids"]

        buckets: dict[str, dict[str, float]] = {}
        for row in target_rows:
            star_row = int(star_row_for_main[row])
            if star_row < 0:
                label = "no_current_stars"
                nmatch = 0
            else:
                start = int(offsets[star_row])
                stop = int(offsets[star_row + 1])
                ids = np.asarray(particle_ids[start:stop], dtype=np.uint64)
                owner, nmatch = classify_previous_owner(ids, prev_ids, prev_owner)
                label = "no_prev_match" if owner < 0 else previous_bin_label(prev.mstar[owner])

            if label not in buckets:
                buckets[label] = {
                    "N": 0.0,
                    "Nmatch": 0.0,
                    "sum_int": 0.0,
                    "sum_esc": 0.0,
                    "sum_fesc": 0.0,
                    "log_mhalo": [],
                    "log_sfr": [],
                    "age": [],
                }
            b = buckets[label]
            b["N"] += 1.0
            b["Nmatch"] += float(nmatch)
            b["sum_int"] += float(cur.ndot[row])
            b["sum_esc"] += float(cur.nesc[row])
            b["sum_fesc"] += float(cur.fesc[row])
            if np.isfinite(cur.mhalo[row]) and cur.mhalo[row] > 0.0:
                b["log_mhalo"].append(float(np.log10(cur.mhalo[row])))
            b["log_sfr"].append(float(np.log10(max(cur.sfr[row], 1.0e-6))))
            if cur.age_myr is not None and np.isfinite(cur.age_myr[row]):
                b["age"].append(float(cur.age_myr[row]))

    lines: list[str] = []
    total_n = float(sum(b["N"] for b in buckets.values()))
    total_int = float(sum(b["sum_int"] for b in buckets.values()))
    total_esc = float(sum(b["sum_esc"] for b in buckets.values()))
    for label in sorted(buckets):
        b = buckets[label]
        fesc_w = b["sum_esc"] / b["sum_int"] if b["sum_int"] > 0.0 else np.nan
        fesc_mean = b["sum_fesc"] / b["N"] if b["N"] > 0.0 else np.nan
        age16, age50, age84 = p16_p50_p84(np.asarray(b["age"], dtype=np.float64))
        lines.append(
            f"{prev.snap:03d} {cur.snap:03d} {prev.z:.8f} {cur.z:.8f} {label} "
            f"{int(b['N'])} {b['N'] / total_n:.8f} {b['sum_int'] / total_int:.8f} "
            f"{b['sum_esc'] / total_esc:.8f} {fesc_w:.8f} {fesc_mean:.8f} "
            f"{q50(np.asarray(b['log_mhalo'], dtype=np.float64)):.8f} "
            f"{q50(np.asarray(b['log_sfr'], dtype=np.float64)):.8f} "
            f"{age16:.8f} {age50:.8f} {age84:.8f} "
            f"{b['Nmatch'] / b['N'] if b['N'] > 0 else np.nan:.8f}"
        )

    del prev_ids, prev_owner
    gc.collect()
    return lines


def main() -> None:
    stats_path = OUT_DIR / "fig01b_low_mstar_population_shift_stats.txt"
    track_path = OUT_DIR / "fig01b_low_mstar_population_shift_star_overlap.txt"

    snap_data: dict[int, SnapData] = {}
    stats_lines = [
        "# Full-population statistics for low stellar-mass bins.",
        "# fesc includes F_ESC_CLOUD=0.18. age columns are LyC-weighted stellar ages in Myr.",
        "snap z bin N ndot_int_density ndot_esc_density fesc_weighted fesc_median "
        "logMhalo_median logSFR_median log_sSFR_median age_p16 age_median age_p84 logMstar_median",
    ]
    for snap in SNAPS_FOR_STATS:
        print(f"[stats {snap:03d}] loading", flush=True)
        data = load_snap_data(snap, with_age=True)
        snap_data[snap] = data
        stats_lines.extend(bin_stats(data))
        print(f"[stats {snap:03d}] done", flush=True)

    stats_path.write_text("\n".join(stats_lines) + "\n", encoding="utf-8")
    print(f"[write] {stats_path}", flush=True)

    track_lines = [
        "# Approximate provenance for current 10^6--10^7 Msun galaxies.",
        "# Classification uses stellar-particle ID overlap with the previous available merged snapshot.",
        "# It is not an official merger tree.",
        "prev_snap cur_snap prev_z cur_z previous_class sample_N sample_N_frac sample_int_frac "
        "sample_esc_frac fesc_weighted fesc_mean logMhalo_median logSFR_median "
        "age_p16 age_median age_p84 mean_matched_star_ids",
    ]
    for prev_snap, cur_snap in TRACK_PAIRS:
        if prev_snap not in snap_data:
            snap_data[prev_snap] = load_snap_data(prev_snap, with_age=False)
        if cur_snap not in snap_data:
            snap_data[cur_snap] = load_snap_data(cur_snap, with_age=True)
        track_lines.extend(provenance_sample(snap_data[prev_snap], snap_data[cur_snap]))

    track_path.write_text("\n".join(track_lines) + "\n", encoding="utf-8")
    print(f"[write] {track_path}", flush=True)


if __name__ == "__main__":
    main()
