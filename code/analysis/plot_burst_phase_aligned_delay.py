#!/usr/bin/env python3
"""
Burst-aligned LyC escape delay diagnostic.

Without an official merger tree, this script builds approximate short tracks by
matching neighbouring snapshots through stellar-particle ID overlap.  It then
aligns each track by its own SFR peak and stacks the normalized SFR, intrinsic
ionizing rate, halo fesc, and escaped ionizing rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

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
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SNAPS = [57, 74, 80, 92, 97]
VARIANT = "dtm"
F_ESC_CLOUD = 0.18
MASS_BIN = (11.35, 11.85)
CAT_CHUNK = 1_500_000
MAX_IDS_PER_HALO = 768
MIN_MATCH_IDS = 10
MIN_TRACK_POINTS = 4
MIN_BIN_TRACKS = 25
DT_EDGES = np.arange(-0.325, 0.376, 0.05)
DT_CENTERS = 0.5 * (DT_EDGES[:-1] + DT_EDGES[1:])
CACHE = CACHE_DIR / "burst_phase_star_overlap_tracks_no086_v1.npz"

COLORS = {
    "sfr": "#2a9d8f",
    "ndot": "#264653",
    "fesc": "#d95f02",
    "nesc": "#1f5fbf",
}


@dataclass
class SnapSample:
    snap: int
    z: float
    time_gyr: float
    gid: np.ndarray
    sfr: np.ndarray
    ndot: np.ndarray
    fesc: np.ndarray
    nesc: np.ndarray
    ids: np.ndarray
    owner: np.ndarray
    starts: np.ndarray
    counts: np.ndarray


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.82,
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


def parttype4_path(snap: int) -> Path:
    base = Path(get_simpath(snap))
    split = base / "PartType4" / f"PartType4_{snap:03d}.hdf5"
    return split if split.exists() else base / f"snap_{snap:03d}.hdf5"


def cosmic_time_gyr(z: float, omega_m: float, omega_l: float, h: float) -> float:
    a = 1.0 / (1.0 + z)
    hubble_time_gyr = 9.778 / h
    prefactor = 2.0 / (3.0 * np.sqrt(omega_l))
    arg = np.sqrt(omega_l / omega_m) * a**1.5
    return float(hubble_time_gyr * prefactor * np.arcsinh(arg))


def hash_u64(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.uint64)
    hashed = vals ^ (vals >> np.uint64(30))
    hashed *= np.uint64(0xBF58476D1CE4E5B9)
    hashed ^= hashed >> np.uint64(27)
    hashed *= np.uint64(0x94D049BB133111EB)
    hashed ^= hashed >> np.uint64(31)
    return hashed


def sample_particle_ids(ids: np.ndarray) -> np.ndarray:
    values = np.asarray(ids, dtype=np.uint64)
    values = values[values > 0]
    if values.size <= MAX_IDS_PER_HALO:
        return values
    hashed = hash_u64(values)
    take = np.argpartition(hashed, MAX_IDS_PER_HALO)[:MAX_IDS_PER_HALO]
    return values[take]


def read_catalog_selection(snap: int) -> dict[str, np.ndarray | float]:
    path = catalog_path(snap)
    gid_chunks: list[np.ndarray] = []
    sfr_chunks: list[np.ndarray] = []
    ndot_chunks: list[np.ndarray] = []
    fesc_chunks: list[np.ndarray] = []

    with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        time = cosmic_time_gyr(z, float(handle.attrs["Omega0"]), float(handle.attrs["OmegaLambda"]), h)
        unit_mass = 1.0e10 / h
        n_total = int(handle["M_200"].shape[0])
        for start in range(0, n_total, CAT_CHUNK):
            stop = min(start + CAT_CHUNK, n_total)
            slc = slice(start, stop)
            mhalo = np.asarray(handle["M_200"][slc], dtype=np.float64) * unit_mass
            with np.errstate(divide="ignore", invalid="ignore"):
                log_mhalo = np.log10(mhalo)
            ndot = np.asarray(handle["Ndot_int"][slc], dtype=np.float64)
            sfr = np.asarray(handle["SFR_200"][slc], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][slc], dtype=np.float64), 0.0, 1.0)
            sel = (
                (log_mhalo >= MASS_BIN[0])
                & (log_mhalo < MASS_BIN[1])
                & np.isfinite(sfr)
                & (sfr > 0.0)
                & np.isfinite(ndot)
                & (ndot > 0.0)
                & np.isfinite(fesc)
            )
            if np.any(sel):
                gid_chunks.append(np.asarray(handle["gid"][slc], dtype=np.int64)[sel])
                sfr_chunks.append(sfr[sel])
                ndot_chunks.append(ndot[sel])
                fesc_chunks.append(fesc[sel])

    gid = np.concatenate(gid_chunks).astype(np.int64)
    order = np.argsort(gid)
    sfr = np.concatenate(sfr_chunks).astype(np.float64)[order]
    ndot = np.concatenate(ndot_chunks).astype(np.float64)[order]
    fesc = np.concatenate(fesc_chunks).astype(np.float64)[order]
    gid = gid[order]
    return {
        "z": z,
        "time_gyr": time,
        "gid": gid,
        "sfr": sfr,
        "ndot": ndot,
        "fesc": fesc,
        "nesc": ndot * fesc,
    }


def read_sampled_star_ids(snap: int, gid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(fof_path(snap), "r", rdcc_nbytes=128 * 1024 * 1024) as handle:
        group = handle["Group"]
        offsets = np.asarray(group["GroupOffsetType"][gid, 4], dtype=np.int64)
        lengths = np.asarray(group["GroupLenType"][gid, 4], dtype=np.int64)

    p4 = parttype4_path(snap)
    key = "ParticleIDs"
    with h5py.File(p4, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        if key not in handle:
            key = "PartType4/ParticleIDs"
        ds = handle[key]
        ids_list: list[np.ndarray] = []
        owner_list: list[np.ndarray] = []
        starts = np.zeros(gid.size, dtype=np.int64)
        counts = np.zeros(gid.size, dtype=np.int32)
        cursor = 0
        for i, (offset, length) in enumerate(zip(offsets, lengths)):
            starts[i] = cursor
            if length <= 0:
                continue
            raw = np.asarray(ds[int(offset) : int(offset + length)], dtype=np.uint64)
            sampled = sample_particle_ids(raw)
            if sampled.size:
                ids_list.append(sampled)
                owner_list.append(np.full(sampled.size, i, dtype=np.int32))
                counts[i] = int(sampled.size)
                cursor += sampled.size
            if (i + 1) % 3000 == 0 or i + 1 == gid.size:
                print(f"  [stars snap{snap:03d}] {i + 1:,}/{gid.size:,} halos; sampled {cursor:,} ids", flush=True)

    if ids_list:
        ids = np.concatenate(ids_list).astype(np.uint64)
        owner = np.concatenate(owner_list).astype(np.int32)
    else:
        ids = np.empty(0, dtype=np.uint64)
        owner = np.empty(0, dtype=np.int32)
    return ids, owner, starts, counts


def load_snap_sample(snap: int) -> SnapSample:
    cat = read_catalog_selection(snap)
    gid = np.asarray(cat["gid"], dtype=np.int64)
    print(f"[snap {snap:03d}] z={float(cat['z']):.2f} selected {gid.size:,} halos", flush=True)
    ids, owner, starts, counts = read_sampled_star_ids(snap, gid)
    return SnapSample(
        snap=snap,
        z=float(cat["z"]),
        time_gyr=float(cat["time_gyr"]),
        gid=gid,
        sfr=np.asarray(cat["sfr"], dtype=np.float64),
        ndot=np.asarray(cat["ndot"], dtype=np.float64),
        fesc=np.asarray(cat["fesc"], dtype=np.float64),
        nesc=np.asarray(cat["nesc"], dtype=np.float64),
        ids=ids,
        owner=owner,
        starts=starts,
        counts=counts,
    )


def match_to_previous(old: SnapSample, new: SnapSample) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(old.ids)
    old_ids = old.ids[order]
    old_owner = old.owner[order]
    candidates: list[tuple[int, int, int]] = []
    for i in range(new.gid.size):
        start = int(new.starts[i])
        count = int(new.counts[i])
        if count < MIN_MATCH_IDS:
            continue
        ids = new.ids[start : start + count]
        loc = np.searchsorted(old_ids, ids)
        ok = (loc < old_ids.size) & (old_ids[np.clip(loc, 0, old_ids.size - 1)] == ids)
        if not np.any(ok):
            continue
        matched_owner = old_owner[loc[ok]]
        owners, counts = np.unique(matched_owner, return_counts=True)
        best_pos = int(np.argmax(counts))
        best_count = int(counts[best_pos])
        if best_count >= MIN_MATCH_IDS:
            candidates.append((i, int(owners[best_pos]), best_count))

    prev = np.full(new.gid.size, -1, dtype=np.int64)
    score = np.zeros(new.gid.size, dtype=np.int32)
    claimed_old: set[int] = set()
    for new_i, old_i, count in sorted(candidates, key=lambda row: row[2], reverse=True):
        if old_i in claimed_old:
            continue
        claimed_old.add(old_i)
        prev[new_i] = old_i
        score[new_i] = count
    print(
        f"[match {old.snap:03d}->{new.snap:03d}] accepted {np.count_nonzero(prev >= 0):,}/"
        f"{new.gid.size:,} halos",
        flush=True,
    )
    return prev, score


def build_tracks(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE.exists() and not force:
        return {key: value for key, value in np.load(CACHE).items()}

    samples = [load_snap_sample(snap) for snap in SNAPS]
    n_snap = len(samples)
    track_ids_by_snap: list[np.ndarray] = []
    next_track = 0
    track0 = np.arange(samples[0].gid.size, dtype=np.int64)
    track_ids_by_snap.append(track0)
    next_track = int(track0.size)
    match_counts: list[np.ndarray] = [np.zeros(samples[0].gid.size, dtype=np.int32)]

    for j in range(1, n_snap):
        prev, score = match_to_previous(samples[j - 1], samples[j])
        old_track = track_ids_by_snap[j - 1]
        tracks = np.full(samples[j].gid.size, -1, dtype=np.int64)
        matched = prev >= 0
        tracks[matched] = old_track[prev[matched]]
        new_mask = tracks < 0
        n_new = int(np.count_nonzero(new_mask))
        tracks[new_mask] = np.arange(next_track, next_track + n_new, dtype=np.int64)
        next_track += n_new
        track_ids_by_snap.append(tracks)
        match_counts.append(score)

    shape = (next_track, n_snap)
    matrices = {
        "sfr": np.full(shape, np.nan, dtype=np.float64),
        "ndot": np.full(shape, np.nan, dtype=np.float64),
        "fesc": np.full(shape, np.nan, dtype=np.float64),
        "nesc": np.full(shape, np.nan, dtype=np.float64),
        "gid": np.full(shape, -1, dtype=np.int64),
        "match_count": np.full(shape, 0, dtype=np.int32),
    }
    for j, sample in enumerate(samples):
        tracks = track_ids_by_snap[j]
        matrices["sfr"][tracks, j] = sample.sfr
        matrices["ndot"][tracks, j] = sample.ndot
        matrices["fesc"][tracks, j] = sample.fesc
        matrices["nesc"][tracks, j] = sample.nesc
        matrices["gid"][tracks, j] = sample.gid
        matrices["match_count"][tracks, j] = match_counts[j]

    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "z": np.asarray([sample.z for sample in samples], dtype=np.float64),
        "time_gyr": np.asarray([sample.time_gyr for sample in samples], dtype=np.float64),
        "mass_bin": np.asarray(MASS_BIN, dtype=np.float64),
        "max_ids_per_halo": np.asarray(MAX_IDS_PER_HALO, dtype=np.int32),
        "min_match_ids": np.asarray(MIN_MATCH_IDS, dtype=np.int32),
        **matrices,
    }
    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def normalized(values: np.ndarray) -> np.ndarray:
    vals = np.asarray(values, dtype=np.float64)
    out = np.full(vals.shape, np.nan, dtype=np.float64)
    good = np.isfinite(vals) & (vals > 0.0)
    if not np.any(good):
        return out
    vmax = float(np.nanmax(vals[good]))
    if vmax > 0.0:
        out[good] = vals[good] / vmax
    return out


def stack_profiles(data: dict[str, np.ndarray], internal_only: bool = True, align_key: str = "sfr") -> dict[str, np.ndarray | int | float]:
    times = np.asarray(data["time_gyr"], dtype=np.float64)
    align_values = np.asarray(data[align_key], dtype=np.float64)
    finite_counts = np.sum(np.isfinite(align_values), axis=1)
    usable = finite_counts >= MIN_TRACK_POINTS
    peak_idx = np.full(align_values.shape[0], -1, dtype=np.int32)
    for row in np.flatnonzero(usable):
        valid = np.isfinite(align_values[row])
        valid_idx = np.flatnonzero(valid)
        local_peak = int(valid_idx[np.nanargmax(align_values[row, valid])])
        if internal_only and (local_peak == valid_idx[0] or local_peak == valid_idx[-1]):
            continue
        peak_idx[row] = local_peak
    selected = peak_idx >= 0

    result: dict[str, np.ndarray | int | float] = {
        "selected_tracks": int(np.count_nonzero(selected)),
        "usable_tracks": int(np.count_nonzero(usable)),
        "internal_only": int(internal_only),
        "align_key": align_key,
    }
    for key in ("sfr", "ndot", "fesc", "nesc"):
        values = np.asarray(data[key], dtype=np.float64)
        all_dt: list[float] = []
        all_y: list[float] = []
        for row in np.flatnonzero(selected):
            y = normalized(values[row])
            valid = np.isfinite(y)
            dt = times[valid] - times[int(peak_idx[row])]
            all_dt.extend(dt.tolist())
            all_y.extend(y[valid].tolist())
        dt_arr = np.asarray(all_dt, dtype=np.float64)
        y_arr = np.asarray(all_y, dtype=np.float64)
        q16 = np.full(DT_CENTERS.size, np.nan)
        q50 = np.full(DT_CENTERS.size, np.nan)
        q84 = np.full(DT_CENTERS.size, np.nan)
        count = np.zeros(DT_CENTERS.size, dtype=np.int32)
        for i in range(DT_CENTERS.size):
            sel = (dt_arr >= DT_EDGES[i]) & (dt_arr < DT_EDGES[i + 1]) & np.isfinite(y_arr)
            count[i] = int(np.count_nonzero(sel))
            if count[i] >= MIN_BIN_TRACKS:
                q16[i], q50[i], q84[i] = np.nanpercentile(y_arr[sel], [16, 50, 84])
        result[f"{key}_q16"] = q16
        result[f"{key}_q50"] = q50
        result[f"{key}_q84"] = q84
        result[f"{key}_count"] = count
        ok = np.isfinite(q50)
        result[f"{key}_peak_dt"] = float(DT_CENTERS[ok][np.nanargmax(q50[ok])]) if np.any(ok) else np.nan
    return result


def plot_profiles(data: dict[str, np.ndarray] | None = None, force: bool = False, align_key: str = "sfr") -> Path:
    setup_style()
    data = build_tracks(force=force) if data is None else data
    profile = stack_profiles(data, internal_only=True, align_key=align_key)
    if int(profile["selected_tracks"]) < 50:
        profile = stack_profiles(data, internal_only=False, align_key=align_key)

    fig, ax = plt.subplots(figsize=(4.85, 3.05))
    labels = {
        "sfr": r"SFR",
        "ndot": r"$\dot N_{\rm int}$",
        "fesc": r"Halo $f_{\rm esc}$",
        "nesc": r"$\dot N_{\rm esc}$",
    }
    for key in ("sfr", "ndot", "fesc", "nesc"):
        q16 = np.asarray(profile[f"{key}_q16"], dtype=np.float64)
        q50 = np.asarray(profile[f"{key}_q50"], dtype=np.float64)
        q84 = np.asarray(profile[f"{key}_q84"], dtype=np.float64)
        count = np.asarray(profile[f"{key}_count"], dtype=np.int32)
        ok = np.isfinite(q50) & (count >= MIN_BIN_TRACKS)
        if not np.any(ok):
            continue
        ax.fill_between(DT_CENTERS[ok], q16[ok], q84[ok], color=COLORS[key], alpha=0.10, lw=0)
        ax.plot(DT_CENTERS[ok], q50[ok], color=COLORS[key], lw=1.45, label=labels[key])

    ax.axvline(0.0, color="0.15", lw=0.85, ls=":")
    fesc_peak = float(profile["fesc_peak_dt"])
    if np.isfinite(fesc_peak):
        ax.axvline(fesc_peak, color=COLORS["fesc"], lw=0.85, ls="--")
        ax.text(
            0.03,
            0.08,
            rf"$\Delta t_{{\rm peak}}={fesc_peak * 1000:.0f}\,$Myr",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.4,
        )
    align_label = r"{\rm SFR}" if align_key == "sfr" else r"\dot N_{\rm int}"
    ax.set_xlabel(rf"$t-t_{{\rm peak,{align_label}}}$ (Gyr)")
    ax.set_ylabel("normalized per-track value")
    ax.set_xlim(DT_EDGES[0], DT_EDGES[-1])
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, which="major", color="0.88", lw=0.42)
    ax.legend(loc="upper right", ncol=2, handlelength=2.0, columnspacing=1.0)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.165, top=0.965)
    suffix = "sfr_peak" if align_key == "sfr" else "ndot_peak"
    out = OUT_DIR / f"fig16c_burst_phase_{suffix}_aligned_delay.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)

    summary = OUT_DIR / f"fig16c_burst_phase_{suffix}_aligned_delay_summary.txt"
    lines = [
        "Burst-aligned LyC escape delay diagnostic",
        "Tracks are approximate, built from stellar-particle ID overlap between adjacent snapshots.",
        "This is not an official merger-tree track.",
        f"align_key {align_key}",
        f"snaps {' '.join(f'{snap:03d}' for snap in SNAPS)}",
        f"mass_bin_logMhalo {MASS_BIN[0]:.3f} {MASS_BIN[1]:.3f}",
        f"fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"max_ids_per_halo {MAX_IDS_PER_HALO}",
        f"min_match_ids {MIN_MATCH_IDS}",
        f"min_track_points {MIN_TRACK_POINTS}",
        f"usable_tracks {int(profile['usable_tracks'])}",
        f"selected_tracks {int(profile['selected_tracks'])}",
        f"internal_peak_only {int(profile['internal_only'])}",
        f"peak_dt_sfr_Gyr {float(profile['sfr_peak_dt']):.6f}",
        f"peak_dt_ndot_Gyr {float(profile['ndot_peak_dt']):.6f}",
        f"peak_dt_fesc_Gyr {float(profile['fesc_peak_dt']):.6f}",
        f"peak_dt_nesc_Gyr {float(profile['nesc_peak_dt']):.6f}",
    ]
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def main() -> None:
    data = build_tracks()
    plot_profiles(data=data, align_key="sfr")
    plot_profiles(data=data, align_key="ndot")


if __name__ == "__main__":
    main()
