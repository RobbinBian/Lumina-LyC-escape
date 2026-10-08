#!/usr/bin/env python3
"""
Screen science directions supported by the current Lumina LyC data products.

This is intentionally lightweight and conservative:

1. Reuse the existing discovery-summary cache for escaped-photon budget trends.
2. Chunk through paired DTM/dustfree scalar catalogs to quantify dust suppression.
3. Optionally chunk through per-star products for a small set of snapshots to
   test whether age-resolved escape is worth a deeper batch analysis.

The catalog f_esc is the COLT halo/CGM transport factor.  Escaped photon rates
below include the fixed birth-cloud factor used elsewhere in this project.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUTDIR = "/home/yuanbian/project/LyC/figures/multi_z"
DISCOVERY_CACHE = os.path.join(OUTDIR, "discovery_summary_merged_stats_f018_v1.npz")
OUT_NPZ = os.path.join(OUTDIR, "science_direction_screen_stats_no086_v1.npz")
OUT_TXT = os.path.join(OUTDIR, "science_direction_screen_summary_no086.txt")
OUT_PNG = os.path.join(OUTDIR, "science_direction_screen_no086.png")

F_ESC_CLOUD = 0.18
CHUNK_SIZE = 500_000
STAR_CHUNK_SIZE = 5_000_000

MASS_BINS = np.array([7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.5, 13.5])
MASS_BIN_LABELS = [
    "7-8",
    "8-9",
    "9-10",
    "10-10.5",
    "10.5-11",
    "11-11.5",
    "11.5-13.5",
]

# Keep this deliberately modest for an interactive preliminary screen.  snap121
# has 364M per-star rows and is better run as a batch job if this direction wins.
EXCLUDED_SNAPS = {86}
STAR_AGE_SNAPS = [57, 80]
AGE_LIMITS_MYR = np.array([3.0, 5.0, 10.0, 30.0])


@dataclass
class DustStats:
    snap: int
    z: float
    n_halo: int
    esc_dtm: float
    esc_df: float
    int_total: float
    fabs_weighted: float
    esc_dtm_bins: np.ndarray
    esc_df_bins: np.ndarray
    int_bins: np.ndarray


@dataclass
class StarAgeStats:
    snap: int
    z: float
    n_star_rows: int
    scanned_rows: int
    esc_age_frac: np.ndarray
    int_age_frac: np.ndarray
    esc_mean_age_myr: float
    int_mean_age_myr: float


def discover_snaps() -> list[int]:
    snaps = []
    for name in os.listdir(CATALOG_DIR):
        if not (name.startswith("ion_") and name.endswith("_dtm.hdf5")):
            continue
        snap = int(name[4:7])
        dustfree = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dustfree.hdf5")
        if snap in EXCLUDED_SNAPS:
            continue
        if os.path.exists(dustfree):
            snaps.append(snap)
    return sorted(set(snaps))


def add_by_mass(logm: np.ndarray, intrinsic: np.ndarray, esc_dtm: np.ndarray, esc_df: np.ndarray, stats: DustStats) -> None:
    stats.int_bins += np.histogram(logm, bins=MASS_BINS, weights=intrinsic)[0]
    stats.esc_dtm_bins += np.histogram(logm, bins=MASS_BINS, weights=esc_dtm)[0]
    stats.esc_df_bins += np.histogram(logm, bins=MASS_BINS, weights=esc_df)[0]


def compute_dust_stats(snap: int) -> DustStats:
    dtm_path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    df_path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dustfree.hdf5")
    print(f"[dust] snap{snap:03d}", flush=True)

    with h5py.File(dtm_path, "r", rdcc_nbytes=32 * 1024 * 1024) as fd, h5py.File(
        df_path, "r", rdcc_nbytes=32 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = fd["gid"].shape[0]
        if ff["gid"].shape[0] != n_total or not np.array_equal(fd["gid"][: min(n_total, 8)], ff["gid"][: min(n_total, 8)]):
            print(f"  [warn] snap{snap:03d}: gid arrays not fully checked; assuming same order", flush=True)

        stats = DustStats(
            snap=snap,
            z=z,
            n_halo=n_total,
            esc_dtm=0.0,
            esc_df=0.0,
            int_total=0.0,
            fabs_weighted=0.0,
            esc_dtm_bins=np.zeros(len(MASS_BINS) - 1, dtype=np.float64),
            esc_df_bins=np.zeros(len(MASS_BINS) - 1, dtype=np.float64),
            int_bins=np.zeros(len(MASS_BINS) - 1, dtype=np.float64),
        )

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % 5_000_000 == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            ndot = fd["Ndot_int"][start:stop]
            fesc_dtm = F_ESC_CLOUD * fd["f_esc"][start:stop]
            fesc_df = F_ESC_CLOUD * ff["f_esc"][start:stop]
            fabs = fd["f_abs"][start:stop]
            mhalo = fd["M_200"][start:stop] * mass_unit

            valid = (
                np.isfinite(ndot)
                & (ndot > 0)
                & np.isfinite(fesc_dtm)
                & np.isfinite(fesc_df)
                & np.isfinite(fabs)
                & np.isfinite(mhalo)
                & (mhalo > 0)
            )
            if not np.any(valid):
                continue

            ndot = ndot[valid]
            esc_dtm = ndot * np.clip(fesc_dtm[valid], 0.0, F_ESC_CLOUD)
            esc_df = ndot * np.clip(fesc_df[valid], 0.0, F_ESC_CLOUD)
            logm = np.log10(mhalo[valid])

            stats.int_total += float(np.sum(ndot))
            stats.esc_dtm += float(np.sum(esc_dtm))
            stats.esc_df += float(np.sum(esc_df))
            stats.fabs_weighted += float(np.sum(ndot * fabs[valid]))
            add_by_mass(logm, ndot, esc_dtm, esc_df, stats)

    if stats.int_total > 0:
        stats.fabs_weighted /= stats.int_total
    return stats


def compute_star_age_stats(snap: int) -> StarAgeStats | None:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    print(f"[star-age] snap{snap:03d}", flush=True)

    with h5py.File(path, "r", rdcc_nbytes=32 * 1024 * 1024) as f:
        if "stars" not in f or "age_star" not in f["stars"]:
            print(f"  [skip] snap{snap:03d}: no stars/age_star", flush=True)
            return None

        z = float(f.attrs["Redshift"])
        n_total = int(f["stars/age_star"].shape[0])
        esc_by_age = np.zeros(len(AGE_LIMITS_MYR), dtype=np.float64)
        int_by_age = np.zeros(len(AGE_LIMITS_MYR), dtype=np.float64)
        esc_total = 0.0
        int_total = 0.0
        esc_age_sum = 0.0
        int_age_sum = 0.0
        scanned = 0

        for start in range(0, n_total, STAR_CHUNK_SIZE):
            stop = min(start + STAR_CHUNK_SIZE, n_total)
            age_myr = f["stars/age_star"][start:stop] * 1.0e3
            ndot_int = f["stars/Ndot_int"][start:stop]
            ndot_esc = f["stars/Ndot_esc"][start:stop]

            valid = (
                np.isfinite(age_myr)
                & (age_myr >= 0)
                & np.isfinite(ndot_int)
                & (ndot_int > 0)
                & np.isfinite(ndot_esc)
            )
            if not np.any(valid):
                continue

            age = age_myr[valid]
            ni = ndot_int[valid]
            ne = np.clip(ndot_esc[valid], 0.0, None)
            scanned += int(age.size)
            int_total += float(np.sum(ni))
            esc_total += float(np.sum(ne))
            int_age_sum += float(np.sum(ni * age))
            esc_age_sum += float(np.sum(ne * age))
            for i, age_limit in enumerate(AGE_LIMITS_MYR):
                young = age <= age_limit
                int_by_age[i] += float(np.sum(ni[young]))
                esc_by_age[i] += float(np.sum(ne[young]))

    return StarAgeStats(
        snap=snap,
        z=z,
        n_star_rows=n_total,
        scanned_rows=scanned,
        esc_age_frac=esc_by_age / esc_total if esc_total > 0 else np.full(len(AGE_LIMITS_MYR), np.nan),
        int_age_frac=int_by_age / int_total if int_total > 0 else np.full(len(AGE_LIMITS_MYR), np.nan),
        esc_mean_age_myr=esc_age_sum / esc_total if esc_total > 0 else np.nan,
        int_mean_age_myr=int_age_sum / int_total if int_total > 0 else np.nan,
    )


def load_discovery() -> dict[str, np.ndarray] | None:
    if not os.path.exists(DISCOVERY_CACHE):
        return None
    data = np.load(DISCOVERY_CACHE)
    out = {key: data[key] for key in data.files}
    if "snap" not in out:
        return out
    keep = ~np.isin(out["snap"].astype(int), list(EXCLUDED_SNAPS))
    return {
        key: value[keep] if isinstance(value, np.ndarray) and value.shape[:1] == keep.shape else value
        for key, value in out.items()
    }


def ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    num_arr = np.asarray(num, dtype=np.float64)
    den_arr = np.asarray(den, dtype=np.float64)
    return np.divide(num_arr, den_arr, out=np.full_like(num_arr, np.nan), where=den_arr > 0)


def write_summary(discovery: dict[str, np.ndarray] | None, dust_rows: list[DustStats], star_rows: list[StarAgeStats]) -> None:
    lines: list[str] = []
    lines.append("Lumina LyC science-direction screen")
    lines.append("=" * 44)
    lines.append("")
    lines.append("Available paired DTM/dustfree snapshots:")
    for row in sorted(dust_rows, key=lambda item: item.z):
        lines.append(f"  snap{row.snap:03d}  z={row.z:6.3f}  N_halo={row.n_halo:,}")

    if discovery is not None:
        lines.append("")
        lines.append("Escaped-photon budget from discovery cache:")
        lines.append("  snap     z   global_fesc  logM50  logM80  frac(M>10.5)  frac(top 0.3-1% bright for 50%)")
        order = np.argsort(discovery["z"])
        for i in order:
            snap = int(discovery["snap"][i])
            z = float(discovery["z"][i])
            global_fesc = float(discovery["global_fesc"][i])
            logm50, logm80 = discovery["halo_cuts"][i]
            frac_hi = float(discovery["massive_esc_frac"][i, 2])
            bright50 = float(discovery["bright_count_frac"][i, 0])
            lines.append(
                f"  {snap:03d}  {z:6.3f}     {global_fesc:7.4f}  {logm50:6.2f}  {logm80:6.2f}"
                f"       {frac_hi:7.3f}             {bright50:7.4f}"
            )

    lines.append("")
    lines.append("Dust suppression from paired DTM/dustfree catalogs:")
    lines.append("  snap     z   DTM/DF escaped  dust loss  <f_abs>_Ndot  DTM/DF escaped for M>10^10.5")
    for row in sorted(dust_rows, key=lambda item: item.z):
        total_ratio = float(ratio(row.esc_dtm, row.esc_df))
        hi = MASS_BINS[:-1] >= 10.5
        hi_ratio = float(ratio(np.sum(row.esc_dtm_bins[hi]), np.sum(row.esc_df_bins[hi])))
        lines.append(
            f"  {row.snap:03d}  {row.z:6.3f}       {total_ratio:7.3f}     {1.0 - total_ratio:7.3f}"
            f"      {row.fabs_weighted:7.4f}              {hi_ratio:7.3f}"
        )

    lines.append("")
    lines.append("Mass-bin DTM/dustfree escaped-ratio:")
    lines.append("  snap     z  " + "  ".join([f"{label:>9s}" for label in MASS_BIN_LABELS]))
    for row in sorted(dust_rows, key=lambda item: item.z):
        vals = ratio(row.esc_dtm_bins, row.esc_df_bins)
        val_text = "  ".join([f"{v:9.3f}" if np.isfinite(v) else f"{'nan':>9s}" for v in vals])
        lines.append(f"  {row.snap:03d}  {row.z:6.3f}  {val_text}")

    if star_rows:
        lines.append("")
        lines.append("Per-star age screen, DTM stars group:")
        lines.append("  snap     z  star rows scanned    <age>_esc[Myr]  esc frac age<3/5/10/30 Myr")
        for row in sorted(star_rows, key=lambda item: item.z):
            frac_text = "/".join([f"{v:.3f}" for v in row.esc_age_frac])
            lines.append(
                f"  {row.snap:03d}  {row.z:6.3f}  {row.scanned_rows:16,d}"
                f"        {row.esc_mean_age_myr:9.3f}       {frac_text}"
            )
        lines.append("  Note: snap121 has 364M per-star rows, so run the star-age part as a batch job if needed.")

    os.makedirs(OUTDIR, exist_ok=True)
    with open(OUT_TXT, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {OUT_TXT}", flush=True)


def save_npz(discovery: dict[str, np.ndarray] | None, dust_rows: list[DustStats], star_rows: list[StarAgeStats]) -> None:
    payload: dict[str, np.ndarray] = {
        "dust_snap": np.array([row.snap for row in dust_rows], dtype=np.int32),
        "dust_z": np.array([row.z for row in dust_rows], dtype=np.float64),
        "dust_esc_ratio": np.array([ratio(row.esc_dtm, row.esc_df) for row in dust_rows], dtype=np.float64),
        "dust_fabs_weighted": np.array([row.fabs_weighted for row in dust_rows], dtype=np.float64),
        "dust_mass_bin_ratio": np.vstack([ratio(row.esc_dtm_bins, row.esc_df_bins) for row in dust_rows]),
        "dust_mass_bin_esc_share_dtm": np.vstack([ratio(row.esc_dtm_bins, row.esc_dtm) for row in dust_rows]),
    }
    if discovery is not None:
        for key, value in discovery.items():
            payload[f"discovery_{key}"] = value
    if star_rows:
        payload.update(
            {
                "star_snap": np.array([row.snap for row in star_rows], dtype=np.int32),
                "star_z": np.array([row.z for row in star_rows], dtype=np.float64),
                "star_esc_age_frac": np.vstack([row.esc_age_frac for row in star_rows]),
                "star_int_age_frac": np.vstack([row.int_age_frac for row in star_rows]),
                "star_esc_mean_age_myr": np.array([row.esc_mean_age_myr for row in star_rows], dtype=np.float64),
                "star_int_mean_age_myr": np.array([row.int_mean_age_myr for row in star_rows], dtype=np.float64),
            }
        )
    np.savez(OUT_NPZ, **payload)
    print(f"[write] {OUT_NPZ}", flush=True)


def plot_overview(discovery: dict[str, np.ndarray] | None, dust_rows: list[DustStats], star_rows: list[StarAgeStats]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), constrained_layout=True)
    ax_budget, ax_dust, ax_age = axes

    if discovery is not None:
        order = np.argsort(discovery["z"])
        z = discovery["z"][order]
        ax_budget.plot(z, discovery["massive_esc_frac"][order, 2], marker="o", lw=2.0, label=r"$M>10^{10.5}M_\odot$")
        ax_budget.plot(z, discovery["massive_esc_frac"][order, 3], marker="s", lw=1.6, label=r"$M>10^{11}M_\odot$")
        ax_budget.plot(z, discovery["bright_count_frac"][order, 0], marker="^", lw=1.6, label="halo fraction for 50% photons")
        ax_budget.set_ylim(0.0, 1.02)
        ax_budget.set_ylabel("Fraction")
        ax_budget.set_xlabel("Redshift")
        ax_budget.set_title("Budget concentration")
        ax_budget.legend(frameon=False, fontsize=8)
    else:
        ax_budget.text(0.5, 0.5, "No discovery cache", ha="center", va="center")

    dust_sorted = sorted(dust_rows, key=lambda item: item.z)
    z_d = np.array([row.z for row in dust_sorted])
    total_ratio = np.array([ratio(row.esc_dtm, row.esc_df) for row in dust_sorted], dtype=float)
    hi_ratio = np.array(
        [
            ratio(np.sum(row.esc_dtm_bins[MASS_BINS[:-1] >= 10.5]), np.sum(row.esc_df_bins[MASS_BINS[:-1] >= 10.5]))
            for row in dust_sorted
        ],
        dtype=float,
    )
    ax_dust.plot(z_d, total_ratio, marker="o", lw=2.0, label="All halos")
    ax_dust.plot(z_d, hi_ratio, marker="s", lw=1.8, label=r"$M>10^{10.5}M_\odot$")
    ax_dust.set_ylim(0.0, 1.05)
    ax_dust.set_ylabel("DTM / dustfree escaped photons")
    ax_dust.set_xlabel("Redshift")
    ax_dust.set_title("Dust suppression")
    ax_dust.legend(frameon=False, fontsize=8)

    if star_rows:
        star_sorted = sorted(star_rows, key=lambda item: item.z)
        z_s = np.array([row.z for row in star_sorted])
        esc_frac = np.vstack([row.esc_age_frac for row in star_sorted])
        for i, age_limit in enumerate(AGE_LIMITS_MYR):
            ax_age.plot(z_s, esc_frac[:, i], marker="o", lw=1.6, label=rf"$<{age_limit:g}$ Myr")
        ax_age.set_ylim(0.0, 1.02)
        ax_age.set_ylabel("Escaped-photon fraction")
        ax_age.set_xlabel("Redshift")
        ax_age.set_title("Per-star age screen")
        ax_age.legend(frameon=False, fontsize=8)
    else:
        ax_age.text(0.5, 0.5, "Star-age screen skipped", ha="center", va="center")

    for ax in axes:
        ax.tick_params(direction="in", top=True, right=True)

    os.makedirs(OUTDIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[write] {OUT_PNG}", flush=True)


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    snaps = discover_snaps()
    print(f"[snaps] {snaps}", flush=True)
    discovery = load_discovery()

    dust_rows = [compute_dust_stats(snap) for snap in snaps]
    star_rows = []
    for snap in STAR_AGE_SNAPS:
        if snap in snaps:
            row = compute_star_age_stats(snap)
            if row is not None:
                star_rows.append(row)

    write_summary(discovery, dust_rows, star_rows)
    save_npz(discovery, dust_rows, star_rows)
    plot_overview(discovery, dust_rows, star_rows)


if __name__ == "__main__":
    main()
