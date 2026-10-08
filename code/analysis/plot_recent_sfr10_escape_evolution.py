#!/usr/bin/env python3
"""
Recent-SFR analogue of the SPHINX fesc--sSFR10 evolution figure.

The Lumina catalog does not provide SPHINX's sSFR10,max directly.  For the
massive haloes with available detailed source information, this script
constructs a catalog-native proxy from the per-halo star-particle table,

    sSFR_10 = [M_init(age < 10 Myr) / 10 Myr] / M_star,

and compares the DTM escape fraction in fixed sSFR_10 bins.  The shaded
regions show the intrinsic LyC luminosity share in each bin.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "recent_sfr10_escape_evolution_mstar_gt9p5_no086_v1.npz"

SNAPS = (24, 36, 48, 57, 74, 80, 92, 97)
F_ESC_CLOUD = 0.18
MSTAR_MIN = 10.0**9.5
AGE_10_MYR_GYR = 0.01
CHUNK_ROWS = 200_000
MIN_SNAPSHOT_COUNT = 20
MIN_BIN_COUNT = 10
MIN_BIN_SHARE = 0.01

SSFR10_BINS = (
    (0.0, 3.0, r"$<3$", "#8bd45c"),
    (3.0, 6.0, r"$3-6$", "#2fb7a6"),
    (6.0, 10.0, r"$6-10$", "#4f67b1"),
    (10.0, np.inf, r"$>10$", "#7d4e9e"),
)

BLACK = "#111111"
GRAY = "0.45"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.85,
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
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def cosmic_time_myr(redshift: float, omega_m: float, omega_l: float, h: float) -> float:
    """Flat LCDM age of the Universe at redshift, in Myr."""
    a = 1.0 / (1.0 + redshift)
    hubble_time_gyr = 9.778 / h
    if omega_l <= 0.0:
        age_gyr = 2.0 / (3.0 * np.sqrt(omega_m)) * hubble_time_gyr * a ** 1.5
    else:
        age_gyr = (
            2.0
            / (3.0 * np.sqrt(omega_l))
            * hubble_time_gyr
            * np.arcsinh(np.sqrt(omega_l / omega_m) * a ** 1.5)
        )
    return float(age_gyr * 1000.0)


def young_mass_by_group(
    age_ds: h5py.Dataset,
    mass_ds: h5py.Dataset,
    starts: np.ndarray,
    stops: np.ndarray,
) -> np.ndarray:
    n = starts.size
    out = np.zeros(n, dtype=np.float64)
    n_available = min(int(age_ds.shape[0]), int(mass_ds.shape[0]))
    clipped_stops = np.minimum(stops, n_available)
    nonempty = clipped_stops > starts
    if not np.any(nonempty):
        return out

    star_start = int(np.min(starts[nonempty]))
    star_stop = int(np.max(clipped_stops[nonempty]))
    age = np.asarray(age_ds[star_start:star_stop], dtype=np.float64)
    mass = np.asarray(mass_ds[star_start:star_stop], dtype=np.float64)
    local_starts = starts[nonempty] - star_start
    young_mass = np.where(age <= AGE_10_MYR_GYR, mass, 0.0)
    sums = np.add.reduceat(young_mass, local_starts)
    out[nonempty] = sums
    return out


def sorted_scalar_index(gid: np.ndarray, query_gid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.all(gid[1:] >= gid[:-1]):
        idx = np.searchsorted(gid, query_gid)
        ok = idx < gid.size
        idx_safe = np.clip(idx, 0, gid.size - 1)
        ok &= gid[idx_safe] == query_gid
        return idx_safe, ok

    order = np.argsort(gid)
    idx_sorted = np.searchsorted(gid[order], query_gid)
    idx = order[np.clip(idx_sorted, 0, gid.size - 1)]
    ok = idx_sorted < gid.size
    ok &= gid[idx] == query_gid
    return idx, ok


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for snap in SNAPS:
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue

        print(f"[read] snap{snap:03d} {path}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            if "stars" not in handle or "age_star" not in handle["stars"] or "m_init_star" not in handle["stars"]:
                print(f"  [skip] no usable stars group", flush=True)
                continue

            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            omega_m = float(handle.attrs["Omega0"])
            omega_l = float(handle.attrs["OmegaLambda"])
            time_myr = cosmic_time_myr(z, omega_m, omega_l, h)
            mass_unit = 1.0e10 / h

            gid = np.asarray(handle["gid"], dtype=np.int64)
            mstar = np.asarray(handle["M_stars"], dtype=np.float64) * mass_unit
            ndot = np.asarray(handle["Ndot_int"], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"], dtype=np.float64), 0.0, None)

            stars = handle["stars"]
            star_gid_ds = stars["gid"]
            offsets = stars["offset"]
            age_ds = stars["age_star"]
            mass_ds = stars["m_init_star"]
            n_rows = int(star_gid_ds.shape[0])

            int_bins = np.zeros(len(SSFR10_BINS), dtype=np.float64)
            esc_bins = np.zeros_like(int_bins)
            count_bins = np.zeros_like(int_bins)
            ssfr_hist_edges = np.array([0.0, 1.0, 3.0, 6.0, 10.0, 20.0, 30.0, np.inf], dtype=np.float64)
            ssfr_hist = np.zeros(len(ssfr_hist_edges) - 1, dtype=np.float64)
            int_total = 0.0
            esc_total = 0.0
            valid_total = 0

            for start_row in range(0, n_rows, CHUNK_ROWS):
                stop_row = min(start_row + CHUNK_ROWS, n_rows)
                if start_row and start_row % (CHUNK_ROWS * 20) == 0:
                    print(f"  snap{snap:03d}: {start_row:,}/{n_rows:,}", flush=True)

                query_gid = np.asarray(star_gid_ds[start_row:stop_row], dtype=np.int64)
                scalar_idx, has_scalar = sorted_scalar_index(gid, query_gid)
                starts = np.asarray(offsets[start_row:stop_row], dtype=np.int64)
                stops = np.asarray(offsets[start_row + 1 : stop_row + 1], dtype=np.int64)
                young_mass = young_mass_by_group(age_ds, mass_ds, starts, stops)

                mstar_chunk = mstar[scalar_idx]
                ndot_chunk = ndot[scalar_idx]
                fesc_chunk = fesc[scalar_idx]
                ssfr10 = np.divide(
                    100.0 * young_mass,
                    mstar_chunk,
                    out=np.full_like(young_mass, np.nan, dtype=np.float64),
                    where=mstar_chunk > 0.0,
                )
                valid = (
                    has_scalar
                    & np.isfinite(ssfr10)
                    & np.isfinite(ndot_chunk)
                    & (ndot_chunk > 0.0)
                    & np.isfinite(fesc_chunk)
                    & np.isfinite(mstar_chunk)
                    & (mstar_chunk >= MSTAR_MIN)
                )
                if not np.any(valid):
                    continue

                ss = ssfr10[valid]
                w_int = ndot_chunk[valid]
                w_esc = w_int * fesc_chunk[valid]
                int_total += float(np.sum(w_int))
                esc_total += float(np.sum(w_esc))
                valid_total += int(np.count_nonzero(valid))
                ssfr_hist += np.histogram(ss, bins=ssfr_hist_edges, weights=w_int)[0]

                for i, (lo, hi, _label, _color) in enumerate(SSFR10_BINS):
                    in_bin = (ss >= lo) & (ss < hi)
                    if not np.any(in_bin):
                        continue
                    int_bins[i] += float(np.sum(w_int[in_bin]))
                    esc_bins[i] += float(np.sum(w_esc[in_bin]))
                    count_bins[i] += float(np.count_nonzero(in_bin))

            rows.append(
                {
                    "snap": snap,
                    "z": z,
                    "time_myr": time_myr,
                    "int_total": int_total,
                    "esc_total": esc_total,
                    "int_bins": int_bins,
                    "esc_bins": esc_bins,
                    "count_bins": count_bins,
                    "ssfr_hist": ssfr_hist,
                    "valid_total": valid_total,
                }
            )

    snaps = np.asarray([row["snap"] for row in rows], dtype=np.int32)
    payload = {
        "snaps": snaps,
        "z": np.asarray([row["z"] for row in rows], dtype=np.float64),
        "time_myr": np.asarray([row["time_myr"] for row in rows], dtype=np.float64),
        "int_total": np.asarray([row["int_total"] for row in rows], dtype=np.float64),
        "esc_total": np.asarray([row["esc_total"] for row in rows], dtype=np.float64),
        "int_bins": np.asarray([row["int_bins"] for row in rows], dtype=np.float64),
        "esc_bins": np.asarray([row["esc_bins"] for row in rows], dtype=np.float64),
        "count_bins": np.asarray([row["count_bins"] for row in rows], dtype=np.float64),
        "valid_total": np.asarray([row["valid_total"] for row in rows], dtype=np.int64),
        "ssfr_hist_edges": np.array([0.0, 1.0, 3.0, 6.0, 10.0, 20.0, 30.0, np.inf], dtype=np.float64),
        "ssfr_hist": np.asarray([row["ssfr_hist"] for row in rows], dtype=np.float64),
        "bin_edges": np.asarray([(lo, hi) for lo, hi, _label, _color in SSFR10_BINS], dtype=np.float64),
        "bin_labels": np.asarray([label for _lo, _hi, label, _color in SSFR10_BINS]),
        "mstar_min": np.asarray(MSTAR_MIN, dtype=np.float64),
    }
    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snap", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    return payload


def plot(force: bool = False) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = load_stats(force=force)

    z = np.asarray(stats["z"], dtype=float)
    time = np.asarray(stats["time_myr"], dtype=float)
    valid_snap = (np.asarray(stats["valid_total"], dtype=int) >= MIN_SNAPSHOT_COUNT) & (
        np.asarray(stats["int_total"], dtype=float) > 0.0
    )
    order = np.argsort(time[valid_snap])
    z = z[valid_snap]
    time = time[valid_snap]
    int_total = np.asarray(stats["int_total"], dtype=float)[valid_snap]
    esc_total = np.asarray(stats["esc_total"], dtype=float)[valid_snap]
    int_bins = np.asarray(stats["int_bins"], dtype=float)[valid_snap]
    esc_bins = np.asarray(stats["esc_bins"], dtype=float)[valid_snap]
    count_bins = np.asarray(stats["count_bins"], dtype=float)[valid_snap]

    z = z[order]
    time = time[order]
    int_total = int_total[order]
    esc_total = esc_total[order]
    int_bins = int_bins[order]
    esc_bins = esc_bins[order]
    count_bins = count_bins[order]

    shares = np.divide(int_bins, int_total[:, None], out=np.zeros_like(int_bins), where=int_total[:, None] > 0.0)
    fesc_global = np.divide(esc_total, int_total, out=np.full_like(esc_total, np.nan), where=int_total > 0.0)
    fesc_bins = np.divide(esc_bins, int_bins, out=np.full_like(esc_bins, np.nan), where=int_bins > 0.0)
    fesc_bins = np.where((count_bins >= MIN_BIN_COUNT) & (shares >= MIN_BIN_SHARE), fesc_bins, np.nan)

    colors = [item[3] for item in SSFR10_BINS]
    labels = [item[2] for item in SSFR10_BINS]

    fig, ax = plt.subplots(figsize=(4.85, 3.15))
    ax2 = ax.twinx()
    ax2.stackplot(time, shares.T, colors=colors, alpha=0.38, linewidth=0.0, zorder=1)
    ax.plot(
        time,
        fesc_global,
        color=BLACK,
        lw=2.0,
        marker="o",
        ms=2.1,
        label=rf"$M_\star>10^{{9.5}}M_\odot$",
        zorder=5,
    )
    for i, (label, color) in enumerate(zip(labels, colors)):
        ax.plot(time, fesc_bins[:, i], color=color, lw=1.35, marker="o", ms=1.8, label=label, zorder=4)

    ax.set_xlim(float(np.nanmax(time)) + 35.0, float(np.nanmin(time)) - 35.0)
    finite_bin = fesc_bins[np.isfinite(fesc_bins)]
    ymax = max(0.18, 1.08 * float(np.nanmax(finite_bin))) if finite_bin.size else 0.18
    ax.set_ylim(0.0, min(0.24, ymax))
    ax2.set_ylim(0.0, 1.0)
    ax.set_xlabel("Time [Myr]")
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}$")
    ax2.set_ylabel(r"${\cal L}_{\rm int}/{\cal L}_{\rm int,tot}$")
    ax.tick_params(direction="in", top=False, right=False)
    ax2.tick_params(direction="in", top=False, right=True)

    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    tick_order = np.argsort(time)[:: max(1, len(time) // 6)]
    if tick_order[-1] != np.argsort(time)[-1]:
        tick_order = np.unique(np.append(tick_order, np.argsort(time)[-1]))
    top.set_xticks(time[tick_order])
    top.set_xticklabels([f"{val:.1f}" for val in z[tick_order]])
    top.set_xlabel("Redshift")
    top.tick_params(direction="in")

    line_handles = [
        Line2D([0], [0], color=BLACK, lw=2.0, label=r"Massive-halo $f_{\rm esc}$"),
        Line2D([0], [0], color=GRAY, lw=1.35, label=r"$f_{\rm esc}$ in $sSFR_{10}$ bins"),
    ]
    shade_handles = [Patch(facecolor=color, alpha=0.38, edgecolor="none", label=label) for label, color in zip(labels, colors)]
    leg1 = ax.legend(handles=line_handles, loc="upper left")
    ax.add_artist(leg1)
    ax2.legend(handles=shade_handles, title=r"$sSFR_{10}$ [Gyr$^{-1}$]", loc="upper right")
    fig.subplots_adjust(left=0.115, right=0.885, bottom=0.15, top=0.84)

    out = OUT_DIR / "fig07g_recent_sfr10_escape_evolution_mstar_gt9p5.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    plot(force=False)


if __name__ == "__main__":
    main()
