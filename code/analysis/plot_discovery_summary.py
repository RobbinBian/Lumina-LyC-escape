#!/usr/bin/env python3
"""
Discovery-summary figure for the merged LyC catalogs.

This is not a direct reproduction of a THESAN figure.  It summarizes the
non-trivial trends that are easiest to miss in one-dimensional fesc plots:

  1. the mass scale above which most escaped photons are produced;
  2. the takeover of the escaped-photon budget by massive haloes;
  3. whether high-fesc haloes also dominate the escaped-photon budget;
  4. how concentrated the escaped-photon budget is in the brightest sources.

The catalog f_esc is treated as the CGM/halo transport factor from COLT.  The
escaped photon rate uses the fixed birth-cloud factor f_esc^cloud = 0.18.
"""

from __future__ import annotations

import os

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUTDIR = "/home/yuanbian/project/LyC/figures/multi_z"
OUTPATH = os.path.join(OUTDIR, "discovery_summary_merged.png")
CACHE_PATH = os.path.join(OUTDIR, "discovery_summary_merged_stats_f018_v1.npz")

MERGED_SNAPS = [24, 36, 48, 57, 121]
F_ESC_CLOUD = 0.18
CHUNK_SIZE = 500_000

LOGM_HALO_EDGES = np.arange(7.0, 13.3, 0.05)
LOGM_STAR_EDGES = np.arange(3.0, 11.5, 0.05)
LOGN_ESC_EDGES = np.arange(45.0, 56.8, 0.05)

MASSIVE_LIMITS = np.array([1.0e9, 1.0e10, 10.0**10.5, 1.0e11])
FESC_LIMITS = np.array([0.10, 0.15])
PHOTON_FRACTIONS = np.array([0.5, 0.8])


def centers(edges: np.ndarray) -> np.ndarray:
    return 0.5 * (edges[:-1] + edges[1:])


def high_side_cut(edges: np.ndarray, weights: np.ndarray, fraction: float) -> float:
    """Return x_cut where x>x_cut contributes the requested fraction."""
    total = float(np.sum(weights))
    if total <= 0:
        return np.nan

    x = centers(edges)
    cum_high = np.cumsum(weights[::-1])[::-1]
    target = fraction * total
    ok = np.flatnonzero(cum_high >= target)
    if ok.size == 0:
        return np.nan

    idx = int(ok[-1])
    if idx + 1 >= cum_high.size:
        return x[idx]

    y0 = cum_high[idx]
    y1 = cum_high[idx + 1]
    if y0 == y1:
        return x[idx]
    t = (target - y0) / (y1 - y0)
    return x[idx] + t * (x[idx + 1] - x[idx])


def high_side_count_fraction(edges: np.ndarray, counts: np.ndarray, weights: np.ndarray, fraction: float) -> float:
    """Fraction of selected haloes brighter than the cut producing a photon fraction."""
    total_weight = float(np.sum(weights))
    total_count = float(np.sum(counts))
    if total_weight <= 0 or total_count <= 0:
        return np.nan

    cum_weight = np.cumsum(weights[::-1])[::-1]
    cum_count = np.cumsum(counts[::-1])[::-1]
    target = fraction * total_weight
    ok = np.flatnonzero(cum_weight >= target)
    if ok.size == 0:
        return np.nan
    return float(cum_count[int(ok[-1])] / total_count)


def process_snapshot(snap: int) -> dict[str, np.ndarray | float | int]:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    print(f"[read] snap{snap:03d}: {path}", flush=True)

    halo_esc_hist = np.zeros(len(LOGM_HALO_EDGES) - 1, dtype=np.float64)
    star_esc_hist = np.zeros(len(LOGM_STAR_EDGES) - 1, dtype=np.float64)
    nesc_esc_hist = np.zeros(len(LOGN_ESC_EDGES) - 1, dtype=np.float64)
    nesc_count_hist = np.zeros(len(LOGN_ESC_EDGES) - 1, dtype=np.float64)

    massive_esc = np.zeros(len(MASSIVE_LIMITS), dtype=np.float64)
    leaker_counts = np.zeros(len(FESC_LIMITS), dtype=np.float64)
    leaker_esc = np.zeros(len(FESC_LIMITS), dtype=np.float64)

    total_count = 0.0
    total_int = 0.0
    total_esc = 0.0

    with h5py.File(path, "r", rdcc_nbytes=32 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        h = float(f.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = f["Ndot_int"].shape[0]

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % 5_000_000 == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            ndot_int = f["Ndot_int"][start:stop]
            fesc = F_ESC_CLOUD * f["f_esc"][start:stop]
            mhalo = f["M_200"][start:stop] * mass_unit
            mstar = f["M_stars"][start:stop] * mass_unit

            valid = (
                np.isfinite(ndot_int)
                & (ndot_int > 0)
                & np.isfinite(fesc)
                & np.isfinite(mhalo)
                & (mhalo > 0)
                & np.isfinite(mstar)
                & (mstar > 0)
            )
            if not np.any(valid):
                continue

            ndot = ndot_int[valid]
            fesc_valid = np.clip(fesc[valid], 0.0, F_ESC_CLOUD)
            esc = ndot * fesc_valid
            mh = mhalo[valid]
            ms = mstar[valid]

            total_count += float(ndot.size)
            total_int += float(np.sum(ndot))
            total_esc += float(np.sum(esc))

            halo_esc_hist += np.histogram(np.log10(mh), bins=LOGM_HALO_EDGES, weights=esc)[0]
            star_esc_hist += np.histogram(np.log10(ms), bins=LOGM_STAR_EDGES, weights=esc)[0]

            positive_esc = esc > 0
            if np.any(positive_esc):
                log_nesc = np.log10(esc[positive_esc])
                nesc_esc_hist += np.histogram(log_nesc, bins=LOGN_ESC_EDGES, weights=esc[positive_esc])[0]
                nesc_count_hist += np.histogram(log_nesc, bins=LOGN_ESC_EDGES)[0]

            for i, limit in enumerate(MASSIVE_LIMITS):
                sel = mh >= limit
                massive_esc[i] += float(np.sum(esc[sel]))

            for i, limit in enumerate(FESC_LIMITS):
                sel = fesc_valid >= limit
                leaker_counts[i] += float(np.count_nonzero(sel))
                leaker_esc[i] += float(np.sum(esc[sel]))

    halo_cuts = np.array([high_side_cut(LOGM_HALO_EDGES, halo_esc_hist, f) for f in PHOTON_FRACTIONS])
    star_cuts = np.array([high_side_cut(LOGM_STAR_EDGES, star_esc_hist, f) for f in PHOTON_FRACTIONS])
    bright_count_fracs = np.array(
        [high_side_count_fraction(LOGN_ESC_EDGES, nesc_count_hist, nesc_esc_hist, f) for f in PHOTON_FRACTIONS]
    )
    bright_cuts = np.array([high_side_cut(LOGN_ESC_EDGES, nesc_esc_hist, f) for f in PHOTON_FRACTIONS])

    return {
        "snap": snap,
        "z": z,
        "total_count": total_count,
        "total_int": total_int,
        "total_esc": total_esc,
        "global_fesc": total_esc / total_int if total_int > 0 else np.nan,
        "halo_cuts": halo_cuts,
        "star_cuts": star_cuts,
        "massive_esc_frac": massive_esc / total_esc if total_esc > 0 else np.full_like(massive_esc, np.nan),
        "leaker_count_frac": leaker_counts / total_count if total_count > 0 else np.full_like(leaker_counts, np.nan),
        "leaker_esc_frac": leaker_esc / total_esc if total_esc > 0 else np.full_like(leaker_esc, np.nan),
        "bright_count_frac": bright_count_fracs,
        "bright_cuts": bright_cuts,
    }


def load_or_compute(rebuild: bool = False) -> dict[str, np.ndarray]:
    os.makedirs(OUTDIR, exist_ok=True)
    if os.path.exists(CACHE_PATH) and not rebuild:
        print(f"[cache] {CACHE_PATH}", flush=True)
        data = np.load(CACHE_PATH)
        return {key: data[key] for key in data.files}

    rows = [process_snapshot(snap) for snap in MERGED_SNAPS]
    rows = sorted(rows, key=lambda row: float(row["z"]))

    data = {
        "snap": np.array([row["snap"] for row in rows], dtype=int),
        "z": np.array([row["z"] for row in rows], dtype=float),
        "total_count": np.array([row["total_count"] for row in rows], dtype=float),
        "total_int": np.array([row["total_int"] for row in rows], dtype=float),
        "total_esc": np.array([row["total_esc"] for row in rows], dtype=float),
        "global_fesc": np.array([row["global_fesc"] for row in rows], dtype=float),
        "halo_cuts": np.vstack([row["halo_cuts"] for row in rows]).astype(float),
        "star_cuts": np.vstack([row["star_cuts"] for row in rows]).astype(float),
        "massive_esc_frac": np.vstack([row["massive_esc_frac"] for row in rows]).astype(float),
        "leaker_count_frac": np.vstack([row["leaker_count_frac"] for row in rows]).astype(float),
        "leaker_esc_frac": np.vstack([row["leaker_esc_frac"] for row in rows]).astype(float),
        "bright_count_frac": np.vstack([row["bright_count_frac"] for row in rows]).astype(float),
        "bright_cuts": np.vstack([row["bright_cuts"] for row in rows]).astype(float),
    }
    np.savez(CACHE_PATH, **data)
    print(f"[write] {CACHE_PATH}", flush=True)
    return data


def plot(rebuild: bool = False) -> None:
    data = load_or_compute(rebuild=rebuild)

    z = data["z"]
    order = np.argsort(z)
    z = z[order]

    halo_cuts = data["halo_cuts"][order]
    star_cuts = data["star_cuts"][order]
    massive_esc_frac = data["massive_esc_frac"][order]
    leaker_count_frac = data["leaker_count_frac"][order]
    leaker_esc_frac = data["leaker_esc_frac"][order]
    bright_count_frac = data["bright_count_frac"][order]
    global_fesc = data["global_fesc"][order]

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.8), sharex=True)
    ax_mass, ax_massive, ax_leaker, ax_conc = axes.ravel()

    c_halo = "#2563eb"
    c_star = "#dc2626"
    ax_mass.plot(z, halo_cuts[:, 0], color=c_halo, lw=2.3, marker="o", label="Halo mass, 50%")
    ax_mass.plot(z, halo_cuts[:, 1], color=c_halo, lw=1.8, ls="--", marker="o", ms=4, label="Halo mass, 80%")
    ax_mass.plot(z, star_cuts[:, 0], color=c_star, lw=2.3, marker="s", label="Stellar mass, 50%")
    ax_mass.plot(z, star_cuts[:, 1], color=c_star, lw=1.8, ls="--", marker="s", ms=4, label="Stellar mass, 80%")
    ax_mass.set_ylabel(r"$\log_{10}(M_{\rm cut}/M_\odot)$")
    ax_mass.set_title("Mass scale of escaped-photon budget", fontsize=12)
    ax_mass.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")

    massive_colors = ["#94a3b8", "#22c55e", "#f59e0b", "#ef4444"]
    massive_labels = [
        r"$M_{\rm halo}>10^9$",
        r"$M_{\rm halo}>10^{10}$",
        r"$M_{\rm halo}>10^{10.5}$",
        r"$M_{\rm halo}>10^{11}$",
    ]
    for i, (color, label) in enumerate(zip(massive_colors, massive_labels)):
        ax_massive.plot(z, massive_esc_frac[:, i], color=color, lw=2.0, marker="o", label=label)
    ax_massive.set_ylim(-0.03, 1.03)
    ax_massive.set_ylabel("Escaped-photon share")
    ax_massive.set_title("Massive-halo takeover", fontsize=12)
    ax_massive.legend(frameon=False, fontsize=8, loc="lower left")

    idx_f10 = int(np.flatnonzero(np.isclose(FESC_LIMITS, 0.10))[0])
    idx_f15 = int(np.flatnonzero(np.isclose(FESC_LIMITS, 0.15))[0])
    ax_leaker.plot(z, leaker_esc_frac[:, idx_f15], color="#db2777", lw=2.4, marker="o", label="Photons, Halo fesc > 0.15")
    ax_leaker.plot(z, leaker_count_frac[:, idx_f15], color="#db2777", lw=1.8, ls="--", marker="o", ms=4, label="Haloes, Halo fesc > 0.15")
    ax_leaker.plot(z, leaker_esc_frac[:, idx_f10], color="#64748b", lw=1.8, marker="s", alpha=0.9, label="Photons, Halo fesc > 0.10")
    ax_leaker.plot(z, global_fesc, color="black", lw=1.5, ls=":", label="Global Halo fesc")
    ax_leaker.set_ylim(-0.03, 1.03)
    ax_leaker.set_ylabel("Fraction")
    ax_leaker.set_xlabel("Redshift")
    ax_leaker.set_title("High-fesc leaker tail", fontsize=12)
    ax_leaker.legend(frameon=False, fontsize=8, loc="lower left")

    ax_conc.plot(z, bright_count_frac[:, 0], color="#7c3aed", lw=2.3, marker="o", label="50% escaped photons")
    ax_conc.plot(z, bright_count_frac[:, 1], color="#0ea5e9", lw=2.3, marker="s", label="80% escaped photons")
    ax_conc.set_yscale("log")
    ax_conc.set_ylim(1.0e-4, 1.1)
    ax_conc.set_ylabel("Halo fraction above brightness cut")
    ax_conc.set_xlabel("Redshift")
    ax_conc.set_title("Concentration in brightest sources", fontsize=12)
    ax_conc.legend(frameon=False, fontsize=8, loc="lower right")

    for ax in axes.ravel():
        ax.grid(True, which="major", color="0.88", lw=0.8)
        ax.grid(True, which="minor", color="0.94", lw=0.5)
        ax.set_xlim(float(np.nanmin(z)) - 0.25, float(np.nanmax(z)) + 0.25)

    for ax in axes[0]:
        ax.tick_params(labelbottom=False)

    fig.suptitle("Merged-catalog LyC discovery summary", fontsize=14, y=0.985)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(OUTPATH, dpi=220)
    print(f"[write] {OUTPATH}", flush=True)


if __name__ == "__main__":
    plot(rebuild=False)
