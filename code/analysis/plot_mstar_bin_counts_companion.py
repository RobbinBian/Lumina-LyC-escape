#!/usr/bin/env python3
"""Companion halo-count figure for the stellar-mass bins used in Fig. 1b."""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "fig01b_mstar_bin_counts_companion_v1.npz"

F_ESC_CLOUD = 0.18
CHUNK = 1_500_000

# Match the stellar-mass bins in plot_global_emissivity_overview.py.
MSTAR_BINS = (
    (r"$>10^9$", 9.0, np.inf, "#0072B2"),
    (r"$10^8$--$10^9$", 8.0, 9.0, "#009E73"),
    (r"$10^7$--$10^8$", 7.0, 8.0, "#E69F00"),
    (r"$10^6$--$10^7$", 6.0, 7.0, "#D62728"),
    (r"$<10^6$", -np.inf, 6.0, "#9467BD"),
)

# Use the clean stellar-mass set through snap121.  These are the same snapshots
# used for stellar-mass-dependent diagnostics after excluding the known
# zero-Mstar-heavy catalogs 074/102/106/111.
SNAPS = (36, 48, 57, 80, 92, 97, 116, 121)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.2,
            "axes.labelsize": 8.9,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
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
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def count_snapshot(snap: int) -> tuple[float, np.ndarray, int, int]:
    path = catalog_path(snap)
    if not path.exists():
        raise FileNotFoundError(path)

    counts = np.zeros(len(MSTAR_BINS), dtype=np.int64)
    n_positive = 0
    n_total = 0
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = int(handle["M_stars"].shape[0])

        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            mstar = np.asarray(handle["M_stars"][start:stop], dtype=np.float64) * mass_unit
            valid = np.isfinite(mstar) & (mstar > 0.0)
            if not np.any(valid):
                continue
            logm = np.log10(mstar[valid])
            n_positive += int(logm.size)
            for i, (_label, lo, hi, _color) in enumerate(MSTAR_BINS):
                mask = np.ones(logm.size, dtype=bool)
                if np.isfinite(lo):
                    mask &= logm >= lo
                if np.isfinite(hi):
                    mask &= logm < hi
                counts[i] += int(np.count_nonzero(mask))

    return z, counts, n_positive, n_total


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    z_values = []
    counts = []
    n_positive = []
    n_total = []
    for snap in SNAPS:
        print(f"[read] snap{snap:03d}", flush=True)
        z, snap_counts, snap_positive, snap_total = count_snapshot(snap)
        z_values.append(z)
        counts.append(snap_counts)
        n_positive.append(snap_positive)
        n_total.append(snap_total)

    payload = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "z": np.asarray(z_values, dtype=np.float64),
        "counts": np.asarray(counts, dtype=np.int64),
        "n_positive_mstar": np.asarray(n_positive, dtype=np.int64),
        "n_total": np.asarray(n_total, dtype=np.int64),
        "bin_log_edges": np.asarray([b[1] for b in MSTAR_BINS], dtype=np.float64),
        "bin_labels": np.asarray([b[0] for b in MSTAR_BINS]),
    }
    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_stats() -> dict[str, np.ndarray]:
    if not CACHE.exists():
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        stats = {key: data[key] for key in data.files}
    if tuple(np.asarray(stats.get("snaps", []), dtype=int)) != SNAPS:
        return build_cache()
    return stats


def plot_counts(stats: dict[str, np.ndarray]) -> None:
    setup_style()
    z = np.asarray(stats["z"], dtype=float)
    counts = np.asarray(stats["counts"], dtype=float)
    order = np.argsort(z)
    z = z[order]
    counts = counts[order]

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    for i, (label, _lo, _hi, color) in enumerate(MSTAR_BINS):
        positive = counts[:, i] > 0
        ax.plot(
            z[positive],
            counts[positive, i],
            color=color,
            lw=1.55,
            marker="o",
            ms=2.5,
            label=label,
        )

    ax.set_yscale("log")
    ax.set_xlim(12.35, 4.55)
    ax.set_ylim(5e2, max(2e7, np.nanmax(counts) * 1.45))
    ax.set_xlabel("Redshift")
    ax.set_ylabel(r"$N_{\rm halo}$")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(1.0))
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(5))
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.legend(loc="lower right", handlelength=1.8, borderpad=0.2)

    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.17, top=0.97)
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig01d_mstar_bin_halo_counts.{ext}"
        fig.savefig(out)
        print(f"[write] {out}", flush=True)
    plt.close(fig)


def main() -> None:
    plot_counts(load_stats())


if __name__ == "__main__":
    main()
