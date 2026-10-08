#!/usr/bin/env python3
"""
Yeh+2023 Figure 4 style global escape fractions and emissivities.

This version uses the fully merged LyC catalogs only. It reports selected-halo
statistics from the catalog:

  <f_esc> = sum(Ndot_esc) / sum(Ndot_int)

where Ndot_esc uses the birth-cloud factor f_esc^cloud = 0.18 multiplied by the
catalog f_esc, which corresponds to the CGM/halo transport from COLT.

The plot does not include unassigned star particles or the Kannan et al.
effective escape-fraction curve, because those quantities are not contained in
the current merged LyC catalogs.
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
OUTPATH = os.path.join(OUTDIR, "fig4_style_global_fesc_emissivity_merged.png")

MERGED_SNAPS = [24, 36, 48, 57, 121]
F_ESC_CLOUD = 0.18
L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
CHUNK_SIZE = 250_000

HALO_BINS = [
    (r"$M_{\rm halo}>10^{11}\,M_\odot$", 11.0, np.inf, "#1f77b4"),
    (r"$10^{10}-10^{11}\,M_\odot$", 10.0, 11.0, "#2ca02c"),
    (r"$10^{9}-10^{10}\,M_\odot$", 9.0, 10.0, "#ff7f0e"),
    (r"$10^{8}-10^{9}\,M_\odot$", 8.0, 9.0, "#d62728"),
    (r"$<10^{8}\,M_\odot$", -np.inf, 8.0, "#9467bd"),
]

STAR_BINS = [
    (r"$M_\star>10^{9}\,M_\odot$", 9.0, np.inf, "#1f77b4"),
    (r"$10^{8}-10^{9}\,M_\odot$", 8.0, 9.0, "#2ca02c"),
    (r"$10^{7}-10^{8}\,M_\odot$", 7.0, 8.0, "#ff7f0e"),
    (r"$10^{6}-10^{7}\,M_\odot$", 6.0, 7.0, "#d62728"),
    (r"$<10^{6}\,M_\odot$", -np.inf, 6.0, "#9467bd"),
]


def init_sums(nbins: int) -> dict[str, np.ndarray | float]:
    return {
        "int": np.zeros(nbins, dtype=np.float64),
        "esc": np.zeros(nbins, dtype=np.float64),
        "global_int": 0.0,
        "global_esc": 0.0,
    }


def add_to_bins(logx: np.ndarray, ndot: np.ndarray, esc: np.ndarray, bins, sums) -> None:
    for i, (_, lo, hi, _) in enumerate(bins):
        sel = (logx >= lo) & (logx < hi)
        if not np.any(sel):
            continue
        sums["int"][i] += float(np.sum(ndot[sel]))
        sums["esc"][i] += float(np.sum(esc[sel]))


def compute_snapshot(snap: int) -> dict[str, object]:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_dtm.hdf5")
    print(f"[read] snap{snap:03d}: {path}")

    halo = init_sums(len(HALO_BINS))
    star = init_sums(len(STAR_BINS))

    with h5py.File(path, "r", rdcc_nbytes=16 * 1024 * 1024) as f:
        z = float(f.attrs["Redshift"])
        h = float(f.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_total = f["Ndot_int"].shape[0]

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and (start % 2_000_000 == 0):
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

            ndot = f["Ndot_int"][start:stop]
            fesc_total = F_ESC_CLOUD * f["f_esc"][start:stop]
            mhalo = f["M_200"][start:stop] * mass_unit
            mstar = f["M_stars"][start:stop] * mass_unit

            valid = np.isfinite(ndot) & (ndot > 0) & np.isfinite(fesc_total)
            if not np.any(valid):
                continue
            ndot = ndot[valid]
            esc = ndot * fesc_total[valid]
            mhalo = mhalo[valid]
            mstar = mstar[valid]

            halo["global_int"] += float(np.sum(ndot))
            halo["global_esc"] += float(np.sum(esc))
            star["global_int"] += float(np.sum(ndot))
            star["global_esc"] += float(np.sum(esc))

            valid_halo = np.isfinite(mhalo) & (mhalo > 0)
            if np.any(valid_halo):
                add_to_bins(np.log10(mhalo[valid_halo]), ndot[valid_halo], esc[valid_halo], HALO_BINS, halo)

            valid_star = np.isfinite(mstar) & (mstar > 0)
            if np.any(valid_star):
                add_to_bins(np.log10(mstar[valid_star]), ndot[valid_star], esc[valid_star], STAR_BINS, star)

    return {"snap": snap, "z": z, "halo": halo, "star": star}


def ratio(esc: np.ndarray | float, intrinsic: np.ndarray | float) -> np.ndarray | float:
    return np.divide(esc, intrinsic, out=np.full_like(np.asarray(esc, dtype=float), np.nan), where=np.asarray(intrinsic) > 0)


def finite_log_ylim(values: list[np.ndarray], pad_dex: float = 0.2) -> tuple[float, float]:
    arr = np.concatenate([np.ravel(v) for v in values])
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return 1.0, 10.0
    lo = 10.0 ** np.floor(np.log10(arr.min()) - pad_dex)
    hi = 10.0 ** np.ceil(np.log10(arr.max()) + pad_dex)
    return lo, hi


def plot() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    rows = [compute_snapshot(snap) for snap in MERGED_SNAPS]
    rows = sorted(rows, key=lambda r: r["z"])
    z = np.array([r["z"] for r in rows], dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), sharex=True)
    ax_f_halo, ax_e_halo = axes[0]
    ax_f_star, ax_e_star = axes[1]

    for ax in axes.ravel():
        ax.tick_params(direction="in", which="both", top=True, right=True)

    def plot_fesc(ax, key: str, bins) -> None:
        global_f = np.array([ratio(r[key]["global_esc"], r[key]["global_int"]) for r in rows], dtype=float)
        ax.plot(z, global_f, color="k", lw=3.0, label="Global", zorder=5)
        for i, (label, _, _, color) in enumerate(bins):
            vals = np.array([ratio(r[key]["esc"][i], r[key]["int"][i]) for r in rows], dtype=float)
            ax.plot(z, vals, color=color, lw=1.7, label=label)
        ax.axhline(F_ESC_CLOUD, color="0.65", ls=":", lw=0.9)
        ax.set_ylim(0.0, min(1.0, max(F_ESC_CLOUD * 1.05, np.nanmax(global_f) * 1.2)))
        ax.set_ylabel("Global Escape Fraction")
        ax.legend(fontsize=8, loc="upper left", frameon=False)

    def plot_emissivity(ax, key: str, bins) -> None:
        global_int = np.array([r[key]["global_int"] / V_BOX_CMPC3 for r in rows], dtype=float)
        global_esc = np.array([r[key]["global_esc"] / V_BOX_CMPC3 for r in rows], dtype=float)
        ax.plot(z, global_esc, color="k", lw=3.0, label="Escaped", zorder=5)
        ax.plot(z, global_int, color="k", ls="--", lw=2.8, label="Intrinsic", zorder=4)
        all_vals = [global_int, global_esc]
        for i, (_, _, _, color) in enumerate(bins):
            intrinsic = np.array([r[key]["int"][i] / V_BOX_CMPC3 for r in rows], dtype=float)
            escaped = np.array([r[key]["esc"][i] / V_BOX_CMPC3 for r in rows], dtype=float)
            all_vals.extend([intrinsic, escaped])
            ax.plot(z, escaped, color=color, lw=1.45)
            ax.plot(z, intrinsic, color=color, ls="--", lw=1.25)
        ax.set_yscale("log")
        ax.set_ylim(finite_log_ylim(all_vals))
        ax.set_ylabel(r"Emissivity [s$^{-1}$ cMpc$^{-3}$]")
        ax.legend(fontsize=9, loc="lower left", frameon=False)

    plot_fesc(ax_f_halo, "halo", HALO_BINS)
    plot_fesc(ax_f_star, "star", STAR_BINS)
    plot_emissivity(ax_e_halo, "halo", HALO_BINS)
    plot_emissivity(ax_e_star, "star", STAR_BINS)

    ax_f_star.set_xlabel("Redshift")
    ax_e_star.set_xlabel("Redshift")
    ax_f_halo.set_title(r"Binned by $M_{\rm halo}$")
    ax_e_halo.set_title(r"Binned by $M_{\rm halo}$")
    ax_f_star.set_title(r"Binned by $M_\star$")
    ax_e_star.set_title(r"Binned by $M_\star$")
    ax_f_halo.set_xlim(z.min() - 0.25, z.max() + 0.25)

    fig.tight_layout()
    fig.savefig(OUTPATH, dpi=220)
    plt.close(fig)
    print(f"[done] wrote {OUTPATH}")


if __name__ == "__main__":
    plot()
