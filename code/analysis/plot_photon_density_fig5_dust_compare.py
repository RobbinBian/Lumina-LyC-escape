#!/usr/bin/env python3
"""
Figure 5 style photon-rate density plot with a light dustfree comparison.

The main curves are DTM, matching plot_photon_density_fig5_style.py.  In the
intrinsic and escaped photon-density panels, solid lines are differential per
dex and dashed lines are cumulative from the massive end.  To avoid clutter,
dustfree is shown only for a few representative redshifts as faint dotted
differential curves in the escaped-density and Halo fesc panels.  The bottom
Halo fesc panel does not include cumulative curves.
"""

from __future__ import annotations

import os

import h5py
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter


CATALOG_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUTDIR = "/home/yuanbian/project/LyC/figures/multi_z"
OUTPATH = os.path.join(OUTDIR, "fig5_style_photon_density_dtm_dustfree.png")

MERGED_SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 121]
DUSTFREE_OVERLAY_SNAPS = {36, 74, 97, 121}
F_ESC_CLOUD = 0.18
L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
CHUNK_SIZE = 250_000

LOGM_EDGES = np.arange(7.5, 12.8, 0.15)
LOGM_CENTERS = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])
DEX = LOGM_EDGES[1] - LOGM_EDGES[0]
M_CENTERS = 10.0**LOGM_CENTERS

REDSHIFT_CMAP = LinearSegmentedColormap.from_list(
    "redshift_fig5_compare",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


def log_limits(values, pad_dex: float = 0.25) -> tuple[float, float]:
    arr = np.concatenate([np.ravel(v) for v in values])
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return 1.0e-3, 1.0
    lo = 10.0 ** np.floor(np.log10(arr.min()) - pad_dex)
    hi = 10.0 ** np.ceil(np.log10(arr.max()) + pad_dex)
    return lo, hi


def linear_limits(values, pad_frac: float = 0.08) -> tuple[float, float]:
    arr = np.concatenate([np.ravel(v) for v in values])
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    lo = float(arr.min())
    hi = float(arr.max())
    pad = pad_frac * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return max(0.0, lo - pad), min(1.0, hi + pad)


def apply_log_ticks(ax, major_ticks: list[float] | None = None) -> None:
    if major_ticks is not None:
        ax.set_xticks(major_ticks)
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())


def read_catalog_stats(snap: int, variant: str) -> dict[str, np.ndarray | float | int] | None:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_{variant}.hdf5")
    print(f"[read] snap{snap:03d} {variant}: {path}", flush=True)

    try:
        f = h5py.File(path, "r")
    except Exception as exc:
        print(f"  [skip] snap{snap:03d} {variant}: {type(exc).__name__}: {exc}", flush=True)
        return None

    with f:
        h = float(f.attrs["HubbleParam"])
        z = float(f.attrs["Redshift"])
        mass_unit = 1.0e10 / h
        n_total = f["gid"].shape[0]

        required = ["M_200", "Ndot_int", "f_esc"]
        if any(f[key].shape[0] != n_total for key in required):
            print(f"  [skip] snap{snap:03d} {variant}: inconsistent main-table lengths", flush=True)
            return None

        sum_int = np.zeros(len(LOGM_CENTERS), dtype=np.float64)
        sum_esc = np.zeros(len(LOGM_CENTERS), dtype=np.float64)
        counts = np.zeros(len(LOGM_CENTERS), dtype=np.int64)

        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % 4_000_000 == 0:
                print(f"  snap{snap:03d} {variant}: {start:,}/{n_total:,}", flush=True)

            m200 = f["M_200"][start:stop] * mass_unit
            ndot_int = f["Ndot_int"][start:stop]
            halo_fesc = F_ESC_CLOUD * f["f_esc"][start:stop]

            valid = (
                np.isfinite(m200)
                & (m200 > 0)
                & np.isfinite(ndot_int)
                & (ndot_int > 0)
                & np.isfinite(halo_fesc)
            )
            if not np.any(valid):
                continue

            logm = np.log10(m200[valid])
            ndot = ndot_int[valid]
            fesc = halo_fesc[valid]

            sum_int += np.histogram(logm, bins=LOGM_EDGES, weights=ndot)[0]
            sum_esc += np.histogram(logm, bins=LOGM_EDGES, weights=ndot * fesc)[0]
            counts += np.histogram(logm, bins=LOGM_EDGES)[0]

    rho_int = sum_int / DEX / V_BOX_CMPC3
    rho_esc = sum_esc / DEX / V_BOX_CMPC3
    cum_int_gt = np.cumsum(sum_int[::-1])[::-1] / DEX / V_BOX_CMPC3
    cum_esc_gt = np.cumsum(sum_esc[::-1])[::-1] / DEX / V_BOX_CMPC3

    with np.errstate(divide="ignore", invalid="ignore"):
        fesc_bin = np.where(sum_int > 0, sum_esc / sum_int, np.nan)
        fesc_cum_gt = np.where(cum_int_gt > 0, cum_esc_gt / cum_int_gt, np.nan)

    return {
        "snap": snap,
        "variant": variant,
        "z": z,
        "counts": counts,
        "rho_int": rho_int,
        "rho_esc": rho_esc,
        "cum_int_gt": cum_int_gt,
        "cum_esc_gt": cum_esc_gt,
        "fesc_bin": fesc_bin,
        "fesc_cum_gt": fesc_cum_gt,
    }


def plot() -> None:
    os.makedirs(OUTDIR, exist_ok=True)

    dtm_stats = [read_catalog_stats(snap, "dtm") for snap in MERGED_SNAPS]
    dtm_stats = [s for s in dtm_stats if s is not None]
    dust_stats = [read_catalog_stats(snap, "dustfree") for snap in MERGED_SNAPS if snap in DUSTFREE_OVERLAY_SNAPS]
    dust_stats = [s for s in dust_stats if s is not None]
    dust_by_snap = {int(s["snap"]): s for s in dust_stats}

    all_z = np.array([float(s["z"]) for s in dtm_stats])
    norm = Normalize(vmin=float(np.nanmin(all_z)), vmax=float(np.nanmax(all_z)))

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

    fig = plt.figure(figsize=(3.4, 8.1))
    gs = fig.add_gridspec(4, 1, height_ratios=[0.055, 1.0, 1.0, 1.0], hspace=0.10)
    cax = fig.add_subplot(gs[0])
    axes = [fig.add_subplot(gs[i]) for i in range(1, 4)]

    for s in sorted(dtm_stats, key=lambda item: float(item["z"])):
        z = float(s["z"])
        snap = int(s["snap"])
        color = REDSHIFT_CMAP(norm(z))
        counts = np.asarray(s["counts"])

        ok_i = (np.asarray(s["rho_int"]) > 0) & (counts > 0)
        ok_e = (np.asarray(s["rho_esc"]) > 0) & (counts > 0)
        ok_ci = np.asarray(s["cum_int_gt"]) > 0
        ok_ce = np.asarray(s["cum_esc_gt"]) > 0
        ok_f = np.isfinite(s["fesc_bin"]) & (counts > 0)

        axes[0].plot(M_CENTERS[ok_i], np.asarray(s["rho_int"])[ok_i], "-", color=color, lw=1.85)
        axes[0].plot(M_CENTERS[ok_ci], np.asarray(s["cum_int_gt"])[ok_ci], "--", color=color, lw=1.25, alpha=0.78)
        axes[1].plot(M_CENTERS[ok_e], np.asarray(s["rho_esc"])[ok_e], "-", color=color, lw=1.85)
        axes[1].plot(M_CENTERS[ok_ce], np.asarray(s["cum_esc_gt"])[ok_ce], "--", color=color, lw=1.25, alpha=0.78)
        axes[2].plot(M_CENTERS[ok_f], np.asarray(s["fesc_bin"])[ok_f], "-", color=color, lw=1.85)

        dust = dust_by_snap.get(snap) if snap in DUSTFREE_OVERLAY_SNAPS else None
        if dust is not None:
            dust_counts = np.asarray(dust["counts"])
            dust_rho_esc = np.asarray(dust["rho_esc"])
            dust_fesc = np.asarray(dust["fesc_bin"])

            ok_de = (dust_rho_esc > 0) & (dust_counts > 0)
            ok_df = np.isfinite(dust_fesc) & (dust_fesc > 0) & (dust_counts > 0)
            axes[1].plot(
                M_CENTERS[ok_de],
                dust_rho_esc[ok_de],
                linestyle=(0, (1.1, 1.7)),
                color=color,
                lw=0.95,
                alpha=0.55,
                zorder=2,
            )
            axes[2].plot(
                M_CENTERS[ok_df],
                dust_fesc[ok_df],
                linestyle=(0, (1.1, 1.7)),
                color=color,
                lw=0.95,
                alpha=0.55,
                zorder=2,
            )

    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_yscale("log")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")

    axes[0].set_xlim(1.0e8, 10.0**12.5)
    axes[0].set_ylim(log_limits([s["rho_int"] for s in dtm_stats] + [s["cum_int_gt"] for s in dtm_stats]))
    axes[1].set_ylim(
        log_limits(
            [s["rho_esc"] for s in dtm_stats]
            + [s["cum_esc_gt"] for s in dtm_stats]
            + [s["rho_esc"] for s in dust_stats]
        )
    )
    axes[2].set_ylim(1.5e-2, 2.5e-1)

    axes[0].set_ylabel(r"$\rho_{\rm int}$ [s$^{-1}$ cMpc$^{-3}$ dex$^{-1}$]")
    axes[1].set_ylabel(r"$\rho_{\rm esc}$ [s$^{-1}$ cMpc$^{-3}$ dex$^{-1}$]")
    axes[2].set_ylabel(r"Global $f_{\rm esc}$")
    axes[2].set_xlabel(r"$M_{\rm halo}\ (M_\odot)$")
    # axes[2].axhline(F_ESC_CLOUD, color="0.45", lw=0.8, ls=":", alpha=0.7)

    plt.setp(axes[0].get_xticklabels(), visible=False)
    plt.setp(axes[1].get_xticklabels(), visible=False)
    major_mass_ticks = [1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12]
    for ax in axes:
        apply_log_ticks(ax, major_mass_ticks)

    sm = ScalarMappable(norm=norm, cmap=REDSHIFT_CMAP)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", fontsize=15, labelpad=8)

    for ax in axes:
        ax.tick_params(direction="in", which="both", top=True, right=True)

    fig.savefig(OUTPATH, dpi=400, bbox_inches="tight")
    print(f"[done] wrote {OUTPATH}", flush=True)


if __name__ == "__main__":
    plot()
