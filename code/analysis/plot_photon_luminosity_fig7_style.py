#!/usr/bin/env python3
"""
Yeh+2023 Figure 7 style photon-rate luminosity functions.

Top:
  Cumulative photon-rate density Phi(>Ndot) for intrinsic and escaped halo
  photon rates. Curves are cumulative from the bright end.

Bottom:
  Differential photon-rate density phi(Ndot) per dex for intrinsic and escaped
  halo photon rates.

Escaped rates use the birth-cloud scaled value
Ndot_esc,cloud = F_ESC_CLOUD * f_esc_catalog * Ndot_int.
Only fully merged snapshots are included by default.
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
OUTPATH = os.path.join(OUTDIR, "fig7_style_photon_luminosity_merged.png")

MERGED_SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 121]
DUSTFREE_OVERLAY_SNAPS = {36, 74, 97, 121}
F_ESC_CLOUD = 0.18
L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
CHUNK_SIZE = 250_000

LOGN_EDGES = np.arange(49.0, 56.4, 0.12)
LOGN_CENTERS = 0.5 * (LOGN_EDGES[:-1] + LOGN_EDGES[1:])
N_CENTERS = 10.0**LOGN_CENTERS
DEX = LOGN_EDGES[1] - LOGN_EDGES[0]
N_XLIM = (10.0**LOGN_EDGES[0], 10.0**LOGN_EDGES[-1])

REDSHIFT_CMAP = LinearSegmentedColormap.from_list(
    "redshift_fig7",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


def log_limits(values, pad_dex: float = 0.25) -> tuple[float, float]:
    arr = np.concatenate([np.ravel(v) for v in values])
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return (1e-3, 1.0)
    lo = 10.0 ** (np.floor(np.log10(arr.min()) - pad_dex))
    hi = 10.0 ** (np.ceil(np.log10(arr.max()) + pad_dex))
    if lo >= hi:
        hi = lo * 10.0
    return lo, hi


def decade_ticks(lim: tuple[float, float]) -> list[float]:
    lo, hi = lim
    if not (np.isfinite(lo) and np.isfinite(hi) and lo > 0 and hi > lo):
        return []
    powers = np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
    ticks = 10.0**powers
    return [float(tick) for tick in ticks if lo <= tick <= hi]


def apply_log_ticks(ax, major_xticks: list[float] | None = None, major_yticks: list[float] | None = None) -> None:
    if major_xticks is not None:
        ax.set_xticks(major_xticks)
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(NullFormatter())
    if major_yticks is not None:
        ax.set_yticks(major_yticks)
    else:
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())


def read_snapshot(snap: int, variant: str) -> dict[str, np.ndarray | float | int | str] | None:
    path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_{variant}.hdf5")
    print(f"[read] snap{snap:03d} {variant}: {path}", flush=True)
    try:
        f = h5py.File(path, "r")
    except Exception as exc:
        print(f"  [skip] snap{snap:03d} {variant}: {type(exc).__name__}: {exc}", flush=True)
        return None

    with f:
        z = float(f.attrs["Redshift"])
        sum_int = np.zeros(len(LOGN_CENTERS), dtype=np.float64)
        sum_esc = np.zeros(len(LOGN_CENTERS), dtype=np.float64)
        n_valid = 0
        n_total = f["Ndot_int"].shape[0]
        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % 4_000_000 == 0:
                print(f"  snap{snap:03d} {variant}: {start:,}/{n_total:,}", flush=True)
            ndot_int = f["Ndot_int"][start:stop]
            fesc_cloud = F_ESC_CLOUD * f["f_esc"][start:stop]
            valid = np.isfinite(ndot_int) & (ndot_int > 0) & np.isfinite(fesc_cloud)
            if not np.any(valid):
                continue
            ndot = ndot_int[valid]
            ndot_esc = ndot * fesc_cloud[valid]
            log_int = np.log10(ndot)
            log_esc = np.log10(ndot_esc[ndot_esc > 0])
            h_int, _ = np.histogram(log_int, bins=LOGN_EDGES, weights=ndot)
            h_esc, _ = np.histogram(log_esc, bins=LOGN_EDGES, weights=ndot_esc[ndot_esc > 0])
            sum_int += h_int
            sum_esc += h_esc
            n_valid += int(valid.sum())

    phi_int = sum_int / DEX / V_BOX_CMPC3
    phi_esc = sum_esc / DEX / V_BOX_CMPC3
    cum_int = np.cumsum(sum_int[::-1])[::-1] / V_BOX_CMPC3
    cum_esc = np.cumsum(sum_esc[::-1])[::-1] / V_BOX_CMPC3

    return {
        "snap": snap,
        "variant": variant,
        "z": z,
        "n": n_valid,
        "phi_int": phi_int,
        "phi_esc": phi_esc,
        "cum_int": cum_int,
        "cum_esc": cum_esc,
    }


def plot() -> None:
    os.makedirs(OUTDIR, exist_ok=True)
    stats = [read_snapshot(snap, "dtm") for snap in MERGED_SNAPS]
    stats = [s for s in stats if s is not None]
    dust_stats = [read_snapshot(snap, "dustfree") for snap in MERGED_SNAPS if snap in DUSTFREE_OVERLAY_SNAPS]
    dust_stats = [s for s in dust_stats if s is not None]
    dust_by_snap = {int(s["snap"]): s for s in dust_stats}

    z_values = np.array([s["z"] for s in stats], dtype=float)
    norm = Normalize(vmin=np.nanmin(z_values), vmax=np.nanmax(z_values))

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

    fig = plt.figure(figsize=(3.4, 5.9))
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=[0.055, 1.0, 1.0],
        hspace=0.16,
    )
    cax_z = fig.add_subplot(gs[0])
    ax_top = fig.add_subplot(gs[1])
    ax_bot = fig.add_subplot(gs[2], sharex=ax_top)

    for s in sorted(stats, key=lambda item: float(item["z"])):
        z = float(s["z"])
        color = REDSHIFT_CMAP(norm(z))

        cum_int = np.asarray(s["cum_int"])
        cum_esc = np.asarray(s["cum_esc"])
        phi_int = np.asarray(s["phi_int"])
        phi_esc = np.asarray(s["phi_esc"])

        ok_ci = cum_int > 0
        ok_ce = cum_esc > 0
        ok_pi = phi_int > 0
        ok_pe = phi_esc > 0

        ax_top.plot(N_CENTERS[ok_ce], cum_esc[ok_ce], "-", color=color, lw=1.8, zorder=3)
        ax_top.plot(N_CENTERS[ok_ci], cum_int[ok_ci], "--", color=color, lw=1.5, alpha=0.9, zorder=2)

        ax_bot.plot(N_CENTERS[ok_pe], phi_esc[ok_pe], "-", color=color, lw=1.8, zorder=3)
        ax_bot.plot(N_CENTERS[ok_pi], phi_int[ok_pi], "--", color=color, lw=1.5, alpha=0.9, zorder=2)

        dust = dust_by_snap.get(int(s["snap"]))
        if dust is not None:
            dust_cum_esc = np.asarray(dust["cum_esc"])
            dust_phi_esc = np.asarray(dust["phi_esc"])
            ok_dce = dust_cum_esc > 0
            ok_dpe = dust_phi_esc > 0
            ax_top.plot(
                N_CENTERS[ok_dce],
                dust_cum_esc[ok_dce],
                linestyle=(0, (1.1, 1.7)),
                color=color,
                lw=0.95,
                alpha=0.55,
                zorder=2,
            )
            ax_bot.plot(
                N_CENTERS[ok_dpe],
                dust_phi_esc[ok_dpe],
                linestyle=(0, (1.1, 1.7)),
                color=color,
                lw=0.95,
                alpha=0.55,
                zorder=2,
            )

    for ax in [ax_top, ax_bot]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*N_XLIM)
        ax.tick_params(direction="in", which="both", top=True, right=True)
        apply_log_ticks(ax, decade_ticks(N_XLIM))

    ax_top.set_ylim(log_limits([s["cum_int"] for s in stats] + [s["cum_esc"] for s in stats] + [s["cum_esc"] for s in dust_stats]))
    ax_bot.set_ylim(log_limits([s["phi_int"] for s in stats] + [s["phi_esc"] for s in stats] + [s["phi_esc"] for s in dust_stats]))
    for ax in [ax_top, ax_bot]:
        apply_log_ticks(
            ax,
            decade_ticks(N_XLIM),
            decade_ticks(ax.get_ylim()),
        )
    ax_top.set_ylabel(r"$\Phi(>\dot{N})$ [s$^{-1}$ cMpc$^{-3}$]")
    ax_bot.set_ylabel(r"$\phi$ [s$^{-1}$ cMpc$^{-3}$ dex$^{-1}$]")
    ax_bot.set_xlabel(r"Halo $\dot{N}$ [photons s$^{-1}$]")
    plt.setp(ax_top.get_xticklabels(), visible=False)

    ax_top.legend(
        handles=[
            plt.Line2D([], [], color="0.2", lw=1.8, ls="-", label="Escaped"),
            plt.Line2D([], [], color="0.2", lw=1.8, ls="--", label="Intrinsic"),
        ],
        loc="lower left",
        frameon=False,
        fontsize=8,
        handlelength=2.6,
    )

    sm_z = ScalarMappable(norm=norm, cmap=REDSHIFT_CMAP)
    cbar = fig.colorbar(sm_z, cax=cax_z, orientation="horizontal")
    cax_z.xaxis.set_ticks_position("top")
    cax_z.xaxis.set_label_position("top")
    cbar.set_label("Redshift", fontsize=15, labelpad=8)

    fig.savefig(OUTPATH, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"[done] wrote {OUTPATH}")


if __name__ == "__main__":
    plot()
