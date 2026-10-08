#!/usr/bin/env python3
"""
Mass-binned geometry diagnostics for massive haloes with angular LyC maps.

This avoids regression-style "fixed mass" residuals and instead compares
geometry trends inside explicit halo-mass bins.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = ROOT / "figures" / "geometry_effects" / "geometry_metrics_v1.npz"
OUT_DIR = ROOT / "figures" / "geometry_mass_bins"
os.makedirs(OUT_DIR, exist_ok=True)

FIG_FESC = os.path.join(OUT_DIR, "geometry_massbin_fesc_vs_a50.png")
FIG_DUST = os.path.join(OUT_DIR, "geometry_massbin_dust_vs_a50.png")
FIG_HEAT = os.path.join(OUT_DIR, "geometry_massbin_trend_summary.png")
SUMMARY = os.path.join(OUT_DIR, "geometry_massbin_summary.txt")

MASS_BINS = [
    (11.0, 11.5, r"$11.0\leq\log M_{\rm halo}<11.5$"),
    (11.5, 12.0, r"$11.5\leq\log M_{\rm halo}<12.0$"),
    (12.0, 13.5, r"$\log M_{\rm halo}\geq12.0$"),
]
A50_EDGES = np.linspace(0.32, 0.505, 8)
MIN_COUNT = 20


@dataclass
class Row:
    snap: int
    z: float
    log_mhalo: np.ndarray
    log_mstar: np.ndarray
    fesc_df: np.ndarray
    fesc_dtm: np.ndarray
    dust_supp: np.ndarray
    a50_df: np.ndarray
    gini_df: np.ndarray
    nesc_dtm: np.ndarray


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
        }
    )


def load_rows() -> list[Row]:
    data = np.load(CACHE_PATH)
    rows = []
    for snap in data["snaps"]:
        snap = int(snap)
        p = f"snap{snap:03d}_"
        rows.append(
            Row(
                snap=snap,
                z=float(data[p + "z"]),
                log_mhalo=data[p + "log_mhalo"],
                log_mstar=data[p + "log_mstar"],
                fesc_df=data[p + "fesc_df"],
                fesc_dtm=data[p + "fesc_dtm"],
                dust_supp=data[p + "dust_supp"],
                a50_df=data[p + "a50_df"],
                gini_df=data[p + "gini_df"],
                nesc_dtm=data[p + "nesc_dtm"],
            )
        )
    return sorted(rows, key=lambda row: row.z)


def binned_median(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = MIN_COUNT):
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(centers), np.nan)
    p16 = np.full(len(centers), np.nan)
    p84 = np.full(len(centers), np.nan)
    count = np.zeros(len(centers), dtype=int)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x < hi) & np.isfinite(x) & np.isfinite(y)
        count[i] = int(np.count_nonzero(m))
        if count[i] >= min_count:
            p16[i], med[i], p84[i] = np.nanpercentile(y[m], [16, 50, 84])
    return centers, p16, med, p84, count


def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(m) < 5:
        return np.nan
    xr = np.argsort(np.argsort(x[m])).astype(float)
    yr = np.argsort(np.argsort(y[m])).astype(float)
    if np.std(xr) == 0 or np.std(yr) == 0:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def select_mass(row: Row, ibin: int) -> np.ndarray:
    lo, hi, _label = MASS_BINS[ibin]
    return (row.log_mhalo >= lo) & (row.log_mhalo < hi)


def plot_massbin_fesc(rows: list[Row]) -> None:
    fig, axes = plt.subplots(len(MASS_BINS), len(rows), figsize=(3.1 * len(rows), 7.8), sharex=True, sharey=True)
    if len(rows) == 1:
        axes = axes[:, None]

    for col, row in enumerate(rows):
        for r in range(len(MASS_BINS)):
            ax = axes[r, col]
            sel = select_mass(row, r)
            n = int(np.count_nonzero(sel))
            if n >= MIN_COUNT:
                y = np.log10(np.clip(row.fesc_df[sel], 1.0e-9, None))
                centers, p16, med, p84, count = binned_median(row.a50_df[sel], y, A50_EDGES, min_count=max(8, MIN_COUNT // 2))
                ok = np.isfinite(med)
                ax.plot(centers[ok], med[ok], color="#2563eb", lw=1.9, marker="o", ms=3)
                ax.fill_between(centers[ok], p16[ok], p84[ok], color="#93c5fd", alpha=0.25, lw=0)
                rho = rank_corr(row.a50_df[sel], y)
                ax.text(0.04, 0.08, rf"$N={n:,}$" + "\n" + rf"$\rho={rho:.2f}$", transform=ax.transAxes, fontsize=8)
            else:
                ax.text(0.5, 0.5, rf"$N={n}$", transform=ax.transAxes, ha="center", va="center", color="0.45")

            if r == 0:
                ax.set_title(rf"$z={row.z:.1f}$", fontsize=10)
            if col == 0:
                ax.set_ylabel(MASS_BINS[r][2] + "\n" + r"$\log f_{\rm esc}^{\rm dustfree}$")
            else:
                ax.set_yticklabels([])
            if r == len(MASS_BINS) - 1:
                ax.set_xlabel(r"$A_{50}^{\rm dustfree}$")
            else:
                ax.set_xticklabels([])
            ax.set_xlim(A50_EDGES[0], A50_EDGES[-1])
            ax.set_ylim(-2.25, -0.70)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Within explicit halo-mass bins, broader escape has higher dustfree fesc", y=1.01, fontsize=13)
    fig.savefig(FIG_FESC, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_FESC}", flush=True)


def plot_massbin_dust(rows: list[Row]) -> None:
    usable = [row for row in rows if row.z <= 7.1]
    fig, axes = plt.subplots(len(MASS_BINS), len(usable), figsize=(3.1 * len(usable), 7.8), sharex=True, sharey=True)
    if len(usable) == 1:
        axes = axes[:, None]

    for col, row in enumerate(usable):
        for r in range(len(MASS_BINS)):
            ax = axes[r, col]
            sel = select_mass(row, r)
            n = int(np.count_nonzero(sel))
            if n >= MIN_COUNT:
                centers, p16, med, p84, count = binned_median(row.a50_df[sel], row.dust_supp[sel], A50_EDGES, min_count=max(8, MIN_COUNT // 2))
                ok = np.isfinite(med)
                ax.axhline(0.0, color="0.55", lw=0.8, ls=":")
                ax.plot(centers[ok], med[ok], color="#be123c", lw=1.9, marker="o", ms=3)
                ax.fill_between(centers[ok], p16[ok], p84[ok], color="#fb7185", alpha=0.22, lw=0)
                rho = rank_corr(row.a50_df[sel], row.dust_supp[sel])
                ax.text(0.04, 0.08, rf"$N={n:,}$" + "\n" + rf"$\rho={rho:.2f}$", transform=ax.transAxes, fontsize=8)
            else:
                ax.text(0.5, 0.5, rf"$N={n}$", transform=ax.transAxes, ha="center", va="center", color="0.45")

            if r == 0:
                ax.set_title(rf"$z={row.z:.1f}$", fontsize=10)
            if col == 0:
                ax.set_ylabel(MASS_BINS[r][2] + "\n" + r"$1-f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$")
            else:
                ax.set_yticklabels([])
            if r == len(MASS_BINS) - 1:
                ax.set_xlabel(r"$A_{50}^{\rm dustfree}$")
            else:
                ax.set_xticklabels([])
            ax.set_xlim(A50_EDGES[0], A50_EDGES[-1])
            ax.set_ylim(-0.05, 0.72)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Within halo-mass bins, dust-geometry coupling varies with mass and redshift", y=1.01, fontsize=13)
    fig.savefig(FIG_DUST, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_DUST}", flush=True)


def plot_trend_heatmap(rows: list[Row]) -> None:
    fesc_corr = np.full((len(MASS_BINS), len(rows)), np.nan)
    dust_corr = np.full((len(MASS_BINS), len(rows)), np.nan)
    counts = np.zeros((len(MASS_BINS), len(rows)), dtype=int)

    for j, row in enumerate(rows):
        for i in range(len(MASS_BINS)):
            sel = select_mass(row, i)
            counts[i, j] = int(np.count_nonzero(sel))
            if counts[i, j] >= 8:
                fesc_corr[i, j] = rank_corr(row.a50_df[sel], np.log10(np.clip(row.fesc_df[sel], 1.0e-9, None)))
                dust_corr[i, j] = rank_corr(row.a50_df[sel], row.dust_supp[sel])

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    labels = [label for _lo, _hi, label in MASS_BINS]
    zlabels = [f"{row.z:.1f}" for row in rows]

    for ax, arr, title in [
        (axes[0], fesc_corr, r"$\rho(A_{50}, \log f_{\rm esc}^{\rm dustfree})$"),
        (axes[1], dust_corr, r"$\rho(A_{50}, {\rm dust\ suppression})$"),
    ]:
        im = ax.imshow(arr, origin="lower", cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(np.arange(len(rows)))
        ax.set_xticklabels(zlabels)
        ax.set_yticks(np.arange(len(MASS_BINS)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Redshift")
        ax.set_title(title)
        for i in range(len(MASS_BINS)):
            for j in range(len(rows)):
                txt = f"{arr[i,j]:.2f}" if np.isfinite(arr[i,j]) else "-"
                ax.text(j, i, txt + f"\nN={counts[i,j]}", ha="center", va="center", fontsize=7)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("rank correlation")

    fig.savefig(FIG_HEAT, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_HEAT}", flush=True)


def write_summary(rows: list[Row]) -> None:
    lines = [
        "Mass-binned geometry summary",
        "=" * 32,
        "Sample: common DTM+dustfree angular-map haloes; pipeline threshold Mstar >= 10^9.5 Msun.",
        "",
        "snap z mass_bin N rho_A50_logfesc rho_A50_dust median_logM median_logMstar",
    ]
    for row in rows:
        for i, (lo, hi, label) in enumerate(MASS_BINS):
            sel = select_mass(row, i)
            n = int(np.count_nonzero(sel))
            if n > 0:
                rho_f = rank_corr(row.a50_df[sel], np.log10(np.clip(row.fesc_df[sel], 1.0e-9, None)))
                rho_d = rank_corr(row.a50_df[sel], row.dust_supp[sel])
                medm = np.nanmedian(row.log_mhalo[sel])
                medms = np.nanmedian(row.log_mstar[sel])
                lines.append(
                    f"{row.snap:03d} {row.z:5.2f} [{lo:.1f},{hi:.1f}) {n:6d} "
                    f"{rho_f:8.3f} {rho_d:8.3f} {medm:8.3f} {medms:8.3f}"
                )
            else:
                lines.append(f"{row.snap:03d} {row.z:5.2f} [{lo:.1f},{hi:.1f})      0      nan      nan      nan      nan")
    with open(SUMMARY, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {SUMMARY}", flush=True)


def main() -> None:
    setup_style()
    rows = load_rows()
    plot_massbin_fesc(rows)
    plot_massbin_dust(rows)
    plot_trend_heatmap(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
