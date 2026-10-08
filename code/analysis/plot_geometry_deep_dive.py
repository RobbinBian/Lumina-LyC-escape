#!/usr/bin/env python3
"""
Deeper checks for the ISM/CGM geometry interpretation.

This script does not re-read the large HDF5 catalogs.  It consumes
figures/geometry_effects/geometry_metrics_v1.npz from plot_geometry_effects.py.

Questions:
  1. Does the A50/broad-angle trend survive controls beyond halo mass?
  2. Are escaped photons themselves dominated by broad-angle geometries?
  3. Is dust suppression still coupled to geometry at fixed mass?
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize


BASE_DIR = "/home/yuanbian/project/LyC/figures/geometry_effects"
CACHE_PATH = os.path.join(BASE_DIR, "geometry_metrics_v1.npz")
OUT_DIR = "/home/yuanbian/project/LyC/figures/geometry_deep_dive"
os.makedirs(OUT_DIR, exist_ok=True)

SUMMARY_PATH = os.path.join(OUT_DIR, "geometry_deep_dive_summary.txt")
FIG_CONTROL = os.path.join(OUT_DIR, "geometry_controlled_residuals.png")
FIG_BUDGET = os.path.join(OUT_DIR, "geometry_photon_budget_by_broadness.png")
FIG_DUST_FIXED = os.path.join(OUT_DIR, "geometry_dust_fixed_mass.png")

MIN_BIN = 25
F_ESC_CLOUD = 0.18

CMAP_Z = LinearSegmentedColormap.from_list(
    "geometry_deep_z",
    ["#111111", "0.28", "#E69F00", "0.42", "#66A61E", "#009E73", "#0072B2", "#3B7BBF", "#5E3C99"],
)


@dataclass
class Row:
    snap: int
    z: float
    gid: np.ndarray
    log_mhalo: np.ndarray
    log_mstar: np.ndarray
    log_sfr: np.ndarray
    log_ndot: np.ndarray
    fesc_df: np.ndarray
    fesc_dtm: np.ndarray
    nesc_df: np.ndarray
    nesc_dtm: np.ndarray
    fesc_resid_df: np.ndarray
    dust_supp: np.ndarray
    a50_df: np.ndarray
    gini_df: np.ndarray
    top10_df: np.ndarray


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.5,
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
    rows: list[Row] = []
    for snap in data["snaps"]:
        snap = int(snap)
        p = f"snap{snap:03d}_"
        rows.append(
            Row(
                snap=snap,
                z=float(data[p + "z"]),
                gid=data[p + "gid"],
                log_mhalo=data[p + "log_mhalo"],
                log_mstar=data[p + "log_mstar"],
                log_sfr=data[p + "log_sfr"],
                log_ndot=data[p + "log_ndot"],
                fesc_df=data[p + "fesc_df"],
                fesc_dtm=data[p + "fesc_dtm"],
                nesc_df=data[p + "nesc_df"],
                nesc_dtm=data[p + "nesc_dtm"],
                fesc_resid_df=data[p + "fesc_resid_df"],
                dust_supp=data[p + "dust_supp"],
                a50_df=data[p + "a50_df"],
                gini_df=data[p + "gini_df"],
                top10_df=data[p + "top10_df"],
            )
        )
    return rows


def z_norm(rows: list[Row]) -> Normalize:
    z = np.array([row.z for row in rows], dtype=float)
    return Normalize(vmin=float(np.nanmin(z)), vmax=float(np.nanmax(z)))


def binned_percentiles(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = MIN_BIN):
    centers = 0.5 * (edges[:-1] + edges[1:])
    p16 = np.full(len(centers), np.nan)
    med = np.full(len(centers), np.nan)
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


def design_matrix(row: Row, controls: str) -> np.ndarray:
    lm = row.log_mhalo - np.nanmedian(row.log_mhalo)
    if controls == "M":
        return np.column_stack([np.ones_like(lm), lm, lm**2])
    if controls == "M+Ndot":
        ln = row.log_ndot - np.nanmedian(row.log_ndot)
        return np.column_stack([np.ones_like(lm), lm, lm**2, ln, ln**2, lm * ln])
    if controls == "M+Mstar+SFR":
        ls = row.log_mstar - np.nanmedian(row.log_mstar)
        lsf = row.log_sfr - np.nanmedian(row.log_sfr)
        return np.column_stack([np.ones_like(lm), lm, lm**2, ls, lsf, lm * ls, lm * lsf])
    raise ValueError(f"Unknown controls: {controls}")


def controlled_residual(row: Row, controls: str, target: str = "fesc_df") -> np.ndarray:
    if target == "fesc_df":
        y = np.log10(np.clip(row.fesc_df, 1.0e-9, None))
    elif target == "dust_supp":
        y = row.dust_supp
    else:
        raise ValueError(target)
    X = design_matrix(row, controls)
    good = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    out = np.full_like(y, np.nan, dtype=float)
    if np.count_nonzero(good) < X.shape[1] + 5:
        return out
    beta, *_ = np.linalg.lstsq(X[good], y[good], rcond=None)
    out[good] = y[good] - X[good] @ beta
    return out


def plot_controlled_residuals(rows: list[Row]) -> None:
    controls_list = ["M", "M+Ndot", "M+Mstar+SFR"]
    titles = [
        "controlled for halo mass",
        "controlled for halo mass + intrinsic LyC",
        "controlled for mass + stellar mass + SFR",
    ]
    rows_sorted = sorted(rows, key=lambda item: item.z)
    norm = z_norm(rows_sorted)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.75), sharey=True, constrained_layout=True)
    edges = np.linspace(0.32, 0.505, 13)

    for ax, controls, title in zip(axes, controls_list, titles):
        for row in rows_sorted:
            min_count = 5 if len(row.gid) < 500 else MIN_BIN
            resid = controlled_residual(row, controls, "fesc_df")
            centers, p16, med, p84, _ = binned_percentiles(row.a50_df, resid, edges, min_count=min_count)
            ok = np.isfinite(med)
            if not np.any(ok):
                continue
            color = CMAP_Z(norm(row.z))
            ax.plot(centers[ok], med[ok], color=color, lw=2.0, marker="o", ms=3.2, label=rf"$z={row.z:.1f}$")
            if len(row.gid) >= 500:
                ax.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.10, lw=0)
        ax.axhline(0.0, color="0.5", lw=0.8, ls=":")
        ax.set_title(title)
        ax.set_xlabel(r"$A_{50}^{\rm dustfree}$")
        ax.set_ylim(-0.36, 0.16)
    axes[0].set_ylabel(r"residual $\log f_{\rm esc}^{\rm dustfree}$")
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Broad-angle geometry survives stronger source-property controls", y=1.04, fontsize=13)
    fig.savefig(FIG_CONTROL, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_CONTROL}", flush=True)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(m) == 0:
        return np.full(len(quantiles), np.nan)
    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return np.interp(quantiles, cdf, v)


def plot_photon_budget_by_broadness(rows: list[Row]) -> None:
    rows_sorted = sorted(rows, key=lambda item: item.z)
    z = np.array([row.z for row in rows_sorted])
    med_number = np.array([np.nanmedian(row.a50_df) for row in rows_sorted])
    med_intrinsic = np.array([weighted_quantile(row.a50_df, 10.0**row.log_ndot, [0.5])[0] for row in rows_sorted])
    med_esc_df = np.array([weighted_quantile(row.a50_df, row.nesc_df, [0.5])[0] for row in rows_sorted])
    med_esc_dtm = np.array([weighted_quantile(row.a50_df, row.nesc_dtm, [0.5])[0] for row in rows_sorted])

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8), constrained_layout=True)
    ax_evo, ax_cum, ax_share = axes

    ax_evo.plot(z, med_number, marker="o", lw=1.8, color="#64748b", label="number-weighted")
    ax_evo.plot(z, med_intrinsic, marker="s", lw=1.8, color="#f97316", label=r"$\dot{N}_{\rm int}$-weighted")
    ax_evo.plot(z, med_esc_df, marker="^", lw=2.0, color="#2563eb", label=r"$\dot{N}_{\rm esc}^{\rm dustfree}$-weighted")
    ax_evo.plot(z, med_esc_dtm, marker="D", lw=1.8, color="#be123c", label=r"$\dot{N}_{\rm esc}^{\rm DTM}$-weighted")
    ax_evo.set_xlim(z.max() + 0.25, z.min() - 0.25)
    ax_evo.set_ylim(0.32, 0.51)
    ax_evo.set_xlabel("Redshift")
    ax_evo.set_ylabel(r"Median $A_{50}^{\rm dustfree}$")
    ax_evo.set_title("Massive-halo escape geometry broadens with time")
    ax_evo.legend(fontsize=7.5, loc="lower right")

    selected = [rows_sorted[0], rows_sorted[min(1, len(rows_sorted) - 1)], rows_sorted[-1]]
    norm = z_norm(rows_sorted)
    for row in selected:
        color = CMAP_Z(norm(row.z))
        order = np.argsort(row.a50_df)
        a = row.a50_df[order]
        esc = row.nesc_dtm[order]
        c = np.cumsum(esc) / np.sum(esc)
        ax_cum.plot(a, c, color=color, lw=2.0, label=rf"$z={row.z:.1f}$")
    ax_cum.axhline(0.5, color="0.55", lw=0.8, ls=":")
    ax_cum.set_xlim(0.32, 0.51)
    ax_cum.set_ylim(0.0, 1.02)
    ax_cum.set_xlabel(r"$A_{50}^{\rm dustfree}$")
    ax_cum.set_ylabel(r"Cumulative $\dot{N}_{\rm esc}^{\rm DTM}$")
    ax_cum.set_title("Photon budget ordered by broadness")
    ax_cum.legend(fontsize=8, loc="lower right")

    thresholds = [0.40, 0.45, 0.48]
    colors = ["#94a3b8", "#22c55e", "#dc2626"]
    for thr, color in zip(thresholds, colors):
        frac = np.array([np.sum(row.nesc_dtm[row.a50_df >= thr]) / np.sum(row.nesc_dtm) for row in rows_sorted])
        ax_share.plot(z, frac, marker="o", lw=1.8, color=color, label=rf"$A_{{50}}\geq {thr:.2f}$")
    ax_share.set_xlim(z.max() + 0.25, z.min() - 0.25)
    ax_share.set_ylim(0.0, 1.02)
    ax_share.set_xlabel("Redshift")
    ax_share.set_ylabel(r"DTM escaped-photon share")
    ax_share.set_title("Broad-angle contribution to emissivity")
    ax_share.legend(fontsize=8, loc="lower right")

    fig.savefig(FIG_BUDGET, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_BUDGET}", flush=True)


def plot_dust_fixed_mass(rows: list[Row]) -> None:
    rows_sorted = sorted(rows, key=lambda item: item.z)
    norm = z_norm(rows_sorted)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.75), sharey=True, constrained_layout=True)
    edges = np.linspace(0.32, 0.505, 13)

    for ax, controls, title in [
        (axes[0], "M", "dust residual at fixed halo mass"),
        (axes[1], "M+Ndot", "dust residual at fixed mass + intrinsic LyC"),
    ]:
        for row in rows_sorted:
            if row.z > 7.1:
                continue
            min_count = 5 if len(row.gid) < 500 else MIN_BIN
            resid = controlled_residual(row, controls, "dust_supp")
            centers, p16, med, p84, _ = binned_percentiles(row.a50_df, resid, edges, min_count=min_count)
            ok = np.isfinite(med)
            if not np.any(ok):
                continue
            color = CMAP_Z(norm(row.z))
            ax.plot(centers[ok], med[ok], color=color, lw=2.0, marker="o", ms=3.2, label=rf"$z={row.z:.1f}$")
            if len(row.gid) >= 500:
                ax.fill_between(centers[ok], p16[ok], p84[ok], color=color, alpha=0.10, lw=0)
        ax.axhline(0.0, color="0.5", lw=0.8, ls=":")
        ax.set_xlabel(r"$A_{50}^{\rm dustfree}$")
        ax.set_title(title)
    axes[0].set_ylabel(r"residual dust suppression")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Dust-geometry coupling persists after source-property controls", y=1.04, fontsize=13)
    fig.savefig(FIG_DUST_FIXED, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_DUST_FIXED}", flush=True)


def write_summary(rows: list[Row]) -> None:
    lines = [
        "Geometry deep dive summary",
        "=" * 34,
        "",
        "Rank correlations between A50 and residual log fesc under different controls:",
        "snap   z       N      fixed M   fixed M+Ndot   fixed M+Mstar+SFR   dust fixed M",
    ]
    for row in sorted(rows, key=lambda item: item.z):
        r_m = controlled_residual(row, "M", "fesc_df")
        r_n = controlled_residual(row, "M+Ndot", "fesc_df")
        r_s = controlled_residual(row, "M+Mstar+SFR", "fesc_df")
        r_d = controlled_residual(row, "M", "dust_supp")
        lines.append(
            f"{row.snap:03d}  {row.z:5.2f}  {len(row.gid):6,d}   "
            f"{rank_corr(row.a50_df, r_m):8.3f}   "
            f"{rank_corr(row.a50_df, r_n):12.3f}   "
            f"{rank_corr(row.a50_df, r_s):18.3f}   "
            f"{rank_corr(row.a50_df, r_d):11.3f}"
        )

    lines.append("")
    lines.append("Photon-weighted median A50:")
    lines.append("snap   z      number   intrinsic-weighted   dustfree-escaped   DTM-escaped")
    for row in sorted(rows, key=lambda item: item.z):
        med_number = np.nanmedian(row.a50_df)
        med_intrinsic = weighted_quantile(row.a50_df, 10.0**row.log_ndot, [0.5])[0]
        med_df = weighted_quantile(row.a50_df, row.nesc_df, [0.5])[0]
        med_dtm = weighted_quantile(row.a50_df, row.nesc_dtm, [0.5])[0]
        lines.append(
            f"{row.snap:03d}  {row.z:5.2f}   {med_number:7.3f}       "
            f"{med_intrinsic:7.3f}           {med_df:7.3f}       {med_dtm:7.3f}"
        )

    with open(SUMMARY_PATH, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {SUMMARY_PATH}", flush=True)


def main() -> None:
    setup_style()
    rows = load_rows()
    plot_controlled_residuals(rows)
    plot_photon_budget_by_broadness(rows)
    plot_dust_fixed_mass(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
