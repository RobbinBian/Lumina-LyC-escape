#!/usr/bin/env python3
"""
Distribution-first overview of the Lumina LyC data products.

The point of this script is deliberately not to make a "result" figure.  It
first exposes the catalog/sample demographics, the photon budget, and the
dynamic range of the geometry variables used later.  The plotting style follows
the conservative population-demographics style often used in MNRAS/TNG papers:
grey parent distributions, black median/percentile summaries, and restrained
colored overlays.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


ROOT = Path(__file__).resolve().parents[2]
PRELIM_DIR = ROOT / "figures" / "prelim_science"
GEOM_DIR = ROOT / "figures" / "geometry_effects"
OUT_DIR = ROOT / "figures" / "data_overview"
os.makedirs(OUT_DIR, exist_ok=True)

SCALAR_CACHE = PRELIM_DIR / "prelim_scalar_stats_v1.npz"
GEOM_CACHE = GEOM_DIR / "geometry_metrics_v1.npz"

FIG_POPULATION = OUT_DIR / "lumina_population_overview.png"
FIG_GEOM_ATLAS = OUT_DIR / "lumina_geometry_distribution_atlas.png"
SUMMARY_PATH = OUT_DIR / "lumina_data_overview_summary.txt"

L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
LOGM_EDGES = np.arange(7.0, 13.55, 0.05)
LOGM_CENTERS = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])
MASS_BINS = [
    (11.0, 11.5, r"$11.0\leq\log M_{\rm halo}<11.5$"),
    (11.5, 12.0, r"$11.5\leq\log M_{\rm halo}<12.0$"),
    (12.0, 13.5, r"$\log M_{\rm halo}\geq12.0$"),
]

Z_CMAP = LinearSegmentedColormap.from_list(
    "lumina_overview_z",
    ["#8b1a1a", "#d95f02", "#e6ab02", "#1b9e77", "#1f78b4", "#4c51bf"],
)


@dataclass
class GeomRow:
    snap: int
    z: float
    gid: np.ndarray
    log_mhalo: np.ndarray
    log_mstar: np.ndarray
    log_sfr: np.ndarray
    log_ndot: np.ndarray
    fesc_df: np.ndarray
    fesc_dtm: np.ndarray
    dust_supp: np.ndarray
    a50_df: np.ndarray
    gini_df: np.ndarray
    top10_df: np.ndarray


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.linewidth": 0.95,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
        }
    )


def weighted_quantile_from_hist(centers: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(centers) & np.isfinite(weights) & (weights >= 0)
    if np.count_nonzero(ok) == 0 or np.nansum(weights[ok]) <= 0:
        return np.full(len(quantiles), np.nan)
    x = centers[ok]
    w = weights[ok]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return np.interp(quantiles, cdf, x)


def hist_density(ax, values: np.ndarray, bins: np.ndarray, *, color: str, label: str | None = None, alpha: float = 0.35) -> None:
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    ax.hist(values, bins=bins, density=True, histtype="stepfilled", color=color, alpha=alpha, lw=0)
    ax.hist(values, bins=bins, density=True, histtype="step", color=color, lw=1.2, label=label)
    p16, p50, p84 = np.nanpercentile(values, [16, 50, 84])
    ax.axvline(p50, color="k", lw=1.0)
    ax.axvspan(p16, p84, color="k", alpha=0.08, lw=0)


def load_geom_rows() -> list[GeomRow]:
    data = np.load(GEOM_CACHE)
    rows: list[GeomRow] = []
    for snap in data["snaps"]:
        snap = int(snap)
        p = f"snap{snap:03d}_"
        rows.append(
            GeomRow(
                snap=snap,
                z=float(data[p + "z"]),
                gid=data[p + "gid"],
                log_mhalo=data[p + "log_mhalo"],
                log_mstar=data[p + "log_mstar"],
                log_sfr=data[p + "log_sfr"],
                log_ndot=data[p + "log_ndot"],
                fesc_df=data[p + "fesc_df"],
                fesc_dtm=data[p + "fesc_dtm"],
                dust_supp=data[p + "dust_supp"],
                a50_df=data[p + "a50_df"],
                gini_df=data[p + "gini_df"],
                top10_df=data[p + "top10_df"],
            )
        )
    return sorted(rows, key=lambda row: row.z, reverse=True)


def plot_population_overview(geom_rows: list[GeomRow]) -> None:
    data = np.load(SCALAR_CACHE)
    order = np.argsort(data["z"])[::-1]
    snap = data["snap"][order].astype(int)
    z = data["z"][order]
    n_valid = data["n_valid"][order]
    total_int = data["total_int"][order] / V_BOX_CMPC3
    total_esc = data["total_esc"][order] / V_BOX_CMPC3
    total_esc_df = data["total_esc_df"][order] / V_BOX_CMPC3
    mass_int_hist = data["mass_int_hist"][order]
    mass_esc_hist = data["mass_esc_hist"][order]
    mass_esc_df_hist = data["mass_esc_df_hist"][order]

    geom_count_by_snap = {row.snap: len(row.gid) for row in geom_rows}
    n_geom = np.array([geom_count_by_snap.get(int(s), 0) for s in snap])
    z_geom = np.array([row.z for row in geom_rows])

    med_int = np.array([weighted_quantile_from_hist(LOGM_CENTERS, h, [0.16, 0.50, 0.84]) for h in mass_int_hist])
    med_esc = np.array([weighted_quantile_from_hist(LOGM_CENTERS, h, [0.16, 0.50, 0.84]) for h in mass_esc_hist])
    med_esc_df = np.array([weighted_quantile_from_hist(LOGM_CENTERS, h, [0.16, 0.50, 0.84]) for h in mass_esc_df_hist])

    count_heat = np.zeros((len(MASS_BINS), len(geom_rows)), dtype=int)
    for j, row in enumerate(geom_rows):
        for i, (lo, hi, _label) in enumerate(MASS_BINS):
            count_heat[i, j] = int(np.count_nonzero((row.log_mhalo >= lo) & (row.log_mhalo < hi)))

    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.8), constrained_layout=True)
    ax_n, ax_budget, ax_trans, ax_mint, ax_mesc, ax_heat = axes.ravel()

    ax_n.plot(z, n_valid, color="0.20", marker="o", lw=1.8, label="all valid catalog haloes")
    ax_n.plot(z, n_geom, color="#2563eb", marker="s", lw=1.8, label="angular-map geometry sample")
    ax_n.set_yscale("log")
    ax_n.set_xlim(z.max() + 0.4, z.min() - 0.4)
    ax_n.set_xlabel("Redshift")
    ax_n.set_ylabel("Number of haloes")
    ax_n.set_title("catalog scale and geometry subset")
    ax_n.legend(fontsize=8, loc="lower left")

    ax_budget.plot(z, total_int, color="0.15", marker="o", lw=1.8, label="intrinsic")
    ax_budget.plot(z, total_esc_df, color="#2563eb", marker="^", lw=1.8, label="escaped, dustfree")
    ax_budget.plot(z, total_esc, color="#be123c", marker="s", lw=1.8, label="escaped, DTM")
    ax_budget.set_yscale("log")
    ax_budget.set_xlim(z.max() + 0.4, z.min() - 0.4)
    ax_budget.set_xlabel("Redshift")
    ax_budget.set_ylabel(r"Photon rate density [s$^{-1}$ cMpc$^{-3}$]")
    ax_budget.set_title("global LyC budget")
    ax_budget.legend(fontsize=8, loc="lower left")

    with np.errstate(divide="ignore", invalid="ignore"):
        trans = total_esc / total_esc_df
    ax_trans.plot(z, trans, color="#be123c", marker="o", lw=1.8)
    ax_trans.set_xlim(z.max() + 0.4, z.min() - 0.4)
    ax_trans.set_ylim(0.0, 1.05)
    ax_trans.set_xlabel("Redshift")
    ax_trans.set_ylabel(r"$\dot{N}_{\rm esc}^{\rm DTM}/\dot{N}_{\rm esc}^{\rm dustfree}$")
    ax_trans.set_title("box-integrated dust transmission")

    for ax, arr, title, color in [
        (ax_mint, med_int, "intrinsic photons by halo mass", "0.20"),
        (ax_mesc, med_esc, "escaped photons by halo mass", "#be123c"),
    ]:
        ax.fill_between(z, arr[:, 0], arr[:, 2], color=color, alpha=0.16, lw=0)
        ax.plot(z, arr[:, 1], color=color, marker="o", lw=1.8, label="DTM" if ax is ax_mesc else None)
        if ax is ax_mesc:
            ax.fill_between(z, med_esc_df[:, 0], med_esc_df[:, 2], color="#2563eb", alpha=0.10, lw=0)
            ax.plot(z, med_esc_df[:, 1], color="#2563eb", marker="^", lw=1.5, label="dustfree")
            ax.legend(fontsize=8, loc="lower left")
        ax.set_xlim(z.max() + 0.4, z.min() - 0.4)
        ax.set_ylim(8.0, 12.8)
        ax.set_xlabel("Redshift")
        ax.set_ylabel(r"weighted $\log M_{\rm halo}$")
        ax.set_title(title)

    im = ax_heat.imshow(count_heat, origin="lower", aspect="auto", cmap="Greys", vmin=0)
    ax_heat.set_xticks(np.arange(len(geom_rows)))
    ax_heat.set_xticklabels([f"{row.z:.1f}" for row in geom_rows])
    ax_heat.set_yticks(np.arange(len(MASS_BINS)))
    ax_heat.set_yticklabels([label for _lo, _hi, label in MASS_BINS])
    ax_heat.set_xlabel("Redshift")
    ax_heat.set_title("geometry-sample counts")
    for i in range(count_heat.shape[0]):
        for j in range(count_heat.shape[1]):
            color = "white" if count_heat[i, j] > 0.55 * np.nanmax(count_heat) else "black"
            ax_heat.text(j, i, f"{count_heat[i, j]:,}", ha="center", va="center", fontsize=7.2, color=color)
    cb = fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.02)
    cb.set_label("N")

    fig.suptitle("Lumina LyC data overview before geometry interpretation", fontsize=13, y=1.02)
    fig.savefig(FIG_POPULATION, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_POPULATION}", flush=True)


def plot_geometry_atlas(rows: list[GeomRow]) -> None:
    variables = [
        ("log_mhalo", r"$\log M_{\rm halo}$", np.linspace(11.0, 13.25, 46), "0.45"),
        ("log_mstar", r"$\log M_\star$", np.linspace(9.45, 11.45, 41), "0.45"),
        ("log_ndot", r"$\log \dot{N}_{\rm int}$", np.linspace(54.0, 56.4, 49), "#d97706"),
        ("log_fesc", r"$\log f_{\rm esc}$", np.linspace(-2.25, -0.70, 48), "both"),
        ("a50_df", r"$A_{50}^{\rm dustfree}$", np.linspace(0.24, 0.505, 54), "#2563eb"),
        ("gini_df", "Gini", np.linspace(0.0, 0.42, 54), "#2563eb"),
        ("dust_supp", r"$1-f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$", np.linspace(-0.05, 0.75, 54), "#be123c"),
    ]

    fig, axes = plt.subplots(len(variables), len(rows), figsize=(12.2, 13.2), sharey="row", constrained_layout=True)

    for col, row in enumerate(rows):
        for r, (name, label, bins, color) in enumerate(variables):
            ax = axes[r, col]
            if name == "log_fesc":
                log_df = np.log10(np.clip(row.fesc_df, 1.0e-9, None))
                log_dtm = np.log10(np.clip(row.fesc_dtm, 1.0e-9, None))
                hist_density(ax, log_df, bins, color="#2563eb", label="dustfree", alpha=0.22)
                hist_density(ax, log_dtm, bins, color="#be123c", label="DTM", alpha=0.22)
                if col == len(rows) - 1:
                    ax.legend(fontsize=7.4, loc="upper left")
            else:
                values = getattr(row, name)
                hist_density(ax, values, bins, color=str(color), alpha=0.30)
                if name == "log_mhalo":
                    for edge in [11.5, 12.0]:
                        ax.axvline(edge, color="0.25", lw=0.8, ls=":")
                if name == "log_mstar":
                    ax.axvline(9.5, color="0.25", lw=0.8, ls=":")

            if r == 0:
                ax.set_title(rf"$z={row.z:.1f}$" + "\n" + rf"$N={len(row.gid):,}$")
            if col == 0:
                ax.set_ylabel("density")
            else:
                ax.set_yticklabels([])
            if r == len(variables) - 1:
                ax.set_xlabel(label)
            else:
                ax.set_xlabel(label, labelpad=2)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Angular-map geometry sample: parent distributions and dynamic range", fontsize=13, y=1.01)
    fig.savefig(FIG_GEOM_ATLAS, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_GEOM_ATLAS}", flush=True)


def write_summary(rows: list[GeomRow]) -> None:
    lines = [
        "Lumina data overview summary",
        "=" * 38,
        "Geometry sample: common DTM+dustfree angular maps; pipeline threshold Mstar >= 10^9.5 Msun.",
        "",
        "snap z N logMhalo_p16_p50_p84 logMstar_p16_p50_p84 logNdot_p16_p50_p84 "
        "logfescDF_p16_p50_p84 logfescDTM_p16_p50_p84 A50_p16_p50_p84 "
        "Gini_p16_p50_p84 dustSupp_p16_p50_p84",
    ]
    for row in sorted(rows, key=lambda item: item.z):
        vals = [
            row.log_mhalo,
            row.log_mstar,
            row.log_ndot,
            np.log10(np.clip(row.fesc_df, 1.0e-9, None)),
            np.log10(np.clip(row.fesc_dtm, 1.0e-9, None)),
            row.a50_df,
            row.gini_df,
            row.dust_supp,
        ]
        pct = [np.nanpercentile(v, [16, 50, 84]) for v in vals]
        flat = " ".join(" ".join(f"{x:7.3f}" for x in p) for p in pct)
        lines.append(f"{row.snap:03d} {row.z:5.2f} {len(row.gid):7d} {flat}")

    with open(SUMMARY_PATH, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {SUMMARY_PATH}", flush=True)


def main() -> None:
    setup_style()
    rows = load_geom_rows()
    plot_population_overview(rows)
    plot_geometry_atlas(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
