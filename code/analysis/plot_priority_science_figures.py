#!/usr/bin/env python3
"""
Science-oriented priority figures after the Yeh+2023 baseline pass.

The full Yeh-style figures are useful calibration plots, but they are too broad
to carry the Lumina-specific argument by themselves.  This script uses the
existing cached data products to make a compact figure ladder:

  1. High-mass photon-budget takeover and THESAN-size subbox variance.
  2. Dust onset in paired DTM/dustfree catalogs.
  3. Rare massive-source concentration.
  4. Angular-map geometry atlas without subjective tercile labels.
  5. Source-age versus escape-physics bridge.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "figures" / "priority_science"
os.makedirs(OUT_DIR, exist_ok=True)

PRELIM_DIR = ROOT / "figures" / "prelim_science"
MULTIZ_DIR = ROOT / "figures" / "multi_z"
GEOM_DIR = ROOT / "figures" / "geometry_effects"

SCALAR_CACHE = PRELIM_DIR / "prelim_scalar_stats_v1.npz"
SUBBOX_CACHE = PRELIM_DIR / "prelim_subbox_env_stats_v1.npz"
STAR_AGE_CACHE = PRELIM_DIR / "prelim_star_age_stats_v1.npz"
SCREEN_CACHE = MULTIZ_DIR / "science_direction_screen_stats_v1.npz"
GEOM_CACHE = GEOM_DIR / "geometry_metrics_v1.npz"

FIG1 = OUT_DIR / "fig1_budget_takeover_subbox_variance.png"
FIG2 = OUT_DIR / "fig2_dust_onset_mass_redshift.png"
FIG3 = OUT_DIR / "fig3_rare_massive_leakers_tail.png"
FIG4 = OUT_DIR / "fig4_geometry_distribution_atlas.png"
FIG5 = OUT_DIR / "fig5_age_source_geometry_bridge.png"
SUMMARY = OUT_DIR / "priority_science_summary.txt"

L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
F_ESC_CLOUD = 0.18
STAR_AGE_EXCLUDE_SNAPS = {48}

LOGM_EDGES = np.arange(7.0, 13.55, 0.05)
LOGM_CENTERS = 0.5 * (LOGM_EDGES[:-1] + LOGM_EDGES[1:])

MASS_BINS = np.array([7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.5, 13.5])
MASS_LABELS = [
    "7-8",
    "8-9",
    "9-10",
    "10-10.5",
    "10.5-11",
    "11-11.5",
    "11.5+",
]
GEOM_MASS_BINS = [
    (11.0, 11.5, r"$11.0-11.5$"),
    (11.5, 12.0, r"$11.5-12.0$"),
    (12.0, 13.5, r"$\geq12.0$"),
]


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


def ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    num_arr = np.asarray(num, dtype=float)
    den_arr = np.asarray(den, dtype=float)
    return np.divide(num_arr, den_arr, out=np.full_like(num_arr, np.nan, dtype=float), where=den_arr > 0)


def z_sort(z: np.ndarray) -> np.ndarray:
    return np.argsort(z)[::-1]


def high_mass_share(hist: np.ndarray, threshold: float) -> np.ndarray:
    m = LOGM_CENTERS >= threshold
    return ratio(np.nansum(hist[:, m], axis=1), np.nansum(hist, axis=1))


def weighted_quantile_from_hist(hist: np.ndarray, quantile: float) -> np.ndarray:
    out = np.full(hist.shape[0], np.nan)
    for i, weights in enumerate(hist):
        total = np.nansum(weights)
        if total <= 0:
            continue
        order = np.argsort(LOGM_CENTERS)
        x = LOGM_CENTERS[order]
        w = weights[order]
        cdf = np.cumsum(w) / total
        out[i] = np.interp(quantile, cdf, x)
    return out


def apply_redshift_axis(ax, z: np.ndarray) -> None:
    ax.set_xlim(float(np.nanmax(z)) + 0.45, float(np.nanmin(z)) - 0.45)
    ax.set_xlabel("Redshift")


def plot_budget_takeover() -> None:
    scalar = np.load(SCALAR_CACHE)
    subbox = np.load(SUBBOX_CACHE)
    order = z_sort(scalar["z"])
    z = scalar["z"][order]
    esc = scalar["total_esc"][order] / V_BOX_CMPC3
    esc_df = scalar["total_esc_df"][order] / V_BOX_CMPC3
    intrinsic = scalar["total_int"][order] / V_BOX_CMPC3
    global_fesc = ratio(scalar["total_esc"][order], scalar["total_int"][order])
    mass_esc = scalar["mass_esc_hist"][order]
    mass_int = scalar["mass_int_hist"][order]

    sub_order = z_sort(subbox["z"])
    z_sub = subbox["z"][sub_order]
    cell_esc = subbox["cell_esc"][sub_order]
    cell_int = subbox["cell_int"][sub_order]
    sub_vol = float(subbox["subbox_length_cmpc"]) ** 3
    cell_rho = cell_esc / sub_vol
    cell_fesc = ratio(cell_esc, cell_int)

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.0), constrained_layout=True)
    ax_budget, ax_share, ax_mass, ax_sub = axes.ravel()

    ax_budget.plot(z, intrinsic, color="0.15", lw=2.0, marker="o", label="intrinsic")
    ax_budget.plot(z, esc_df, color="#2563eb", lw=1.8, marker="^", label="escaped, dustfree")
    ax_budget.plot(z, esc, color="#be123c", lw=1.8, marker="s", label="escaped, DTM")
    ax_budget.set_yscale("log")
    apply_redshift_axis(ax_budget, z)
    ax_budget.set_ylabel(r"Photon rate density [s$^{-1}$ cMpc$^{-3}$]")
    ax_budget.set_title("global LyC budget")
    ax_budget.legend(fontsize=8, loc="lower left")

    thresholds = [10.0, 10.5, 11.0, 11.5, 12.0]
    colors = ["#94a3b8", "#22c55e", "#f59e0b", "#ef4444", "#7c3aed"]
    for thr, color in zip(thresholds, colors):
        ax_share.plot(z, high_mass_share(mass_esc, thr), marker="o", lw=1.7, color=color, label=rf"$M>{thr:.1f}$")
    apply_redshift_axis(ax_share, z)
    ax_share.set_ylim(0.0, 1.02)
    ax_share.set_ylabel("DTM escaped-photon share")
    ax_share.set_title("high-mass takeover")
    ax_share.legend(fontsize=7.5, loc="upper left", ncol=2)

    q_int = np.array([weighted_quantile_from_hist(mass_int, q) for q in [0.16, 0.50, 0.84]])
    q_esc = np.array([weighted_quantile_from_hist(mass_esc, q) for q in [0.16, 0.50, 0.84]])
    ax_mass.fill_between(z, q_int[0], q_int[2], color="0.2", alpha=0.10, lw=0)
    ax_mass.plot(z, q_int[1], color="0.2", marker="o", lw=1.7, label="intrinsic")
    ax_mass.fill_between(z, q_esc[0], q_esc[2], color="#be123c", alpha=0.14, lw=0)
    ax_mass.plot(z, q_esc[1], color="#be123c", marker="s", lw=1.7, label="escaped, DTM")
    apply_redshift_axis(ax_mass, z)
    ax_mass.set_ylim(8.2, 12.2)
    ax_mass.set_ylabel(r"photon-weighted $\log M_{\rm halo}$")
    ax_mass.set_title("source mass scale")
    ax_mass.legend(fontsize=8, loc="upper left")

    p16, p50, p84 = np.nanpercentile(cell_rho, [16, 50, 84], axis=1)
    p05, p95 = np.nanpercentile(cell_rho, [5, 95], axis=1)
    ax_sub.fill_between(z_sub, p05, p95, color="#64748b", alpha=0.13, lw=0, label="5-95% subboxes")
    ax_sub.fill_between(z_sub, p16, p84, color="#64748b", alpha=0.25, lw=0, label="16-84% subboxes")
    ax_sub.plot(z_sub, p50, color="#334155", lw=1.8, marker="o", label="100 cMpc subbox median")
    ax_sub.plot(z, esc, color="#be123c", lw=1.8, marker="s", label="500 cMpc full box")
    ax_sub.set_yscale("log")
    apply_redshift_axis(ax_sub, z_sub)
    ax_sub.set_ylabel(r"$\rho_{\rm esc}^{\rm DTM}$ [s$^{-1}$ cMpc$^{-3}$]")
    ax_sub.set_title("THESAN-scale subbox variance")
    ax_sub.legend(fontsize=7.5, loc="lower left")

    fig.suptitle("Lumina baseline result: high-mass sources take over as the box becomes representative", y=1.02, fontsize=13)
    fig.savefig(FIG1, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG1}", flush=True)


def plot_dust_onset() -> None:
    data = np.load(SCREEN_CACHE)
    order = z_sort(data["dust_z"])
    z = data["dust_z"][order]
    total_ratio = data["dust_esc_ratio"][order]
    mass_ratio = data["dust_mass_bin_ratio"][order]
    mass_share = data["dust_mass_bin_esc_share_dtm"][order]

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.7), constrained_layout=True)
    ax_line, ax_ratio, ax_share = axes

    ax_line.plot(z, total_ratio, color="0.20", marker="o", lw=2.0, label="all haloes")
    for lo, color in [(10.5, "#22c55e"), (11.0, "#f59e0b"), (11.5, "#ef4444")]:
        idx = MASS_BINS[:-1] >= lo
        share = mass_share[:, idx]
        ratios = mass_ratio[:, idx]
        # Reconstruct the high-mass paired ratio from
        # DTM_i/DTM_total and DTM_i/DF_i:
        #   sum(DTM_i) / sum(DF_i) = sum(s_i) / sum(s_i/r_i)
        hi_ratio = ratio(np.nansum(share, axis=1), np.nansum(share / ratios, axis=1))
        ax_line.plot(z, hi_ratio, marker="o", lw=1.4, color=color, label=rf"$M>{lo:.1f}$")
    apply_redshift_axis(ax_line, z)
    ax_line.set_ylim(0.55, 1.03)
    ax_line.set_ylabel(r"$\dot{N}_{\rm esc}^{\rm DTM}/\dot{N}_{\rm esc}^{\rm dustfree}$")
    ax_line.set_title("box-integrated dust transmission")
    ax_line.legend(fontsize=7.5, loc="lower left")

    for ax, arr, title, cmap, vmin, vmax in [
        (ax_ratio, mass_ratio.T, "paired DTM/dustfree escaped ratio", "magma", 0.55, 1.02),
        (ax_share, mass_share.T, "DTM escaped-photon mass budget", "viridis", 0.0, 0.75),
    ]:
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(z)))
        ax.set_xticklabels([f"{x:.1f}" for x in z])
        ax.set_yticks(np.arange(len(MASS_LABELS)))
        ax.set_yticklabels(MASS_LABELS)
        ax.set_xlabel("Redshift")
        ax.set_title(title)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                txt = "-" if not np.isfinite(val) else f"{val:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7, color="white" if np.isfinite(val) and val < 0.75 else "black")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("ratio" if ax is ax_ratio else "share")

    fig.suptitle("Dust is a late-time, high-mass correction rather than a uniform rescaling", y=1.04, fontsize=13)
    fig.savefig(FIG2, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG2}", flush=True)


def plot_rare_tail() -> None:
    data = np.load(SCREEN_CACHE)
    order = z_sort(data["discovery_z"])
    z = data["discovery_z"][order]
    global_fesc = data["discovery_global_fesc"][order]
    halo_cuts = data["discovery_halo_cuts"][order]
    massive_esc_frac = data["discovery_massive_esc_frac"][order]
    bright_count_frac = data["discovery_bright_count_frac"][order]

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.75), constrained_layout=True)
    ax_mass, ax_bright, ax_leaker = axes

    ax_mass.plot(z, halo_cuts[:, 0], color="#be123c", marker="o", lw=1.9, label="50% escaped photons")
    ax_mass.plot(z, halo_cuts[:, 1], color="#f59e0b", marker="s", lw=1.7, label="80% escaped photons")
    apply_redshift_axis(ax_mass, z)
    ax_mass.set_ylim(8.5, 11.8)
    ax_mass.set_ylabel(r"$\log M_{\rm halo}$ threshold")
    ax_mass.set_title("where escaped photons come from")
    ax_mass.legend(fontsize=8, loc="upper left")

    labels = [r"$>10^9$", r"$>10^{10}$", r"$>10^{10.5}$", r"$>10^{11}$"]
    colors = ["#94a3b8", "#22c55e", "#f59e0b", "#ef4444"]
    for i, (label, color) in enumerate(zip(labels, colors)):
        ax_bright.plot(z, massive_esc_frac[:, i], marker="o", lw=1.6, color=color, label=label)
    apply_redshift_axis(ax_bright, z)
    ax_bright.set_ylim(0.0, 1.02)
    ax_bright.set_ylabel("fraction")
    ax_bright.set_title("massive-source contribution")
    ax_bright.legend(fontsize=7.2, loc="upper left", ncol=2)

    ax_leaker.plot(z, bright_count_frac[:, 0], color="#be123c", marker="o", lw=1.8, label="for 50% escaped photons")
    ax_leaker.plot(z, bright_count_frac[:, 1], color="#f59e0b", marker="s", lw=1.6, label="for 80% escaped photons")
    ax_leaker.set_yscale("log")
    apply_redshift_axis(ax_leaker, z)
    ax_leaker.set_ylim(1.0e-3, 0.35)
    ax_leaker.set_ylabel("halo number fraction")
    ax_leaker.set_title("rare-source concentration")
    ax_leaker.legend(fontsize=8, loc="upper left")

    fig.suptitle("Lumina turns the high-mass tail into a measurable population", y=1.04, fontsize=13)
    fig.savefig(FIG3, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG3}", flush=True)


def load_geom_rows() -> list[dict[str, np.ndarray | float | int]]:
    data = np.load(GEOM_CACHE)
    rows = []
    for snap in data["snaps"]:
        snap = int(snap)
        p = f"snap{snap:03d}_"
        rows.append(
            {
                "snap": snap,
                "z": float(data[p + "z"]),
                "log_mhalo": data[p + "log_mhalo"],
                "fesc_df": data[p + "fesc_df"],
                "fesc_dtm": data[p + "fesc_dtm"],
                "dust_supp": data[p + "dust_supp"],
                "a50_df": data[p + "a50_df"],
                "gini_df": data[p + "gini_df"],
                "top10_df": data[p + "top10_df"],
            }
        )
    return sorted(rows, key=lambda row: float(row["z"]), reverse=True)


def mass_bin_stat(row: dict[str, np.ndarray | float | int], key: str, func=np.nanmedian) -> np.ndarray:
    out = np.full(len(GEOM_MASS_BINS), np.nan)
    logm = row["log_mhalo"]
    if key == "log_fesc_df":
        values = np.log10(np.clip(row["fesc_df"], 1.0e-9, None))
    else:
        values = row[key]
    for i, (lo, hi, _label) in enumerate(GEOM_MASS_BINS):
        m = (logm >= lo) & (logm < hi) & np.isfinite(values)
        if np.count_nonzero(m) >= 10:
            out[i] = func(values[m])
    return out


def plot_geometry_atlas() -> None:
    rows = load_geom_rows()
    z = np.array([row["z"] for row in rows])
    stats = {
        "N": np.zeros((len(GEOM_MASS_BINS), len(rows))),
        "A50": np.zeros((len(GEOM_MASS_BINS), len(rows))),
        "Gini": np.zeros((len(GEOM_MASS_BINS), len(rows))),
        "logfesc": np.zeros((len(GEOM_MASS_BINS), len(rows))),
        "dust": np.zeros((len(GEOM_MASS_BINS), len(rows))),
    }
    for j, row in enumerate(rows):
        logm = row["log_mhalo"]
        for i, (lo, hi, _label) in enumerate(GEOM_MASS_BINS):
            sel = (logm >= lo) & (logm < hi)
            stats["N"][i, j] = np.count_nonzero(sel)
        stats["A50"][:, j] = mass_bin_stat(row, "a50_df")
        stats["Gini"][:, j] = mass_bin_stat(row, "gini_df")
        stats["logfesc"][:, j] = mass_bin_stat(row, "log_fesc_df")
        stats["dust"][:, j] = mass_bin_stat(row, "dust_supp")

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6), constrained_layout=True)
    panels = [
        ("N", "geometry-map counts", "Greys", None, None),
        ("logfesc", r"median $\log f_{\rm esc}^{\rm dustfree}$", "Blues", -1.25, -0.72),
        ("A50", r"median $A_{50}^{\rm dustfree}$", "Blues", 0.30, 0.50),
        ("Gini", "median Gini", "Oranges", 0.0, 0.25),
        ("dust", "median dust suppression", "Reds", 0.0, 0.6),
    ]
    for ax, (key, title, cmap, vmin, vmax) in zip(axes.ravel()[:5], panels):
        arr = stats[key]
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(np.arange(len(rows)))
        ax.set_xticklabels([f"{row['z']:.1f}" for row in rows])
        ax.set_yticks(np.arange(len(GEOM_MASS_BINS)))
        ax.set_yticklabels([label for _lo, _hi, label in GEOM_MASS_BINS])
        ax.set_xlabel("Redshift")
        ax.set_title(title)
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                if key == "N":
                    txt = f"{int(val):,}"
                else:
                    txt = "-" if not np.isfinite(val) else f"{val:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.2)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(key)

    ax = axes.ravel()[5]
    for i, (lo, hi, label) in enumerate(GEOM_MASS_BINS):
        ax.plot(z, stats["A50"][i], marker="o", lw=1.7, label=label)
    apply_redshift_axis(ax, z)
    ax.set_ylim(0.25, 0.51)
    ax.set_ylabel(r"median $A_{50}^{\rm dustfree}$")
    ax.set_title("A50 dynamic range and saturation")
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Yeh Fig.12-style geometry variables: show full distributions before labels", y=1.02, fontsize=13)
    fig.savefig(FIG4, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG4}", flush=True)


def plot_age_bridge() -> None:
    age = np.load(STAR_AGE_CACHE)
    keep = np.array([int(snap) not in STAR_AGE_EXCLUDE_SNAPS for snap in age["snap"]])
    order = z_sort(age["z"][keep])
    z = age["z"][keep][order]
    hist_int = age["hist_int"][keep][order]
    hist_esc = age["hist_esc"][keep][order]
    centers = age["age_centers_myr"]
    edges = age["age_edges_myr"]
    screen = np.load(SCREEN_CACHE)

    limits = [3.0, 5.0, 10.0, 30.0]
    frac_int = np.zeros((len(z), len(limits)))
    frac_esc = np.zeros_like(frac_int)
    for i in range(len(z)):
        for j, lim in enumerate(limits):
            m = centers <= lim
            frac_int[i, j] = ratio(np.sum(hist_int[i, m]), np.sum(hist_int[i]))
            frac_esc[i, j] = ratio(np.sum(hist_esc[i, m]), np.sum(hist_esc[i]))

    geom_rows = load_geom_rows()
    z_g = np.array([row["z"] for row in geom_rows])
    a50 = np.array([np.nanmedian(row["a50_df"]) for row in geom_rows])
    gini = np.array([np.nanmedian(row["gini_df"]) for row in geom_rows])
    dust_z = screen["dust_z"]
    dust_loss = 1.0 - screen["dust_esc_ratio"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)
    ax_age, ax_geom, ax_dust = axes

    colors = ["#94a3b8", "#22c55e", "#f59e0b", "#ef4444"]
    for j, (lim, color) in enumerate(zip(limits, colors)):
        ax_age.plot(z, frac_int[:, j], color=color, lw=1.4, ls="--", marker="o", label=rf"intrinsic $<{lim:g}$ Myr")
        ax_age.plot(z, frac_esc[:, j], color=color, lw=1.8, ls="-", marker="s", label=rf"escaped $<{lim:g}$ Myr")
    apply_redshift_axis(ax_age, z)
    ax_age.set_ylim(0.0, 1.02)
    ax_age.set_ylabel("photon fraction")
    ax_age.set_title("young stars set the source term")
    ax_age.legend(fontsize=6.8, loc="lower left", ncol=2)

    ax_geom.plot(z_g, a50, color="#2563eb", marker="o", lw=1.8, label=r"median $A_{50}$")
    ax_geom_t = ax_geom.twinx()
    ax_geom_t.plot(z_g, gini, color="#f97316", marker="s", lw=1.6, label="median Gini")
    apply_redshift_axis(ax_geom, z_g)
    ax_geom.set_ylim(0.35, 0.50)
    ax_geom_t.set_ylim(0.0, 0.14)
    ax_geom.set_ylabel(r"$A_{50}^{\rm dustfree}$", color="#2563eb")
    ax_geom_t.set_ylabel("Gini", color="#f97316")
    ax_geom.set_title("geometry evolves and saturates")
    lines, labels = ax_geom.get_legend_handles_labels()
    lines2, labels2 = ax_geom_t.get_legend_handles_labels()
    ax_geom.legend(lines + lines2, labels + labels2, fontsize=8, loc="lower right")

    order_d = z_sort(dust_z)
    ax_dust.plot(dust_z[order_d], dust_loss[order_d], color="#be123c", marker="o", lw=1.9, label="all haloes")
    mass_ratio = screen["dust_mass_bin_ratio"][order_d]
    z_d = dust_z[order_d]
    for i, label in [(5, "11-11.5"), (6, "11.5+")]:
        ax_dust.plot(z_d, 1.0 - mass_ratio[:, i], marker="s", lw=1.5, label=label)
    apply_redshift_axis(ax_dust, z_d)
    ax_dust.set_ylim(-0.02, 0.55)
    ax_dust.set_ylabel("escaped-photon dust loss")
    ax_dust.set_title("dust becomes late and massive")
    ax_dust.legend(fontsize=8, loc="upper left")

    fig.suptitle("Bridge result: source age is young; escape scatter needs ISM/CGM geometry and dust", y=1.04, fontsize=13)
    fig.savefig(FIG5, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG5}", flush=True)


def write_summary() -> None:
    screen = np.load(SCREEN_CACHE)
    scalar = np.load(SCALAR_CACHE)
    lines = [
        "Priority science figure summary",
        "=" * 40,
        "",
        "Generated figures:",
        f"  {FIG1}",
        f"  {FIG2}",
        f"  {FIG3}",
        f"  {FIG4}",
        f"  {FIG5}",
        "",
        "Key cached numbers:",
        "  z   global_fesc_DTM   escaped_share_M>10.5   DTM/dustfree_escaped",
    ]
    order = np.argsort(screen["discovery_z"])
    for i in order:
        z = float(screen["discovery_z"][i])
        gf = float(screen["discovery_global_fesc"][i])
        share = float(screen["discovery_massive_esc_frac"][i, 2])
        j = int(np.argmin(np.abs(screen["dust_z"] - z)))
        dr = float(screen["dust_esc_ratio"][j])
        lines.append(f"  {z:5.2f}      {gf:8.4f}             {share:8.3f}              {dr:8.3f}")

    with open(SUMMARY, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {SUMMARY}", flush=True)


def main() -> None:
    setup_style()
    plot_budget_takeover()
    plot_dust_onset()
    plot_rare_tail()
    plot_geometry_atlas()
    plot_age_bridge()
    write_summary()


if __name__ == "__main__":
    main()
