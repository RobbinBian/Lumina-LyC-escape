#!/usr/bin/env python3
"""
One-figure mass-redshift synthesis for the Lumina LyC baseline.

This consolidates the repeated heatmap information from the priority figures
into one linked view.  The top row uses the full paired DTM/dustfree catalogs;
the bottom row uses the massive angular-map subset.  All panels use redshift as
the horizontal axis, and mass bins are encoded consistently by color/line style.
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
SCREEN_CACHE = MULTIZ_DIR / "science_direction_screen_stats_v1.npz"
GEOM_CACHE = GEOM_DIR / "geometry_metrics_v1.npz"

OUT_FIG = OUT_DIR / "fig6_integrated_mass_redshift_synthesis.png"
OUT_TXT = OUT_DIR / "fig6_integrated_mass_redshift_synthesis_summary.txt"

L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
MASS_BINS = np.array([7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.5, 13.5])
MASS_LABELS = [
    r"$10^7$-$10^8$",
    r"$10^8$-$10^9$",
    r"$10^9$-$10^{10}$",
    r"$10^{10}$-$10^{10.5}$",
    r"$10^{10.5}$-$10^{11}$",
    r"$10^{11}$-$10^{11.5}$",
    r"$>10^{11.5}$",
]
MASS_COLORS = [
    "#d1d5db",
    "#94a3b8",
    "#64748b",
    "#22c55e",
    "#eab308",
    "#f97316",
    "#be123c",
]

GEOM_MASS_BINS = [
    (11.0, 11.5, r"$11.0$-$11.5$", "#2563eb"),
    (11.5, 12.0, r"$11.5$-$12.0$", "#f59e0b"),
    (12.0, 13.5, r"$\geq12.0$", "#ef4444"),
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


def z_desc_order(z: np.ndarray) -> np.ndarray:
    return np.argsort(z)[::-1]


def z_asc_order(z: np.ndarray) -> np.ndarray:
    return np.argsort(z)


def set_redshift_axis(ax, z: np.ndarray) -> None:
    ax.set_xlim(float(np.nanmax(z)) + 0.45, float(np.nanmin(z)) - 0.45)
    ax.set_xlabel("Redshift")


def load_geometry_stats():
    data = np.load(GEOM_CACHE)
    rows = []
    for snap in data["snaps"]:
        snap = int(snap)
        p = f"snap{snap:03d}_"
        row = {
            "snap": snap,
            "z": float(data[p + "z"]),
            "log_mhalo": data[p + "log_mhalo"],
            "fesc_df": data[p + "fesc_df"],
            "dust_supp": data[p + "dust_supp"],
            "a50": data[p + "a50_df"],
            "gini": data[p + "gini_df"],
        }
        rows.append(row)
    rows = sorted(rows, key=lambda item: float(item["z"]), reverse=True)

    z = np.array([row["z"] for row in rows])
    n = np.zeros((len(GEOM_MASS_BINS), len(rows)))
    logf = np.full_like(n, np.nan, dtype=float)
    dust = np.full_like(n, np.nan, dtype=float)
    a50 = np.full_like(n, np.nan, dtype=float)
    gini = np.full_like(n, np.nan, dtype=float)

    for j, row in enumerate(rows):
        logm = row["log_mhalo"]
        for i, (lo, hi, _label, _color) in enumerate(GEOM_MASS_BINS):
            m = (logm >= lo) & (logm < hi)
            n[i, j] = np.count_nonzero(m)
            if n[i, j] < 10:
                continue
            logf[i, j] = np.nanmedian(np.log10(np.clip(row["fesc_df"][m], 1.0e-9, None)))
            dust[i, j] = np.nanmedian(row["dust_supp"][m])
            a50[i, j] = np.nanmedian(row["a50"][m])
            gini[i, j] = np.nanmedian(row["gini"][m])
    return {"z": z, "n": n, "logf": logf, "dust": dust, "a50": a50, "gini": gini}


def high_mass_ratio_from_bins(mass_ratio: np.ndarray, mass_share: np.ndarray, lo: float) -> np.ndarray:
    mask = MASS_BINS[:-1] >= lo
    share = mass_share[:, mask]
    ratios = mass_ratio[:, mask]
    return ratio(np.nansum(share, axis=1), np.nansum(share / ratios, axis=1))


def plot() -> None:
    setup_style()
    scalar = np.load(SCALAR_CACHE)
    subbox = np.load(SUBBOX_CACHE)
    screen = np.load(SCREEN_CACHE)
    geom = load_geometry_stats()

    scalar_order = z_desc_order(scalar["z"])
    z_scalar = scalar["z"][scalar_order]
    rho_int = scalar["total_int"][scalar_order] / V_BOX_CMPC3
    rho_df = scalar["total_esc_df"][scalar_order] / V_BOX_CMPC3
    rho_dtm = scalar["total_esc"][scalar_order] / V_BOX_CMPC3

    sub_order = z_desc_order(subbox["z"])
    z_sub = subbox["z"][sub_order]
    sub_vol = float(subbox["subbox_length_cmpc"]) ** 3
    cell_rho = subbox["cell_esc"][sub_order] / sub_vol
    cell_p16, cell_p50, cell_p84 = np.nanpercentile(cell_rho, [16, 50, 84], axis=1)

    dust_order = z_desc_order(screen["dust_z"])
    z_dust = screen["dust_z"][dust_order]
    dust_global = screen["dust_esc_ratio"][dust_order]
    mass_ratio = screen["dust_mass_bin_ratio"][dust_order]
    mass_share = screen["dust_mass_bin_esc_share_dtm"][dust_order]

    fig, axes = plt.subplots(2, 3, figsize=(14.6, 7.6), constrained_layout=True)
    ax_global, ax_stack, ax_trans = axes[0]
    ax_n, ax_escape, ax_geom = axes[1]

    # Full catalog: global context with subbox variance.
    ax_global.fill_between(z_sub, cell_p16, cell_p84, color="#64748b", alpha=0.18, lw=0, label="100 cMpc subboxes, 16-84%")
    ax_global.plot(z_scalar, rho_int, color="0.15", lw=2.0, marker="o", label="intrinsic")
    ax_global.plot(z_scalar, rho_df, color="#2563eb", lw=1.8, marker="^", label="escaped, dustfree")
    ax_global.plot(z_scalar, rho_dtm, color="#be123c", lw=1.8, marker="s", label="escaped, DTM")
    ax_global.set_yscale("log")
    set_redshift_axis(ax_global, z_scalar)
    ax_global.set_ylabel(r"Photon rate density [s$^{-1}$ cMpc$^{-3}$]")
    ax_global.set_title("global budget and subbox scatter")
    ax_global.legend(fontsize=7.3, loc="lower left")

    # Full catalog: escaped-photon budget by mass, as one stacked view.
    asc = z_asc_order(z_dust)
    z_asc = z_dust[asc]
    share_asc = mass_share[asc]
    residual = np.clip(1.0 - np.nansum(share_asc, axis=1), 0.0, 1.0)
    stack_arrays = [residual] + [share_asc[:, i] for i in range(share_asc.shape[1])]
    stack_labels = [r"$<10^7$ / outside"] + MASS_LABELS
    stack_colors = ["#f3f4f6"] + MASS_COLORS
    ax_stack.stackplot(z_asc, stack_arrays, colors=stack_colors, labels=stack_labels, linewidth=0.0)
    set_redshift_axis(ax_stack, z_dust)
    ax_stack.set_ylim(0.0, 1.0)
    ax_stack.set_ylabel("DTM escaped-photon share")
    ax_stack.set_title("mass budget, all paired haloes")
    ax_stack.legend(fontsize=6.6, loc="center left", bbox_to_anchor=(1.01, 0.5))

    # Full catalog: paired dust transmission, same mass bins/colors.
    ax_trans.plot(z_dust, dust_global, color="0.15", marker="o", lw=2.1, label="all")
    for i, (label, color) in enumerate(zip(MASS_LABELS, MASS_COLORS)):
        vals = mass_ratio[:, i]
        ok = np.isfinite(vals)
        if np.count_nonzero(ok) >= 2:
            lw = 1.2 if i < 4 else 1.8
            alpha = 0.55 if i < 4 else 1.0
            ax_trans.plot(z_dust[ok], vals[ok], marker="o", ms=3.4, lw=lw, alpha=alpha, color=color, label=label)
    for lo, ls in [(10.5, ":"), (11.5, "--")]:
        vals = high_mass_ratio_from_bins(mass_ratio, mass_share, lo)
        ax_trans.plot(z_dust, vals, color="0.1", ls=ls, lw=1.2, label=rf"$M>{lo:.1f}$ combined")
    set_redshift_axis(ax_trans, z_dust)
    ax_trans.set_ylim(0.55, 1.03)
    ax_trans.set_ylabel(r"$\dot{N}_{\rm esc}^{\rm DTM}/\dot{N}_{\rm esc}^{\rm dustfree}$")
    ax_trans.set_title("dust transmission by mass")
    ax_trans.legend(fontsize=6.5, loc="lower left", ncol=2)

    # Angular-map subset: counts, so the reader sees where statistics are weak.
    z_g = geom["z"]
    for i, (_lo, _hi, label, color) in enumerate(GEOM_MASS_BINS):
        y = geom["n"][i]
        ok = y > 0
        ax_n.plot(z_g[ok], y[ok], color=color, lw=1.8, marker="o", label=label)
        for xval, yval in zip(z_g[ok], y[ok]):
            ax_n.text(xval, yval * 1.12, f"{int(yval):,}", color=color, fontsize=6.5, ha="center")
    ax_n.set_yscale("log")
    set_redshift_axis(ax_n, z_g)
    ax_n.set_ylim(20, 8.0e4)
    ax_n.set_ylabel("Angular-map haloes")
    ax_n.set_title(r"geometry subset counts ($M_\star\geq10^{9.5}M_\odot$)")
    ax_n.legend(fontsize=8, loc="upper left")

    # Angular-map subset: escape fraction and dust suppression together.
    ax_escape_t = ax_escape.twinx()
    escape_lines = []
    escape_labels = []
    for i, (_lo, _hi, label, color) in enumerate(GEOM_MASS_BINS):
        logf = geom["logf"][i]
        dust = geom["dust"][i]
        ok_f = np.isfinite(logf)
        ok_d = np.isfinite(dust)
        ln1 = ax_escape.plot(z_g[ok_f], logf[ok_f], color=color, lw=1.8, marker="o", label=label)[0]
        ax_escape_t.plot(z_g[ok_d], dust[ok_d], color=color, lw=1.5, ls="--", marker="s", alpha=0.85)
        escape_lines.append(ln1)
        escape_labels.append(label)
    set_redshift_axis(ax_escape, z_g)
    ax_escape.set_ylim(-1.2, -0.72)
    ax_escape_t.set_ylim(0.0, 0.62)
    ax_escape.set_ylabel(r"median $\log f_{\rm esc}^{\rm dustfree}$")
    ax_escape_t.set_ylabel("median dust suppression", color="0.35")
    ax_escape.set_title("escape level and dust loss")
    ax_escape.legend(escape_lines, escape_labels, fontsize=8, loc="lower left", title=r"$\log M_{\rm halo}$")
    ax_escape.text(0.02, 0.93, "solid: dustfree fesc\n dashed: dust suppression", transform=ax_escape.transAxes, fontsize=7.5, va="top")

    # Angular-map subset: morphology metrics together.
    ax_geom_t = ax_geom.twinx()
    for i, (_lo, _hi, label, color) in enumerate(GEOM_MASS_BINS):
        a50 = geom["a50"][i]
        gini = geom["gini"][i]
        ok_a = np.isfinite(a50)
        ok_g = np.isfinite(gini)
        ax_geom.plot(z_g[ok_a], a50[ok_a], color=color, lw=1.8, marker="o", label=label)
        ax_geom_t.plot(z_g[ok_g], gini[ok_g], color=color, lw=1.5, ls="--", marker="s", alpha=0.85)
    set_redshift_axis(ax_geom, z_g)
    ax_geom.set_ylim(0.25, 0.505)
    ax_geom_t.set_ylim(0.0, 0.24)
    ax_geom.set_ylabel(r"median $A_{50}^{\rm dustfree}$")
    ax_geom_t.set_ylabel("median Gini", color="0.35")
    ax_geom.set_title("geometry broadens and saturates")
    ax_geom.text(0.02, 0.93, "solid: A50\n dashed: Gini", transform=ax_geom.transAxes, fontsize=7.5, va="top")

    for ax in axes.ravel():
        ax.tick_params(which="both", direction="in", top=True, right=True)

    fig.suptitle("Lumina LyC mass-redshift synthesis: budget, dust, and geometry in one linked view", fontsize=13, y=1.02)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_FIG}", flush=True)

    write_summary(z_dust, mass_share, mass_ratio, geom)


def write_summary(z_dust: np.ndarray, mass_share: np.ndarray, mass_ratio: np.ndarray, geom: dict[str, np.ndarray]) -> None:
    lines = [
        "Integrated mass-redshift synthesis summary",
        "=" * 48,
        "",
        "Full catalog paired DTM/dustfree quantities:",
        "z  share_M>10.5  share_M>11.5  ratio_all  ratio_M>10.5  ratio_M>11.5",
    ]
    screen = np.load(SCREEN_CACHE)
    order = z_desc_order(screen["dust_z"])
    global_ratio = screen["dust_esc_ratio"][order]
    for j, z in enumerate(z_dust):
        hi105 = np.nansum(mass_share[j, MASS_BINS[:-1] >= 10.5])
        hi115 = np.nansum(mass_share[j, MASS_BINS[:-1] >= 11.5])
        r105 = high_mass_ratio_from_bins(mass_ratio[j : j + 1], mass_share[j : j + 1], 10.5)[0]
        r115 = high_mass_ratio_from_bins(mass_ratio[j : j + 1], mass_share[j : j + 1], 11.5)[0]
        lines.append(f"{z:5.2f}     {hi105:8.3f}      {hi115:8.3f}   {global_ratio[j]:8.3f}      {r105:8.3f}      {r115:8.3f}")

    lines.extend(
        [
            "",
            "Angular-map subset medians by halo-mass bin:",
            "z mass_bin N logfesc_df dust_supp A50 Gini",
        ]
    )
    for j, z in enumerate(geom["z"]):
        for i, (_lo, _hi, label, _color) in enumerate(GEOM_MASS_BINS):
            lines.append(
                f"{z:5.2f} {label:>10s} {int(geom['n'][i, j]):7d} "
                f"{geom['logf'][i, j]:8.3f} {geom['dust'][i, j]:8.3f} {geom['a50'][i, j]:8.3f} {geom['gini'][i, j]:8.3f}"
            )

    with open(OUT_TXT, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {OUT_TXT}", flush=True)


def main() -> None:
    plot()


if __name__ == "__main__":
    main()
