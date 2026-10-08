#!/usr/bin/env python3
"""
Connect escape-channel geometry to the LyC escape budget.

This figure treats A50 as a classifier rather than the main science axis:
within each redshift and halo-mass bin, galaxies are split into narrow,
middle, and broad dust-free escape-channel terciles.  We then ask whether
the broad-channel systems differ mainly in intrinsic LyC production, in
dust-free escape fraction, in dust attenuation, or in their escaped-photon
budget contribution.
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
OUT_DIR = ROOT / "figures" / "geometry_story"
os.makedirs(OUT_DIR, exist_ok=True)

FIG_PATH = OUT_DIR / "escape_channel_decomposition.png"
SUMMARY_PATH = OUT_DIR / "escape_channel_decomposition_summary.txt"

MASS_BINS = [
    (11.0, 11.5, r"$11.0\leq\log M_{\rm halo}<11.5$"),
    (11.5, 12.0, r"$11.5\leq\log M_{\rm halo}<12.0$"),
    (12.0, 13.5, r"$\log M_{\rm halo}\geq12.0$"),
]

GROUPS = [
    ("narrow", "#7c2d12"),
    ("middle", "#64748b"),
    ("broad", "#2563eb"),
]

MIN_GROUP = 10


@dataclass
class Row:
    snap: int
    z: float
    log_mhalo: np.ndarray
    log_mstar: np.ndarray
    log_sfr: np.ndarray
    log_ndot: np.ndarray
    fesc_df: np.ndarray
    fesc_dtm: np.ndarray
    nesc_dtm: np.ndarray
    dust_supp: np.ndarray
    a50_df: np.ndarray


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
    rows: list[Row] = []
    for snap in data["snaps"]:
        snap = int(snap)
        p = f"snap{snap:03d}_"
        rows.append(
            Row(
                snap=snap,
                z=float(data[p + "z"]),
                log_mhalo=data[p + "log_mhalo"],
                log_mstar=data[p + "log_mstar"],
                log_sfr=data[p + "log_sfr"],
                log_ndot=data[p + "log_ndot"],
                fesc_df=data[p + "fesc_df"],
                fesc_dtm=data[p + "fesc_dtm"],
                nesc_dtm=data[p + "nesc_dtm"],
                dust_supp=data[p + "dust_supp"],
                a50_df=data[p + "a50_df"],
            )
        )
    return sorted(rows, key=lambda row: row.z)


def select_mass(row: Row, ibin: int) -> np.ndarray:
    lo, hi, _label = MASS_BINS[ibin]
    return (row.log_mhalo >= lo) & (row.log_mhalo < hi)


def tercile_masks(a50: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q1, q2 = np.nanpercentile(a50, [33.333, 66.667])
    return a50 <= q1, (a50 > q1) & (a50 < q2), a50 >= q2


def median_or_nan(values: np.ndarray) -> float:
    return float(np.nanmedian(values)) if values.size else np.nan


def compute_table(rows: list[Row]) -> list[dict[str, float | int | str]]:
    table: list[dict[str, float | int | str]] = []
    for row in rows:
        for ibin, (_lo, _hi, label) in enumerate(MASS_BINS):
            sel = select_mass(row, ibin)
            if np.count_nonzero(sel) < 3 * MIN_GROUP:
                continue

            a = row.a50_df[sel]
            masks = tercile_masks(a)
            arrays = {
                "log_ndot": row.log_ndot[sel],
                "log_mstar": row.log_mstar[sel],
                "log_sfr": row.log_sfr[sel],
                "fesc_df": row.fesc_df[sel],
                "fesc_dtm": row.fesc_dtm[sel],
                "nesc_dtm": row.nesc_dtm[sel],
                "dust_supp": row.dust_supp[sel],
                "a50": row.a50_df[sel],
            }
            total_nesc = np.nansum(arrays["nesc_dtm"])

            for (name, _color), mask in zip(GROUPS, masks):
                if np.count_nonzero(mask) < MIN_GROUP:
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    transmission = arrays["fesc_dtm"][mask] / arrays["fesc_df"][mask]
                table.append(
                    {
                        "snap": row.snap,
                        "z": row.z,
                        "mass_bin": ibin,
                        "mass_label": label,
                        "group": name,
                        "n": int(np.count_nonzero(mask)),
                        "median_a50": median_or_nan(arrays["a50"][mask]),
                        "median_log_ndot": median_or_nan(arrays["log_ndot"][mask]),
                        "median_log_mstar": median_or_nan(arrays["log_mstar"][mask]),
                        "median_log_sfr": median_or_nan(arrays["log_sfr"][mask]),
                        "median_log_fesc_df": median_or_nan(np.log10(np.clip(arrays["fesc_df"][mask], 1.0e-9, None))),
                        "median_log_fesc_dtm": median_or_nan(np.log10(np.clip(arrays["fesc_dtm"][mask], 1.0e-9, None))),
                        "median_dust_supp": median_or_nan(arrays["dust_supp"][mask]),
                        "median_dust_transmission": median_or_nan(transmission),
                        "dtm_escaped_share": float(np.nansum(arrays["nesc_dtm"][mask]) / total_nesc) if total_nesc > 0 else np.nan,
                    }
                )
    return table


def find_row(table: list[dict[str, float | int | str]], z: float, mass_bin: int, group: str):
    for item in table:
        if item["z"] == z and item["mass_bin"] == mass_bin and item["group"] == group:
            return item
    return None


def plot_decomposition(rows: list[Row], table: list[dict[str, float | int | str]]) -> None:
    z_values = np.array([row.z for row in rows])
    fig, axes = plt.subplots(len(MASS_BINS), 4, figsize=(13.6, 8.2), sharex=True, constrained_layout=True)

    y_specs = [
        ("median_log_ndot", r"median $\log \dot{N}_{\rm int}$", "source term"),
        ("median_log_fesc_df", r"median $\log f_{\rm esc}^{\rm dustfree}$", "gas geometry escape"),
        ("median_dust_supp", r"median dust suppression", "dust attenuation"),
        ("dtm_escaped_share", r"DTM escaped-photon share", "budget consequence"),
    ]

    for ibin, (_lo, _hi, label) in enumerate(MASS_BINS):
        for col, (key, ylabel, title) in enumerate(y_specs):
            ax = axes[ibin, col]
            for group, color in GROUPS:
                y = []
                for z in z_values:
                    item = find_row(table, float(z), ibin, group)
                    y.append(np.nan if item is None else float(item[key]))
                y = np.array(y, dtype=float)
                ok = np.isfinite(y)
                if np.count_nonzero(ok) == 0:
                    continue
                ax.plot(z_values[ok], y[ok], marker="o", ms=3.4, lw=1.9, color=color, label=group)

            if key == "dtm_escaped_share":
                ax.axhline(1.0 / 3.0, color="0.55", lw=0.8, ls=":")
                ax.set_ylim(0.0, 0.86)
            if key == "median_dust_supp":
                ax.axhline(0.0, color="0.55", lw=0.8, ls=":")
                ax.set_ylim(-0.03, 0.64)
            if key == "median_log_fesc_df":
                ax.set_ylim(-2.15, -0.72)
            if key == "median_log_ndot":
                ax.set_ylim(54.0, 56.3)

            ax.set_xlim(z_values.max() + 0.25, z_values.min() - 0.25)
            if ibin == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(label + "\n" + ylabel)
            elif ibin == len(MASS_BINS) - 1:
                ax.set_ylabel(ylabel)
            if ibin == len(MASS_BINS) - 1:
                ax.set_xlabel("Redshift")
            else:
                ax.set_xticklabels([])
            ax.tick_params(which="both", direction="in", top=True, right=True)

    axes[0, -1].legend(loc="upper right", fontsize=8)
    fig.suptitle("A50 as a channel classifier: source, gas geometry, dust, and escaped-photon budget", y=1.02, fontsize=13)
    fig.savefig(FIG_PATH, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {FIG_PATH}", flush=True)


def write_summary(table: list[dict[str, float | int | str]]) -> None:
    lines = [
        "Escape-channel decomposition summary",
        "=" * 44,
        "Groups are A50 terciles inside each redshift and halo-mass bin.",
        "narrow = lower tercile; broad = upper tercile.",
        "",
        "snap z mass_bin group N median_A50 logNdot logfesc_df dust_supp DTM_escaped_share",
    ]
    for item in table:
        lines.append(
            f"{int(item['snap']):03d} {float(item['z']):5.2f} {int(item['mass_bin'])} "
            f"{item['group']:>6s} {int(item['n']):6d} {float(item['median_a50']):7.3f} "
            f"{float(item['median_log_ndot']):7.3f} {float(item['median_log_fesc_df']):8.3f} "
            f"{float(item['median_dust_supp']):8.3f} {float(item['dtm_escaped_share']):8.3f}"
        )
    with open(SUMMARY_PATH, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {SUMMARY_PATH}", flush=True)


def main() -> None:
    setup_style()
    rows = load_rows()
    table = compute_table(rows)
    plot_decomposition(rows, table)
    write_summary(table)


if __name__ == "__main__":
    main()
