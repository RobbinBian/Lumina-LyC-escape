#!/usr/bin/env python3
"""Figure 22: lower/upper density quartile median escape ratios by halo mass.

Quartile thresholds use all valid source halos in each snapshot. The middle
half is retained in the cache for population-wide photon-budget accounting,
but only the two outer groups enter the plotted ratio.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import CACHE_DIR, OUT_DIR  # noqa: E402
from lyc_plot_style import redshift_cmap_norm  # noqa: E402
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox  # noqa: E402

SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
MIN_COUNT = 2000
MASS_LIMITS = (7.85, 12.0)
REF_BAND = 0.02
FRAME_LW = 1.45
LINE_LW = 3.05
PANEL_GRID = "#e3e7ee"
RATIO_LABEL = (r"$f_{\rm esc}(<\Delta_{25\%})\ / \ "
               r"f_{\rm esc}(>\Delta_{75\%})$")


def cache_for(snap: int, variant: str) -> Path:
    return CACHE_DIR / (
        f"miralda_env_density_snap{snap:03d}_r10_grid256_{variant}_quartiles.npz"
    )


def low_high_ratio(medians: np.ndarray, counts: np.ndarray) -> np.ndarray:
    ok = ((counts[0] >= MIN_COUNT) & (counts[2] >= MIN_COUNT)
          & np.isfinite(medians[0]) & np.isfinite(medians[2])
          & (medians[0] >= 0.0) & (medians[2] > 0.0))
    return np.divide(medians[0], medians[2],
                     out=np.full(medians.shape[1], np.nan), where=ok)


def line_outline(lw: float, extra: float = 1.25) -> list[pe.AbstractPathEffect]:
    return [pe.Stroke(linewidth=float(lw) + float(extra), foreground="white"),
            pe.Normal()]


def setup_style() -> None:
    # Keep the existing 280.8-pt PDF width and manuscript font calibration.
    plt.rcParams.update({
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 13.71,
        "axes.labelsize": 14.90,
        "xtick.labelsize": 13.04,
        "ytick.labelsize": 13.04,
        "legend.fontsize": 11.14,
        "axes.linewidth": FRAME_LW,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "savefig.dpi": 360,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_rows(variant: str) -> list[dict]:
    missing = [str(cache_for(snap, variant)) for snap in SNAPS
               if not cache_for(snap, variant).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing quartile caches; use --build-caches. No figure was replaced.\n"
            + "\n".join(missing)
        )
    rows = []
    for snap in SNAPS:
        path = cache_for(snap, variant)
        with np.load(path, allow_pickle=False) as d:
            if ("delta_quartiles" not in d or "group_quantiles" not in d
                    or not np.array_equal(d["group_quantiles"], [0.25, 0.75])):
                raise ValueError(f"Not a quartile cache: {path}")
            medians = np.asarray(d["median_fesc"], float)
            counts = np.asarray(d["count"], float)
            intrinsic = np.asarray(d["ndot_int_sum"], float)
            escaped = np.asarray(d["ndot_esc_sum"], float)
            rows.append({
                "snap": snap,
                "z": float(d["z"]),
                "mass_centers": np.asarray(d["mass_centers"], float),
                "medians": medians,
                "counts": counts,
                "ratio": low_high_ratio(medians, counts),
                "delta_cuts": 10.0 ** np.asarray(d["delta_quartiles"], float),
                "intrinsic_share_high": float(intrinsic[2].sum() / intrinsic.sum()),
                "escaped_share_high": float(escaped[2].sum() / escaped.sum()),
                "catalog_path": str(d["catalog_path"]),
                "cache_path": str(path),
            })
    return rows


def write_summary(rows: list[dict], variant: str) -> Path:
    records = []
    for row in rows:
        records.append({
            "snapshot": row["snap"],
            "redshift": row["z"],
            "delta_25": float(row["delta_cuts"][0]),
            "delta_75": float(row["delta_cuts"][1]),
            "group_counts": row["counts"].sum(axis=1).astype(int).tolist(),
            "intrinsic_share_high": row["intrinsic_share_high"],
            "escaped_share_high": row["escaped_share_high"],
            "catalog_path": row["catalog_path"],
            "cache_path": row["cache_path"],
            "mass_bins": [
                {
                    "log10_mass_center": float(mass),
                    "n_low": int(row["counts"][0, j]),
                    "n_high": int(row["counts"][2, j]),
                    "median_low": float(row["medians"][0, j])
                        if np.isfinite(row["medians"][0, j]) else None,
                    "median_high": float(row["medians"][2, j])
                        if np.isfinite(row["medians"][2, j]) else None,
                    "ratio_low_high": float(row["ratio"][j])
                        if np.isfinite(row["ratio"][j]) else None,
                }
                for j, mass in enumerate(row["mass_centers"])
            ],
        })
    path = OUT_DIR / f"fig_env_ratio_curves_{variant}_summary.json"
    path.write_text(json.dumps({
        "group_quantiles": [0.25, 0.75],
        "ratio": "median(fesc | Delta < Delta_25) / median(fesc | Delta > Delta_75)",
        "radius_cmpc": 10.0,
        "mass_bin_width_dex": 0.25,
        "minimum_count_per_group": MIN_COUNT,
        "outside_star_term_included": False,
        "snapshots": records,
    }, indent=2, allow_nan=False) + "\n")
    return path


def build_snapshot(snap: int, variant: str, workers: int) -> None:
    env.VARIANT = variant
    env.compute_snapshot(
        snap=snap, radius_cmpc=10.0, grid_size=256,
        cat_chunk=1_000_000, fof_chunk=2_000_000, min_count=50,
        workers=workers, force=False, grouping="quartiles",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="dustfree", choices=("dustfree", "dtm"))
    ap.add_argument("--build-caches", action="store_true",
                    help="Compute missing quartile caches from raw halo catalogs.")
    ap.add_argument("--workers", type=int, default=1, help="FFT worker count.")
    ap.add_argument("--build-jobs", type=int, default=1,
                    help="Concurrent snapshot scans; CPU demand is jobs times workers.")
    args = ap.parse_args()
    if args.workers < 1 or args.build_jobs < 1:
        ap.error("--workers and --build-jobs must be positive")
    if args.build_caches:
        if args.build_jobs == 1:
            for snap in SNAPS:
                build_snapshot(snap, args.variant, args.workers)
        else:
            with ProcessPoolExecutor(max_workers=args.build_jobs) as pool:
                list(pool.map(build_snapshot, SNAPS,
                              [args.variant] * len(SNAPS), [args.workers] * len(SNAPS)))
    rows = load_rows(args.variant)
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmap, norm = redshift_cmap_norm()
    panel_left, panel_right, panel_top = 0.195, 0.97, 0.822
    fig, ax = plt.subplots(figsize=(3.9, 3.35))
    fig.subplots_adjust(left=panel_left, right=panel_right, bottom=0.175, top=panel_top)
    ax.axhspan(1.0 - REF_BAND, 1.0 + REF_BAND, color="0.88", alpha=0.55, lw=0)
    ax.axhline(1.0, color="0.45", lw=0.9, ls=":")
    plotted = []
    for row in sorted(rows, key=lambda r: -r["z"]):
        ratio = row["ratio"]
        window = ((row["mass_centers"] >= MASS_LIMITS[0])
                  & (row["mass_centers"] <= MASS_LIMITS[1]))
        plotted.extend(ratio[window & np.isfinite(ratio)])
        ax.plot(10.0 ** row["mass_centers"], ratio, color=cmap(norm(row["z"])),
                lw=LINE_LW, path_effects=line_outline(LINE_LW, extra=1.0), zorder=3.5)
    if not plotted:
        raise ValueError("No quartile mass bin meets the minimum count.")
    ax.set_xscale("log")
    ax.set_xlim(10.0 ** MASS_LIMITS[0], 10.0 ** MASS_LIMITS[1])
    ax.set_ylim(
        np.floor((min(min(plotted), 1.0 - REF_BAND) - 0.025) * 20) / 20,
        np.ceil((max(max(plotted), 1.0 + REF_BAND) + 0.025) * 20) / 20,
    )
    ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax.set_ylabel(RATIO_LABEL)
    for tick, label in zip(ax.get_xticks(), ax.get_xticklabels()):
        if np.isclose(np.log10(tick), MASS_LIMITS[1]):
            label.set_horizontalalignment("right")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)
    ax.annotate(rf"$\pm{100*REF_BAND:.0f}\%$",
                (10.0 ** (MASS_LIMITS[1] - 0.15), 1.0 + REF_BAND),
                fontsize=9.58, color="0.42", ha="right", va="bottom", zorder=5.0)

    cax = fig.add_axes([panel_left, panel_top, panel_right - panel_left, 0.02])
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    cbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    export_bbox = redshift_figure_bbox(fig, cbar)
    from lyc_plot_style import compact_figure_bbox
    export_bbox = compact_figure_bbox(fig, top=export_bbox.y1)

    out = OUT_DIR / f"fig_env_ratio_curves_{args.variant}.png"
    fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0)
    plt.close(fig)
    summary = write_summary(rows, args.variant)
    print(f"[write] {out}\n[write] {summary}", flush=True)
    if args.variant == "dustfree":
        text_fig = Path(__file__).resolve().parents[2] / "text/fig/fig22_env_ratio_curves.pdf"
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        shutil.copy2(out, text_fig.with_suffix(".png"))
        print(f"[sync] {text_fig}", flush=True)
    for row in rows:
        valid = row["ratio"][np.isfinite(row["ratio"])]
        print(f"z={row['z']:.5f}: low/high={valid.min():.5f}--{valid.max():.5f}; "
              f"upper-quarter intrinsic={row['intrinsic_share_high']:.6f}, "
              f"escaped={row['escaped_share_high']:.6f}", flush=True)


if __name__ == "__main__":
    main()
