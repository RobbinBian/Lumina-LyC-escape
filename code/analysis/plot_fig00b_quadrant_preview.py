#!/usr/bin/env python3
"""Preview of the four-quadrant zoom panels for fig00b.

Each halo gets one square panel split into four quadrants, all four fields
ray-traced by COLT from the same IC:

  upper left   tau_LyC = sigma_HI * N_HI   the only quantity that directly
                                           gates the escape fraction; the white
                                           contour is tau = 1, dividing the halo
                                           into what LyC can leave and what it
                                           cannot
  upper right  T                           photoionization heating, i.e. the
                                           extent of the ionized bubble
  lower left   Z                           metals, tracing outflows
  lower right  x_HeII                      helium ionization, i.e. hardness of
                                           the radiation field

Kept separate from plot_showcase_neutral_island.py until the layout is settled.
Build the input with

  GIDS="66258 270179" WIDTH_CMPC=0.200 SUFFIX=_quad \\
      sbatch code/pipeline/fig00b_projections.slurm

Usage:
  python plot_fig00b_quadrant_preview.py --snap 111
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from plot_showcase_neutral_island import (  # noqa: E402
    QUADRANT_SPEC,
    build_quadrant_maps,
    draw_quadrants,
)

ROOT = ANALYSIS_DIR.parents[1]
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
# The two most massive halos in the snapshot.  Their gas cells (276k and 231k)
# are what make a several-hundred-ckpc field of view hold up; the 1e11 pair used
# earlier broke into single Voronoi cells past ~200 ckpc.
HALOS = ((0, "gid 0", 1.230e13, 718.0), (1, "gid 1", 9.842e12, 666.0))
TEXT_STROKE = [pe.Stroke(linewidth=2.0, foreground="0.10"), pe.Normal()]
PANEL_BG = "#02030a"


def shared_norm(maps: dict, key: str, use_log: bool, lo: float, hi: float) -> Normalize:
    """One colour scale across both halos so the panels are comparable."""
    values = []
    for m in maps.values():
        a = np.asarray(m[key], dtype=np.float64)
        a = a[np.isfinite(a)]
        if use_log:
            a = a[a > 0.0]
            a = np.log10(a)
        values.append(a)
    v = np.concatenate(values)
    return Normalize(float(np.percentile(v, lo)), float(np.percentile(v, hi)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--suffix", type=str, default="_top2")
    p.add_argument("--slab-axis", type=int, default=2)
    p.add_argument("--tau-min", type=float, default=-5.0)
    p.add_argument("--tau-max", type=float, default=0.5)
    p.add_argument("--tau-auto", action="store_true", default=True,
                   help="Set the tau range from the data rather than the fixed default.")
    args = p.parse_args()

    maps = {
        tag: build_quadrant_maps(
            snap=args.snap, gid=gid, projection_axis=args.slab_axis, suffix=args.suffix
        )
        for gid, tag, _m, _r in HALOS
    }
    if args.tau_auto:
        vals = []
        for m in maps.values():
            a = np.asarray(m["tau"], dtype=np.float64)
            a = a[np.isfinite(a) & (a > 0.0)]
            vals.append(np.log10(a))
        v = np.concatenate(vals)
        args.tau_min, args.tau_max = float(np.percentile(v, 2)), float(np.percentile(v, 99.9))
    norms = {
        "tau": Normalize(args.tau_min, args.tau_max),
        "T": shared_norm(maps, "T", True, 3.0, 99.8),
        "Z": shared_norm(maps, "Z", True, 5.0, 99.5),
        "xHeII": Normalize(0.0, 1.0),
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3))
    fig.patch.set_facecolor("white")
    for ax, (gid, tag, mhalo, r200) in zip(axes, HALOS):
        m = maps[tag]
        ax.set_facecolor(PANEL_BG)
        draw_quadrants(ax, m, norms)
        half = m["half_ckpc"]
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(1.0)
        if r200 < half:
            ax.add_artist(
                plt.Circle((0.0, 0.0), r200, color="white", fill=False,
                           lw=0.85, ls=(0, (4.0, 2.5)), alpha=0.5, zorder=12)
            )
        tau = np.asarray(m["tau"], dtype=np.float64)
        opaque = 100.0 * np.mean(np.isfinite(tau) & (tau > 1.0))
        t = ax.text(
            0.035,
            0.965,
            f"{tag}\n$M_{{200}}={mhalo/1e13:.2f}\\times10^{{13}}\\,M_\\odot$\n"
            f"$\\tau>1$ over {opaque:.1f}%",
            transform=ax.transAxes,
            color="white",
            fontsize=7.2,
            ha="left",
            va="top",
            linespacing=1.45,
        )
        t.set_path_effects(TEXT_STROKE)

    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.20, top=0.97, wspace=0.03)
    # One thin bar per quadrant, in the order the quadrants appear
    for i, (key, label, cmap_name, _log) in enumerate(QUADRANT_SPEC):
        cax = fig.add_axes([0.035 + 0.245 * i, 0.085, 0.185, 0.028])
        cb = fig.colorbar(
            ScalarMappable(norm=norms[key], cmap=cmap_name), cax=cax, orientation="horizontal"
        )
        cb.set_label(label, fontsize=7.0, labelpad=1.5)
        cb.ax.tick_params(labelsize=6.2, length=2.2, pad=1.0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"fig00b_quadrant_preview_snap{args.snap:03d}"
    fig.savefig(f"{stem}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {stem}.png", flush=True)
    print(f"[saved] {stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
