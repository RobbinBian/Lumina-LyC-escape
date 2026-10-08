#!/usr/bin/env python3
"""Intermediate-scale view around the two fig00b halos, from the slab grid.

The ray-traced version of this panel is not reachable right now: a COLT box IC
needs every gas cell in the region regardless of FoF membership, selecting them
means streaming the 2.56 TB IntCoordinates dataset, and that dataset lives on
storage that reads cold at 2-20 MB/s (7 MB/s even with eight readers), i.e.
84-350 h.  See code/pipeline/make_fig00b_box_ic.py, which is ready to run if
the data ever lands somewhere faster.

This falls back to the slab cache that already exists.  Same visual language as
the ray-traced halo panels, colour is the neutral fraction and opacity the gas
column, so the two read together, but the projection is grid deposition rather
than ray tracing.

Two limits worth knowing when reading it: 39 ckpc per pixel, so a halo's R200
is about 3.5 pixels and its own HII region is not resolved; and the slab is
20 cMpc deep, so foreground and background are blended in.

Usage:
  python plot_fig00b_midscale_slab.py --snap 111 --half-width-cmpc 6
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ANALYSIS_DIR.parents[0] / "pipeline"))

from plot_showcase_neutral_island import (  # noqa: E402
    RAYTRACE_XHI_FLOOR,
    raytrace_alpha,
    raytrace_rgba_HI,
)
from config import get_simpath  # noqa: E402

ROOT = ANALYSIS_DIR.parents[1]
CACHE = ROOT / "figures" / "_intermediate_cache" / "showcase_slab"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
HUBBLE = 0.6766
HALO_GIDS = (340031, 270179)
HALO_TAGS = ("high", "low")
PANEL_BG = "#02030a"
TEXT_STROKE = [pe.Stroke(linewidth=2.0, foreground="0.10"), pe.Normal()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--variant", default="dtm")
    p.add_argument("--half-width-cmpc", type=float, default=6.0)
    p.add_argument("--alpha-target", type=float, default=0.30)
    args = p.parse_args()

    cache_path = CACHE / f"showcase_slab_snap{args.snap:03d}_{args.variant}_windows.npz"
    with np.load(cache_path) as c:
        m = np.asarray(c["win_island_m"], dtype=np.float64)
        m_hi = np.asarray(c["win_island_mHI"], dtype=np.float64)
        cx, cy, size, npix = (float(v) for v in c["win_island_meta"])
        z = float(c["redshift"])
    with np.errstate(invalid="ignore", divide="ignore"):
        x_hi = np.where(m > 0.0, m_hi / np.maximum(m, 1e-30), np.nan)

    simpath = Path(get_simpath(args.snap))
    with h5py.File(simpath / f"fof_subhalo_tab_{args.snap:03d}.hdf5", "r") as f:
        pos = {g: np.asarray(f["Group/GroupPos"][g], dtype=np.float64) for g in HALO_GIDS}
        r200 = {g: float(f["Group/Group_R_Crit200"][g]) for g in HALO_GIDS}
    centre = np.mean([pos[g] for g in HALO_GIDS], axis=0)

    half_code = args.half_width_cmpc * 1000.0 * HUBBLE
    x0, y0 = cx - size / 2.0, cy - size / 2.0
    px = (centre[0] - x0) / size * npix
    py = (centre[1] - y0) / size * npix
    rad_pix = half_code / size * npix
    i0, i1 = int(px - rad_pix), int(px + rad_pix)
    j0, j1 = int(py - rad_pix), int(py + rad_pix)
    sub_x = x_hi[i0:i1, j0:j1]
    sub_m = m[i0:i1, j0:j1]
    res_ckpc = size / npix / HUBBLE
    print(f"[midscale] {res_ckpc:.1f} ckpc/pixel, crop {sub_x.shape}", flush=True)

    hw = args.half_width_cmpc
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.set_facecolor(PANEL_BG)
    ax.imshow(
        raytrace_rgba_HI(sub_x.T, raytrace_alpha(sub_m.T, target=float(args.alpha_target))),
        origin="lower",
        extent=(-hw, hw, -hw, hw),
        interpolation="bilinear",
        rasterized=True,
    )
    for g, tag in zip(HALO_GIDS, HALO_TAGS):
        dx = (pos[g][0] - centre[0]) / 1000.0 / HUBBLE
        dy = (pos[g][1] - centre[1]) / 1000.0 / HUBBLE
        ax.add_artist(
            plt.Circle((dx, dy), r200[g] / 1000.0 / HUBBLE, color="w", fill=False, lw=1.2, alpha=0.9)
        )
        t = ax.text(dx, dy + 0.30, tag, color="w", fontsize=10, ha="center", va="bottom")
        t.set_path_effects(TEXT_STROKE)
    ax.set_xlabel(r"$\Delta x$ [cMpc]")
    ax.set_ylabel(r"$\Delta y$ [cMpc]")

    cmap = LinearSegmentedColormap.from_list(
        "raytrace_xhi", [(0.1, 0.9, 1.0), (0.9, 0.2, 0.9), (1.0, 0.9, 0.1)]
    )
    cb = fig.colorbar(
        ScalarMappable(norm=LogNorm(RAYTRACE_XHI_FLOOR, 1.0), cmap=cmap),
        ax=ax,
        orientation="horizontal",
        fraction=0.046,
        pad=0.10,
    )
    cb.set_label(r"$x_{\rm HI}$ (colour), gas column (opacity)")
    ax.set_title(
        f"$z={z:.2f}$, {2*hw:.0f} cMpc around the two showcase halos "
        f"({res_ckpc:.0f} ckpc/pix, 20 cMpc deep)",
        fontsize=8.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"fig00b_midscale_slab_snap{args.snap:03d}"
    fig.savefig(f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {stem}.png", flush=True)


if __name__ == "__main__":
    main()
