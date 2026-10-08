#!/usr/bin/env python3
"""Standalone render of the intermediate-scale ray-traced box for fig00b.

Shows the two fig00b showcase halos inside one COLT projection of the gas
around them, to see whether their HII regions and the neutral island boundary
are visible in the same frame.  Kept separate from
plot_showcase_neutral_island.py until that question is settled.

Usage:
  python plot_fig00b_box_raytrace.py --snap 111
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
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.cm import ScalarMappable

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
RAYTRACE_DIR = Path("/home/yuanbian/orcd/pool/LyC/fig00b_proj/output")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
PKPC_CM = 3.0856775814913673e21
HALO_GIDS = (340031, 270179)
HALO_TAGS = ("high", "low")
PANEL_BG = "#02030a"
TEXT_STROKE = [pe.Stroke(linewidth=2.0, foreground="0.10"), pe.Normal()]


def halo_offsets_cmpc(snap: int, gids: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Halo positions relative to the box centre, and their R200, in cMpc."""
    simpath = Path(get_simpath(snap))
    with h5py.File(simpath / f"fof_subhalo_tab_{snap:03d}.hdf5", "r") as f:
        params = dict(f["Parameters"].attrs) if "Parameters" in f else {}
        h = float(params.get("HubbleParam", 0.6766))
        pos = np.stack([np.asarray(f["Group/GroupPos"][int(g)], dtype=np.float64) for g in gids])
        r200 = np.asarray([float(f["Group/Group_R_Crit200"][int(g)]) for g in gids])
    centre = pos.mean(axis=0)
    return (pos - centre) / 1000.0 / h, r200 / 1000.0 / h


def project(offsets_cmpc: np.ndarray, xaxis: np.ndarray, yaxis: np.ndarray) -> np.ndarray:
    return np.stack([offsets_cmpc @ xaxis, offsets_cmpc @ yaxis], axis=1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--tag", type=str, default="island")
    p.add_argument("--camera", type=int, default=None, help="default: nearest the slab axis (2)")
    p.add_argument("--slab-axis", type=int, default=2)
    p.add_argument("--alpha-target", type=float, default=0.15)
    p.add_argument("--all-cameras", action="store_true", help="Render all eight for comparison.")
    args = p.parse_args()

    path = RAYTRACE_DIR / f"fig00b_proj_s{args.snap:03d}_box_{args.tag}.hdf5"
    if not path.exists():
        raise FileNotFoundError(f"{path}\nRun `sbatch code/pipeline/fig00b_box_projection.slurm` first.")

    with h5py.File(path, "r") as f:
        directions = np.asarray(f["camera_directions"][:], dtype=np.float64)
        xaxes = np.asarray(f["camera_xaxes"][:], dtype=np.float64)
        yaxes = np.asarray(f["camera_yaxes"][:], dtype=np.float64)
        nh_all = f["proj_nH_sum"]
        xhi_all = f["proj_xHI_nH"]
        radius_cm = float(f.attrs["image_radius"])
        z = float(f.attrs["z"])
        axis_unit = np.zeros(3)
        axis_unit[int(args.slab_axis)] = 1.0
        default_cam = int(np.argmax(np.abs(directions @ axis_unit)))
        cams = list(range(directions.shape[0])) if args.all_cameras else [
            default_cam if args.camera is None else int(args.camera)
        ]
        nh = {c: np.asarray(nh_all[c], dtype=np.float64).T for c in cams}
        xhi = {c: np.asarray(xhi_all[c], dtype=np.float64).T for c in cams}

    half = radius_cm / PKPC_CM * (1.0 + z) / 1000.0  # cMpc
    offsets, r200 = halo_offsets_cmpc(args.snap, HALO_GIDS)
    print(f"[box] z={z:.3f} half-width={half:.2f} cMpc, cameras={cams}", flush=True)

    ncol = 4 if args.all_cameras else 1
    nrow = 2 if args.all_cameras else 1
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 4.4 * nrow), squeeze=False)
    for ax, cam in zip(axes.ravel(), cams):
        alpha = raytrace_alpha(nh[cam], target=float(args.alpha_target))
        ax.set_facecolor(PANEL_BG)
        ax.imshow(
            raytrace_rgba_HI(xhi[cam], alpha),
            origin="lower",
            extent=(-half, half, -half, half),
            interpolation="bilinear",
            rasterized=True,
        )
        xy = project(offsets, xaxes[cam], yaxes[cam])
        for (px, py), tag, rv in zip(xy, HALO_TAGS, r200):
            ax.add_artist(plt.Circle((px, py), rv, color="w", fill=False, lw=1.0, alpha=0.85))
            t = ax.text(px, py + 1.6 * rv, tag, color="w", fontsize=9, ha="center", va="bottom")
            t.set_path_effects(TEXT_STROKE)
        ax.set_xlabel(r"$\Delta x$ [cMpc]")
        ax.set_ylabel(r"$\Delta y$ [cMpc]")
        ax.set_title(f"camera {cam}", fontsize=9)
    for ax in axes.ravel()[len(cams):]:
        ax.axis("off")

    cmap = LinearSegmentedColormap.from_list(
        "raytrace_xhi", [(0.1, 0.9, 1.0), (0.9, 0.2, 0.9), (1.0, 0.9, 0.1)]
    )
    cb = fig.colorbar(
        ScalarMappable(norm=LogNorm(RAYTRACE_XHI_FLOOR, 1.0), cmap=cmap),
        ax=axes.ravel().tolist(),
        orientation="horizontal",
        fraction=0.045,
        pad=0.08,
    )
    cb.set_label(r"$x_{\rm HI}$ (colour), $N_{\rm H}$ (opacity)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_allcam" if args.all_cameras else ""
    stem = OUT_DIR / f"fig00b_box_raytrace_snap{args.snap:03d}_{args.tag}{suffix}"
    fig.savefig(f"{stem}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[saved] {stem}.png", flush=True)


if __name__ == "__main__":
    main()
