#!/usr/bin/env python3
"""Showcase of the most massive halo: three nested levels, all smooth.

Replaces the neutral-island framing for this figure.  The island story needed
halos on the island boundary, which are ~1e11 and only carry a couple of
thousand gas cells, so their zoom panels broke into single Voronoi cells past
200 ckpc.  The most massive halo carries 276k cells and holds together over a
600 ckpc field of view, which is what makes the quadrant layout worth using.

Each level carries a different quantity, so the figure reads sinks, sources,
escape from large to small scales:

Left   60 cMpc, mass-weighted x_HI on the fig00 viridis ramp: the ionized
       region and self-shielded filaments around the node.
Upper right  15 cMpc, gas surface density in grayscale with catalog halos as
       points coloured by resolved f_esc: which halos in the environment leak.
       Needs the `halo0` window in the *_windows.npz slab cache; falls back to
       the coarse 122 ckpc/px slab grid (no points) while that is building.
Lower right  four COLT ray-traced fields sharing one centre:
         upper left   tau_LyC   the only quantity that gates the escape, with
                                the tau = 1 contour drawn in white
         upper right  T         shock and photoionization heating
         lower left   Z         metals, tracing outflows and enrichment
         lower right  N_H       hydrogen column, for structural reference

Build the projection first:
  GIDS="0" WIDTH_CMPC=0.600 SUFFIX=_top2 \\
      sbatch code/pipeline/fig00b_projections.slurm
and the high-resolution windows (both levels; centre = GroupPos of gid 0):
  sbatch ... make_showcase_slab.py --snap 111 \\
      --window halo0:175294.73:57926.156:15:1920 \\
      --window halo0env:175294.73:57926.156:60:2048 ...

Usage:
  python plot_massive_halo_showcase.py --snap 111 --gid 0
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
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import ConnectionPatch
from scipy.ndimage import gaussian_filter

ANALYSIS_DIR = Path(__file__).resolve().parent
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))
sys.path.insert(0, str(ANALYSIS_DIR.parents[0] / "pipeline"))

from plot_showcase_neutral_island import (  # noqa: E402
    add_hbar,
    build_quadrant_maps,
    draw_quadrants,
    setup_style,
)
from config import get_simpath  # noqa: E402

ROOT = ANALYSIS_DIR.parents[1]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "showcase_slab"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
HUBBLE = 0.6766
PANEL_BG = "#02030a"
TEXT_STROKE = [pe.Stroke(linewidth=2.1, foreground="0.10"), pe.Normal()]

# Quadrants of the zoom panel, clockwise from upper left.
ZOOM_SPEC = (
    ("tau", r"$\log\,\tau_{\rm LyC}$", "magma", True),
    ("T", r"$\log\,T\ [{\rm K}]$", "inferno", True),
    ("Z", r"$\log\,Z/Z_\odot$", "viridis", True),
    ("N_H", r"$\log\,N_{\rm H}\ [{\rm cm^{-2}}]$", "bone", True),
)
# Short tags for inside the quadrants; the strip below carries the full labels.
ZOOM_TAGS = (r"$\tau_{\rm LyC}$", r"$T$", r"$Z$", r"$N_{\rm H}$")


def halo_position(snap: int, gid: int) -> tuple[np.ndarray, float, float]:
    simpath = Path(get_simpath(snap))
    with h5py.File(simpath / f"fof_subhalo_tab_{snap:03d}.hdf5", "r") as f:
        pos = np.asarray(f["Group/GroupPos"][gid], dtype=np.float64) / 1000.0 / HUBBLE
        r200 = float(f["Group/Group_R_Crit200"][gid]) / HUBBLE
        m200 = float(f["Group/Group_M_Crit200"][gid]) * 1.0e10 / HUBBLE
    return pos, r200, m200


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--gid", type=int, default=0)
    p.add_argument("--variant", default="dtm")
    p.add_argument("--suffix", default="_top2")
    p.add_argument("--env-cmpc", type=float, default=60.0, help="Width of the wide panel.")
    p.add_argument("--mid-cmpc", type=float, default=15.0, help="Width of the middle panel.")
    p.add_argument(
        "--mid-window-name",
        default="halo0",
        help="High-resolution window in the *_windows.npz cache for the middle "
        "panel; the coarse slab grid is the fallback while it builds.",
    )
    p.add_argument(
        "--mid-point-mass-min",
        type=float,
        default=3e8,
        help="Lowest halo mass drawn as a point on the middle panel.",
    )
    p.add_argument("--slab-axis", type=int, default=2)
    args = p.parse_args()

    pos, r200_ckpc, m200 = halo_position(args.snap, args.gid)

    # Levels 1 and 2 come from the slab grid, level 3 from COLT.  Ray tracing
    # cannot reach these scales: the IC only holds the halo's own FoF gas, so
    # past ~1.5 R200 there are no cells left to trace through.
    with np.load(CACHE_DIR / f"showcase_slab_snap{args.snap:03d}_{args.variant}.npz") as c:
        grid_m = np.asarray(c["grid_m"], dtype=np.float64)
        grid_mhi = np.asarray(c["grid_mHI"], dtype=np.float64)
        boxsize = float(c["boxsize"]) / 1000.0 / HUBBLE
        z = float(c["redshift"])
        npix = int(c["npix"])
    with np.errstate(invalid="ignore", divide="ignore"):
        x_hi_grid = np.where(grid_m > 0.0, grid_mhi / np.maximum(grid_m, 1e-30), np.nan)

    pix = boxsize / npix

    def crop(width_cmpc: float):
        """Square cut of the slab grid centred on the halo, periodic-safe."""
        h = 0.5 * width_cmpc
        ii = np.arange(int((pos[0] - h) / pix), int((pos[0] - h) / pix) + int(width_cmpc / pix)) % npix
        jj = np.arange(int((pos[1] - h) / pix), int((pos[1] - h) / pix) + int(width_cmpc / pix)) % npix
        return (np.take(np.take(x_hi_grid, ii, axis=0), jj, axis=1),
                np.take(np.take(grid_m, ii, axis=0), jj, axis=1), h)

    # High-resolution windows from the slab pass; both outer levels fall back
    # to the coarse 122 ckpc/px grid so layout work does not wait on the queue.
    win_path = CACHE_DIR / f"showcase_slab_snap{args.snap:03d}_{args.variant}_windows.npz"

    def load_window(name: str) -> dict | None:
        if not win_path.exists():
            return None
        with np.load(win_path) as c:
            if f"win_{name}_m" not in c.files:
                return None
            meta = c[f"win_{name}_meta"]
            return {
                "m": c[f"win_{name}_m"].astype(np.float64),
                "mHI": c[f"win_{name}_mHI"].astype(np.float64),
                "halos": c[f"win_{name}_halos"].astype(np.float64),
                "size_cmpc": float(meta[2]) / 1000.0 / HUBBLE,
                "npix": int(meta[3]),
            }

    env_win = load_window(f"{args.mid_window_name}env")
    if env_win is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            env_x = np.where(
                env_win["m"] > 0.0,
                env_win["mHI"] / np.maximum(env_win["m"], 1e-30),
                np.nan,
            )
        h1 = 0.5 * env_win["size_cmpc"]
        print(f"[slab] {2*h1:.0f} cMpc level at "
              f"{2*h1*1000/env_win['npix']:.0f} ckpc/px (window)", flush=True)
    else:
        env_x, _env_m, h1 = crop(args.env_cmpc)
        print(f"[slab] {args.env_cmpc:.0f} cMpc level at {pix*1000:.0f} ckpc/px "
              f"(coarse fallback)", flush=True)

    mid_win = load_window(args.mid_window_name)
    if mid_win is not None:
        n = mid_win["npix"]
        size_cmpc = mid_win["size_cmpc"]
        pix_area_pkpc = (size_cmpc * 1000.0 / (1.0 + z) / n) ** 2
        sigma = mid_win["m"] * 1e10 / HUBBLE / pix_area_pkpc
        mid = {
            "sigma": np.where(sigma > 0.0, sigma, np.nan),
            "half": 0.5 * size_cmpc,
            "halos": mid_win["halos"],
            "smooth": 0.0,
        }
    else:
        mid_x, mid_m, h2 = crop(args.mid_cmpc)
        sigma = mid_m * 1e10 / HUBBLE / (args.mid_cmpc * 1000.0 / (1.0 + z) / mid_m.shape[0]) ** 2
        mid = {
            "sigma": np.where(sigma > 0.0, gaussian_filter(sigma, 1.0), np.nan),
            "half": h2,
            "halos": None,
            "smooth": 1.0,
        }
        print(
            f"[slab] window '{args.mid_window_name}' not in cache yet; using the "
            f"coarse grid without halo points",
            flush=True,
        )
    h2 = mid["half"]

    maps = build_quadrant_maps(
        snap=args.snap, gid=args.gid, projection_axis=args.slab_axis, suffix=args.suffix
    )
    zoom_half = float(maps["half_ckpc"])
    print(f"[colt] zoom half width {zoom_half:.0f} ckpc", flush=True)

    def scale(key: str, use_log: bool, lo: float, hi: float) -> Normalize:
        a = np.asarray(maps[key], dtype=np.float64)
        a = a[np.isfinite(a)]
        if use_log:
            a = np.log10(a[a > 0.0])
        return Normalize(float(np.percentile(a, lo)), float(np.percentile(a, hi)))

    norms = {
        "tau": scale("tau", True, 2.0, 99.9),
        "T": scale("T", True, 2.0, 99.8),
        "Z": scale("Z", True, 3.0, 99.5),
        "N_H": scale("N_H", True, 2.0, 99.8),
    }

    # Three levels, all flush against each other.  The wide panel is square and
    # twice the width of the right column so the two stacked squares match its
    # height exactly, leaving no seams.  Sizing the figure to the 3:2 band is
    # what removes the gaps: imshow keeps aspect equal, so a square image in a
    # non-square axes would centre itself and leave white margins on the sides.
    col_h = 0.862
    fig_w = 7.3
    fig_h = fig_w / 1.5 / col_h
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    y0 = 1.0 - col_h - 0.002
    wide_w = 2.0 / 3.0
    ax_l1 = fig.add_axes([0.0, y0, wide_w, col_h])
    ax_l2 = fig.add_axes([wide_w, y0 + 0.5 * col_h, 1.0 - wide_w, 0.5 * col_h])
    ax_l3 = fig.add_axes([wide_w, y0, 1.0 - wide_w, 0.5 * col_h])

    setup_style()

    # ---- level 1: neutral fraction, the fig00 visual language
    cm_xhi = plt.get_cmap("viridis").copy()
    cm_xhi.set_bad("0.1")
    ax_l1.set_facecolor(PANEL_BG)
    im1 = ax_l1.imshow(
        env_x.T, origin="lower", extent=(-h1, h1, -h1, h1),
        norm=LogNorm(vmin=1e-5, vmax=1.0), cmap=cm_xhi,
        interpolation="nearest", rasterized=True,
    )
    ax_l1.set_xlim(-h1, h1)
    ax_l1.set_ylim(-h1, h1)

    # ---- level 2: gas surface density with f_esc-coloured halos
    cm_sig = plt.get_cmap("bone").copy()
    cm_sig.set_bad("black")
    ax_l2.set_facecolor(PANEL_BG)
    im2 = ax_l2.imshow(
        mid["sigma"].T, origin="lower", extent=(-h2, h2, -h2, h2),
        norm=LogNorm(
            vmin=np.nanpercentile(mid["sigma"], 5.0), vmax=np.nanmax(mid["sigma"])
        ),
        cmap=cm_sig, interpolation="bicubic" if mid["smooth"] else "nearest",
        rasterized=True,
    )
    sc = None
    if mid["halos"] is not None:
        pts = mid["halos"]  # lx, ly, M200, nesc, nint
        with np.errstate(invalid="ignore", divide="ignore"):
            pt_fesc = np.where(
                pts[:, 4] > 0.0, pts[:, 3] / np.maximum(pts[:, 4], 1e-30), np.nan
            )
        pt_x = pts[:, 0] / 1000.0 / HUBBLE - h2
        pt_y = pts[:, 1] / 1000.0 / HUBBLE - h2
        pt_m = pts[:, 2] * 1e10 / HUBBLE
        ok = np.isfinite(pt_fesc) & (pt_m > args.mid_point_mass_min)
        sc = ax_l2.scatter(
            pt_x[ok], pt_y[ok], c=pt_fesc[ok], cmap="plasma", vmin=0.0, vmax=1.0,
            s=3.0 + 4.5 * np.log10(pt_m[ok] / args.mid_point_mass_min),
            lw=0.25, edgecolors="black", zorder=10,
        )
        print(f"[mid] {int(ok.sum())} halo points above "
              f"{args.mid_point_mass_min:.1e} Msun", flush=True)
    ax_l2.set_xlim(-h2, h2)
    ax_l2.set_ylim(-h2, h2)

    # ---- level 3: COLT quadrants
    ax_l3.set_facecolor(PANEL_BG)
    draw_quadrants(ax_l3, maps, norms, spec=ZOOM_SPEC)
    ax_l3.set_xlim(-zoom_half, zoom_half)
    ax_l3.set_ylim(-zoom_half, zoom_half)
    if r200_ckpc < zoom_half:
        ax_l3.add_artist(
            plt.Circle((0.0, 0.0), r200_ckpc, color="white", fill=False,
                       lw=0.9, ls=(0, (4.0, 2.5)), alpha=0.5, zorder=12)
        )
    ax_l2.add_artist(
        plt.Circle((0.0, 0.0), r200_ckpc / 1000.0, color="white", fill=False,
                   lw=0.8, ls=(0, (3.5, 2.5)), alpha=0.5, zorder=12)
    )

    # Boxes and connectors: level 1 frames level 2, level 2 frames level 3
    zoom_cmpc = zoom_half / 1000.0
    for ax, box_half in ((ax_l1, h2), (ax_l2, zoom_cmpc)):
        ax.add_artist(
            plt.Rectangle((-box_half, -box_half), 2 * box_half, 2 * box_half,
                          fill=False, edgecolor="white", lw=1.0, zorder=13)
        )
    for cy, py in ((h2, 1.0), (-h2, 0.0)):
        fig.add_artist(
            ConnectionPatch(xyA=(h2, cy), coordsA=ax_l1.transData,
                            xyB=(0.0, py), coordsB=ax_l2.transAxes,
                            color="0.8", linewidth=0.7, alpha=0.75, zorder=3)
        )
    for cx, px_ in ((-zoom_cmpc, 0.0), (zoom_cmpc, 1.0)):
        fig.add_artist(
            ConnectionPatch(xyA=(cx, -zoom_cmpc), coordsA=ax_l2.transData,
                            xyB=(px_, 1.0), coordsB=ax_l3.transAxes,
                            color="0.8", linewidth=0.7, alpha=0.75, zorder=3)
        )

    for ax in (ax_l1, ax_l2, ax_l3):
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
            spine.set_linewidth(1.0)

    def scale_bar(ax, span, length, label, fs=7.0, side="right"):
        if side == "right":
            x1 = span - 0.07 * span
            x0 = x1 - length
        else:
            x0 = -span + 0.07 * span
            x1 = x0 + length
        y = -span + 0.075 * span
        ax.plot([x0, x1], [y, y], color="0.1", lw=3.2, solid_capstyle="butt", zorder=14)
        ax.plot([x0, x1], [y, y], color="white", lw=1.7, solid_capstyle="butt", zorder=15)
        t = ax.text(0.5 * (x0 + x1), y + 0.032 * span, label, color="white",
                    fontsize=fs, ha="center", va="bottom", zorder=15)
        t.set_path_effects(TEXT_STROKE)

    scale_bar(ax_l1, h1, 10.0, "10 cMpc", 8.0, side="left")
    scale_bar(ax_l2, h2, 5.0, "5 cMpc", 6.6)
    x1 = zoom_half - 0.07 * zoom_half
    x0 = x1 - 100.0
    y = zoom_half - 0.10 * zoom_half
    ax_l3.plot([x0, x1], [y, y], color="0.1", lw=3.2, solid_capstyle="butt", zorder=14)
    ax_l3.plot([x0, x1], [y, y], color="white", lw=1.7, solid_capstyle="butt", zorder=15)
    t = ax_l3.text(0.5 * (x0 + x1), y + 0.035 * zoom_half, "100 ckpc", color="white",
                   fontsize=6.6, ha="center", va="bottom", zorder=15)
    t.set_path_effects(TEXT_STROKE)

    tau = np.asarray(maps["tau"], dtype=np.float64)
    opaque = 100.0 * np.mean(np.isfinite(tau) & (tau > 1.0))
    t = ax_l1.text(
        0.022, 0.978,
        f"$z={z:.2f}$\n$M_{{200}}={m200/1e13:.2f}\\times10^{{13}}\\,M_\\odot$\n"
        f"$R_{{200}}={r200_ckpc:.0f}$ ckpc",
        transform=ax_l1.transAxes, color="white", fontsize=9.0,
        ha="left", va="top", linespacing=1.45,
    )
    t.set_path_effects(TEXT_STROKE)
    t = ax_l3.text(0.03, 0.96, f"$\\tau_{{\\rm LyC}}>1$ over {opaque:.1f}%",
                   transform=ax_l3.transAxes, color="white", fontsize=6.8,
                   ha="left", va="top")
    t.set_path_effects(TEXT_STROKE)

    for tag, (fx, fy, ha, va) in zip(
        ZOOM_TAGS,
        ((0.025, 0.52, "left", "bottom"), (0.975, 0.52, "right", "bottom"),
         (0.025, 0.02, "left", "bottom"), (0.975, 0.02, "right", "bottom")),
    ):
        t = ax_l3.text(fx, fy, tag, transform=ax_l3.transAxes, color="white",
                       fontsize=7.2, ha=ha, va=va)
        t.set_path_effects(TEXT_STROKE)

    # Colour bars live inside the panels they describe; the strip below the
    # figure carries only the four quadrant fields.
    add_hbar(ax_l1, im1, r"$x_{\rm HI}$", loc=(0.60, 0.045, 0.36, 0.020))
    add_hbar(
        ax_l2, im2, r"$\log\Sigma_{\rm gas}\ [{\rm M_\odot\,pkpc^{-2}}]$",
        loc=(0.055, 0.865, 0.40, 0.026),
    )
    if sc is not None:
        add_hbar(ax_l2, sc, r"$f_{\rm esc}$ (resolved)", loc=(0.575, 0.865, 0.37, 0.026))

    from matplotlib.cm import ScalarMappable

    for i, (key, label, cmap_name, _lg) in enumerate(ZOOM_SPEC):
        cax = fig.add_axes([0.060 + 0.245 * i, 0.052, 0.165, 0.024])
        cb = fig.colorbar(ScalarMappable(norm=norms[key], cmap=cmap_name),
                          cax=cax, orientation="horizontal")
        cb.set_label(label, fontsize=6.9, labelpad=1.5)
        cb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.0)
        cb.locator = plt.MaxNLocator(3)
        cb.update_ticks()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"fig00b_massive_halo_snap{args.snap:03d}_g{args.gid}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white")
    fig.savefig(f"{stem}.png", dpi=400, bbox_inches="tight", pad_inches=0.02, facecolor="white")
    plt.close(fig)
    print(f"[saved] {stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
