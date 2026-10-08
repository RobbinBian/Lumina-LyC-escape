#!/usr/bin/env python3
"""Zoom-cascade showcase figure (Lumina house style).

Main panel: full 500 cMpc escaped-emissivity map at z = 5.23. Insets zoom to
an 80 cMpc neutral island (x_HI), a 10 cMpc massive cluster (gas surface
density + catalog halos colored by resolved f_esc), and the HEALPix
directional escape map of the central halo -- four decades of scale, all from
the LyC catalog + one snapshot slab scan.

Usage: python plot_showcase_cascade.py [--snap 111]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "showcase_slab"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
HUBBLE = 0.6766


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.linewidth": 0.9,
            "savefig.dpi": 320,
        }
    )


def add_hbar(ax, im, label, loc=(0.05, 0.055, 0.38, 0.02), color="white"):
    cax = ax.inset_axes(loc)
    cb = plt.colorbar(im, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=5.6, colors=color, length=2, pad=1)
    cb.outline.set_edgecolor(color)
    cb.outline.set_linewidth(0.6)
    cax.set_title(label, fontsize=6.4, color=color, pad=1.5)
    return cb


def scale_bar(ax, x0, y0, length, label, color="white"):
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=1.5)
    ax.text(
        x0 + 0.5 * length, y0 + 0.012, label, color=color,
        ha="center", va="bottom", fontsize=6.8, transform=ax.transData,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--variant", default="dtm")
    args = p.parse_args()

    c = np.load(
        CACHE_DIR / f"showcase_slab_snap{args.snap:03d}_{args.variant}_windows.npz"
    )
    box = float(c["boxsize"])
    box_cmpc = box / 1000.0 / HUBBLE
    z = float(c["redshift"])
    n = int(c["npix"])
    pix_area = (box_cmpc / n) ** 2

    # main: escaped emissivity
    nesc_main = gaussian_filter(c["grid_nesc"].astype(float), 2.0) / pix_area
    nesc_main = np.where(nesc_main > 0, nesc_main, np.nan)

    # island window: x_HI
    im_meta = c["win_island_meta"]
    isl_size_cmpc = im_meta[2] / 1000.0 / HUBBLE
    wm, wh = c["win_island_m"].astype(float), c["win_island_mHI"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        isl_xhi = np.where(wm > 0, wh / np.maximum(wm, 1e-30), np.nan)

    # cluster window: gas surface density + halo points
    cl_meta = c["win_cluster_meta"]
    cl_size_cmpc = cl_meta[2] / 1000.0 / HUBBLE
    cl_n = int(cl_meta[3])
    cl_pix_area_pkpc = (cl_size_cmpc * 1000.0 / (1.0 + z) / cl_n) ** 2
    # Msun per proper kpc^2
    cl_sigma = (
        c["win_cluster_m"].astype(float) * 1e10 / HUBBLE / cl_pix_area_pkpc
    )
    cl_sigma = np.where(cl_sigma > 0, cl_sigma, np.nan)
    pts = c["win_cluster_halos"]  # lx, ly, M200, nesc, nint
    with np.errstate(invalid="ignore", divide="ignore"):
        pt_fesc = np.where(pts[:, 4] > 0, pts[:, 3] / np.maximum(pts[:, 4], 1e-30), np.nan)
    pt_x = pts[:, 0] / 1000.0 / HUBBLE
    pt_y = pts[:, 1] / 1000.0 / HUBBLE
    pt_m = pts[:, 2] * 1e10 / HUBBLE

    # healpix map of the central (most massive in window) halo
    i_c = int(np.nanargmax(pts[:, 2]))
    target_m200 = pts[i_c, 2]
    with h5py.File(CATALOG_DIR / f"ion_{args.snap:03d}_{args.variant}.hdf5", "r") as f:
        m200_all = np.asarray(f["M_200"])
        row = int(np.argmin(np.abs(m200_all - target_m200)))
        g0 = int(np.asarray(f["gid"][row]))
        mg = np.asarray(f["massive_gid"])
        j = np.nonzero(mg == g0)[0]
        hpx = np.asarray(f["map"][int(j[0])]) if j.size else None
        m_central = m200_all[row] * 1e10 / HUBBLE
    print(f"central halo: gid {g0}, M200 {m_central:.2e} Msun, "
          f"map fesc {np.nanmin(hpx):.3f}-{np.nanmax(hpx):.3f}" if hpx is not None else "no map")

    setup_style()
    fig = plt.figure(figsize=(7.25, 5.15))
    ax_main = fig.add_axes([0.005, 0.01, 0.61, 0.98])
    ax_isl = fig.add_axes([0.635, 0.515, 0.355, 0.475])
    ax_cl = fig.add_axes([0.635, 0.01, 0.355, 0.475])

    # ---- main
    cm_main = plt.get_cmap("magma").copy()
    cm_main.set_bad("black")
    im0 = ax_main.imshow(
        nesc_main.T, origin="lower", extent=(0, box_cmpc, 0, box_cmpc),
        norm=LogNorm(vmin=1e51, vmax=3e55), cmap=cm_main,
        rasterized=True, interpolation="nearest",
    )
    ax_main.set_xticks([]), ax_main.set_yticks([])
    ax_main.text(0.03, 0.972, rf"$z = {z:.2f}$", transform=ax_main.transAxes,
                 color="white", fontsize=10, va="top")
    scale_bar(ax_main, 0.05 * box_cmpc, 0.045 * box_cmpc, 100.0, "100 cMpc")
    add_hbar(ax_main, im0, r"$\dot\Sigma_{\rm esc}\ [{\rm s^{-1}\,cMpc^{-2}}]$",
             loc=(0.55, 0.045, 0.40, 0.018))

    # locator boxes (window lower-left corners in box coords)
    for meta, color in ((im_meta, "white"), (cl_meta, "cyan")):
        cx, cy, size = meta[0] / 1000 / HUBBLE, meta[1] / 1000 / HUBBLE, meta[2] / 1000 / HUBBLE
        ax_main.add_patch(Rectangle(
            ((cx - size / 2) % box_cmpc, (cy - size / 2) % box_cmpc), size, size,
            fill=False, edgecolor=color, lw=0.9,
        ))

    # ---- island inset
    cm_isl = plt.get_cmap("viridis").copy()
    cm_isl.set_bad("0.1")
    im1 = ax_isl.imshow(
        isl_xhi.T, origin="lower", extent=(0, isl_size_cmpc, 0, isl_size_cmpc),
        norm=LogNorm(vmin=1e-5, vmax=1.0), cmap=cm_isl,
        rasterized=True, interpolation="nearest",
    )
    ax_isl.set_xticks([]), ax_isl.set_yticks([])
    for s in ax_isl.spines.values():
        s.set_edgecolor("white"), s.set_linewidth(1.2)
    scale_bar(ax_isl, 0.06 * isl_size_cmpc, 0.07 * isl_size_cmpc, 10.0, "10 cMpc")
    add_hbar(ax_isl, im1, r"$x_{\rm HI}$", loc=(0.60, 0.075, 0.34, 0.022))

    # ---- cluster inset
    cm_cl = plt.get_cmap("bone").copy()
    cm_cl.set_bad("black")
    im2 = ax_cl.imshow(
        cl_sigma.T, origin="lower", extent=(0, cl_size_cmpc, 0, cl_size_cmpc),
        norm=LogNorm(vmin=np.nanpercentile(cl_sigma, 5), vmax=np.nanmax(cl_sigma)),
        cmap=cm_cl, rasterized=True, interpolation="nearest",
    )
    ok = np.isfinite(pt_fesc) & (pt_m > 3e8)
    sc = ax_cl.scatter(
        pt_x[ok], pt_y[ok], c=pt_fesc[ok], cmap="plasma", vmin=0.0, vmax=1.0,
        s=4.0 + 5.0 * np.log10(pt_m[ok] / 3e8), lw=0.25, edgecolors="black",
    )
    ax_cl.set_xlim(0, cl_size_cmpc), ax_cl.set_ylim(0, cl_size_cmpc)
    ax_cl.set_xticks([]), ax_cl.set_yticks([])
    for s in ax_cl.spines.values():
        s.set_edgecolor("cyan"), s.set_linewidth(1.2)
    scale_bar(ax_cl, 0.06 * cl_size_cmpc, 0.07 * cl_size_cmpc, 2.0, "2 cMpc")
    add_hbar(ax_cl, im2, r"$\log\Sigma_{\rm gas}\ [{\rm M_\odot\,pkpc^{-2}}]$",
             loc=(0.055, 0.86, 0.34, 0.022))
    add_hbar(ax_cl, sc, r"$f_{\rm esc}$ (resolved)", loc=(0.60, 0.86, 0.34, 0.022))

    # ---- healpix inset inside cluster panel
    if hpx is not None:
        proj = hp.projector.MollweideProj(xsize=480)
        nside = hp.npix2nside(hpx.size)
        img = proj.projmap(hpx, lambda x, y, z_: hp.vec2pix(nside, x, y, z_))
        img = np.ma.masked_where(img == hp.UNSEEN, img)
        ax_hp = ax_cl.inset_axes((0.015, 0.015, 0.44, 0.30))
        imh = ax_hp.imshow(img, origin="lower", cmap="inferno",
                           norm=Normalize(vmin=0.0, vmax=max(0.05, float(np.nanmax(hpx)))),
                           rasterized=True)
        ax_hp.set_facecolor("none")
        ax_hp.set_xticks([]), ax_hp.set_yticks([])
        for s in ax_hp.spines.values():
            s.set_visible(False)
        ax_hp.set_title(
            rf"$f_{{\rm esc}}(\hat n)$, $M_{{200}} = {m_central/1e12:.1f}\times10^{{12}}\,{{\rm M}}_\odot$",
            fontsize=5.8, color="white", pad=1.5,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"fig00_showcase_cascade_snap{args.snap:03d}"
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)
    print(f"[saved] {stem}.pdf")


if __name__ == "__main__":
    main()
