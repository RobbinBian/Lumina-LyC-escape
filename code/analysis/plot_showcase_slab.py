#!/usr/bin/env python3
"""Render the showcase slab figure (paper Fig. 1) from the cache built by
make_showcase_slab.py.

Four panels across a 500 cMpc slab: (a) gas overdensity, (b) neutral hydrogen
fraction, (c) escaped ionizing emissivity from the halo catalog, and
(d) photon-rate-weighted mean escape fraction. All colormaps are perceptually
uniform and colorblind-safe; panel text uses ink colors, not data colors.

Usage: python plot_showcase_slab.py --snap 111 [--variant dtm] [--npix-out 2048]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, Normalize
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "showcase_slab"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
HUBBLE = 0.6766


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9.0,
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
        }
    )


def block_reduce(a: np.ndarray, f: int) -> np.ndarray:
    """Sum-pool a square array by an integer factor."""
    if f == 1:
        return a
    n = a.shape[0] // f * f
    return a[:n, :n].reshape(n // f, f, n // f, f).sum(axis=(1, 3))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--variant", default="dtm", choices=("dtm", "dustfree"))
    p.add_argument("--npix-out", type=int, default=2048)
    args = p.parse_args()

    cache = np.load(
        CACHE_DIR / f"showcase_slab_snap{args.snap:03d}_{args.variant}.npz"
    )
    npix = int(cache["npix"])
    factor = max(npix // args.npix_out, 1)
    grid_m = block_reduce(cache["grid_m"], factor)
    grid_mHI = block_reduce(cache["grid_mHI"], factor)
    grid_nesc = block_reduce(cache["grid_nesc"], factor)
    grid_nint = block_reduce(cache["grid_nint"], factor)
    redshift = float(cache["redshift"])
    box_cmpc = float(cache["boxsize"]) / 1000.0 / HUBBLE
    depth_cmpc = float(cache["depth"]) / 1000.0 / HUBBLE
    n = grid_m.shape[0]
    pix_area_cmpc2 = (box_cmpc / n) ** 2

    # (a) overdensity of gas surface density
    delta = grid_m / max(grid_m.mean(), 1e-30)
    # (b) mass-weighted neutral fraction
    with np.errstate(invalid="ignore", divide="ignore"):
        xhi = np.where(grid_m > 0, grid_mHI / np.maximum(grid_m, 1e-30), np.nan)
    # (c) escaped emissivity surface density [s^-1 cMpc^-2], lightly smoothed
    sig = max(2 * 2048 // args.npix_out, 1)
    nesc_s = gaussian_filter(grid_nesc, sig) / pix_area_cmpc2
    # (d) photon-weighted mean escape fraction, smoothed on ~2 cMpc scales so
    # each resolution element averages over many halos rather than being
    # pinned at the single-dwarf birth-cloud ceiling.
    sig_d = max(8 * 2048 // args.npix_out, 4)
    nint_s = gaussian_filter(grid_nint, sig_d)
    nesc_f = gaussian_filter(grid_nesc, sig_d)
    with np.errstate(invalid="ignore", divide="ignore"):
        # The stored corrected rates are in the resolved convention (the
        # birth-cloud factor is applied downstream), so this ratio is the
        # resolved photon-weighted escape fraction with range ~0-1.
        fesc = np.where(nint_s > 0, nesc_f / np.maximum(nint_s, 1e-30), np.nan)

    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 6.2), constrained_layout=True)
    extent = (0.0, box_cmpc, 0.0, box_cmpc)

    panels = [
        (
            delta.T,
            LogNorm(vmin=3e-2, vmax=3e2),
            "magma",
            r"$\Sigma_{\rm gas}/\langle\Sigma_{\rm gas}\rangle$",
        ),
        (
            xhi.T,
            LogNorm(vmin=1e-5, vmax=1.0),
            "viridis",
            r"$x_{\rm HI}$ (mass weighted)",
        ),
        (
            np.where(nesc_s > 0, nesc_s, np.nan).T,
            LogNorm(vmin=np.nanpercentile(nesc_s[nesc_s > 0], 25), vmax=np.nanmax(nesc_s)),
            "inferno",
            r"$\dot\Sigma_{\rm esc}\ [{\rm s^{-1}\,cMpc^{-2}}]$",
        ),
        (
            fesc.T,
            Normalize(vmin=0.2, vmax=1.0),
            "cividis",
            r"$\langle f_{\rm esc}\rangle_{\dot N_{\rm int}}$ (resolved)",
        ),
    ]
    letters = "abcd"
    for ax, (img, norm, cmap, label), letter in zip(axes.flat, panels, letters):
        cm = plt.get_cmap(cmap).copy()
        cm.set_bad("0.12")
        im = ax.imshow(
            img,
            origin="lower",
            extent=extent,
            norm=norm,
            cmap=cm,
            rasterized=True,
            interpolation="nearest",
        )
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.015)
        cb.set_label(label, fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)
        ax.set_xticks([]), ax.set_yticks([])
        ax.text(
            0.03,
            0.965,
            f"({letter})",
            transform=ax.transAxes,
            va="top",
            ha="left",
            color="white",
            fontsize=10,
            fontweight="bold",
        )
    # scale bar + annotations on panel (a)
    ax0 = axes[0, 0]
    x0, y0 = 0.05 * box_cmpc, 0.055 * box_cmpc
    ax0.plot([x0, x0 + 100.0], [y0, y0], color="white", lw=1.6)
    ax0.text(
        x0 + 50.0, y0 + 0.015 * box_cmpc, "100 cMpc", color="white",
        ha="center", va="bottom", fontsize=8.5,
    )
    ax0.text(
        0.97,
        0.965,
        rf"$z = {redshift:.2f}$",
        transform=ax0.transAxes,
        va="top",
        ha="right",
        color="white",
        fontsize=10,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f"fig00_showcase_slab_snap{args.snap:03d}_{args.variant}"
    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=250)
    print(f"[saved] {stem}.pdf")
    with open(f"{stem}_summary.txt", "w") as fh:
        fh.write(
            f"snap={args.snap} z={redshift:.4f} box={box_cmpc:.1f} cMpc "
            f"depth={depth_cmpc:.1f} cMpc npix_out={n}\n"
            f"slab cells={int(cache['n_slab_cells']):,} halos={int(cache['n_slab_halos']):,}\n"
            f"slab <fesc>_Ndot = {np.nansum(grid_nesc) / max(np.nansum(grid_nint), 1e-30):.4f}\n"
            f"slab mean x_HI (mass-weighted) = {np.nansum(grid_mHI) / max(np.nansum(grid_m), 1e-30):.3e}\n"
        )


if __name__ == "__main__":
    main()
