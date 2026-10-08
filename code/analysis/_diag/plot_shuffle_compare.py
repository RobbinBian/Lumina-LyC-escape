#!/usr/bin/env python3
"""fig00 bottom row at a coarse kernel, with its own sampling null beside it.

Aaron asked whether structure emerges at a coarser smoothing than 2 cMpc.
It does, visually, at any kernel: Gaussian smoothing imposes a correlation
length equal to sigma, so a structureless field always grows blobs of the
kernel scale. The point of this figure is that the paired-shuffle null, which
keeps every source position and every (Nesc, Nint) pair and randomises only
which pair sits at which position, grows blobs of the same size and the same
amplitude. Top row real, bottom row shuffled, identical color scale.

Usage: python plot_shuffle_compare.py [--kernel-cmpc 10]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter

sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from plot_showcase_slab_multiz import (  # noqa: E402
    CACHE_DIR,
    HUBBLE,
    OUT_DIR,
    TEXT_STROKE,
    block_reduce,
    percentile_limits,
    setup_style,
    style_colorbar,
)


def dev_field(ne: np.ndarray, ni: np.ndarray, sig_pix: float) -> np.ndarray:
    ne_s = gaussian_filter(ne, sig_pix)
    ni_s = gaussian_filter(ni, sig_pix)
    floor = 1e-6 * float(np.nanmax(ni_s))
    f = np.where(ni_s > floor, ne_s / np.maximum(ni_s, 1e-30), np.nan)
    ref = float(np.nanmean(f))
    return 100.0 * (1.0 - f / max(ref, 1e-30))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", type=int, nargs="+", default=[74, 92, 111, 121])
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--kernel-cmpc", type=float, default=10.0)
    ap.add_argument("--npix-out", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--font-scale",
        type=float,
        default=0.7,
        help="shrink every annotation relative to the production figure's "
        "sizes, which are set for a four-row panel and read as oversized on "
        "this two-row one",
    )
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    cols = []
    for snap in args.snaps:
        with np.load(
            CACHE_DIR / f"showcase_slab_snap{snap:03d}_{args.variant}.npz"
        ) as c:
            npix = int(c["npix"])
            f = max(npix // args.npix_out, 1)
            ne = block_reduce(np.asarray(c["grid_nesc"], float), f)
            ni = block_reduce(np.asarray(c["grid_nint"], float), f)
            redshift = float(c["redshift"])
            box_cmpc = float(c["boxsize"]) / 1000.0 / HUBBLE
        n = ne.shape[0]
        pix = box_cmpc / n
        assert 0.05 < pix < 0.5, f"pixel size {pix} cMpc looks wrong"
        sig = args.kernel_cmpc / pix
        assert sig >= 1.0, "kernel is under one pixel"

        # Paired shuffle: the (Nesc, Nint) pair moves together to another
        # occupied pixel, so the source positions, the weight distribution and
        # the weight-ratio pairing all survive and only the arrangement dies.
        idx = np.nonzero(ni > 0)
        perm = rng.permutation(idx[0].size)
        ne0 = np.zeros_like(ne)
        ni0 = np.zeros_like(ni)
        ne0[idx] = ne[idx][perm]
        ni0[idx] = ni[idx][perm]

        real = dev_field(ne, ni, sig)
        null = dev_field(ne0, ni0, sig)
        print(
            f"[snap{snap:03d}] z={redshift:.2f} pixel={pix:.3f} cMpc "
            f"sigma={sig:.1f} px  sd real={np.nanstd(real):.2f}%  "
            f"shuffled={np.nanstd(null):.2f}%  "
            f"ratio={np.nanstd(real)/np.nanstd(null):.2f}",
            flush=True,
        )
        cols.append({"z": redshift, "real": real, "null": null, "box": box_cmpc})

    fs = args.font_scale
    setup_style(fs)
    ncol = len(cols)
    nrow = 2
    fig = plt.figure(figsize=(1.84 * ncol + 0.15, 7.0 * nrow / 4.0))
    fig_w, fig_h = fig.get_size_inches()
    left, panel_right, top = 0.012, 0.914, 0.978
    panel_w = (panel_right - left) / ncol
    panel_h = panel_w * fig_w / fig_h
    axes = np.empty((nrow, ncol), dtype=object)
    caxes = []
    for i in range(nrow):
        y0 = top - (i + 1) * panel_h
        for j in range(ncol):
            axes[i, j] = fig.add_axes([left + j * panel_w, y0, panel_w, panel_h])
        caxes.append(fig.add_axes([panel_right, y0, 0.009, panel_h]))

    # One scale for both rows, or the comparison the figure exists to make
    # would be defeated by two different stretches.
    lo, hi = percentile_limits(
        [c["real"] for c in cols] + [c["null"] for c in cols], pct=(2.0, 98.0)
    )
    span = max(abs(lo), abs(hi))
    norm = Normalize(-span, span)
    cm = plt.get_cmap("RdBu").copy()
    cm.set_bad("0.55")
    label = r"$100\,(1 - f_{\rm esc}/\langle f_{\rm esc}\rangle)$"

    for i, key in enumerate(("real", "null")):
        for j, col in enumerate(cols):
            ax = axes[i, j]
            im = ax.imshow(
                col[key].T,
                origin="lower",
                extent=(0, col["box"], 0, col["box"]),
                norm=norm,
                cmap=cm,
                rasterized=True,
                interpolation="nearest",
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([]), ax.set_yticks([])
            if i == 0:
                ax.text(
                    0.5, 0.965, f"z = {col['z']:.2f}", transform=ax.transAxes,
                    ha="center", va="top", color="0.12", fontsize=17.0 * fs,
                    fontfamily="DejaVu Sans", fontweight="bold",
                )
            if j == 0:
                ax.text(
                    0.028, 0.03,
                    "simulation" if key == "real" else "shuffled",
                    transform=ax.transAxes, ha="left", va="bottom",
                    color="white", fontsize=13.0 * fs, fontfamily="DejaVu Sans",
                    fontweight="bold", path_effects=TEXT_STROKE,
                )
        cb = fig.colorbar(im, cax=caxes[i])
        style_colorbar(cb, norm, label, scale=fs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{args.kernel_cmpc:g}".replace(".", "p")
    stem = OUT_DIR / f"fig00_fesc_shuffle_compare_k{tag}"
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.035)
    fig.savefig(f"{stem}.png", dpi=250, bbox_inches="tight", pad_inches=0.035)
    print(f"[saved] {stem}.pdf", flush=True)


if __name__ == "__main__":
    main()
