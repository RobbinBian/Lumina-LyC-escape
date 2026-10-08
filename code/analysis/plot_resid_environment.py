#!/usr/bin/env python3
"""What the escape residual tracks: overdensity, or the ionization state.

Left: the number-weighted mean escape residual against gas overdensity, one
line per redshift. Right: the same against neutral fraction. Both smoothed on
10 cMpc, the scale on which the residual field carries structure.

Samples are drawn on a stride of one kernel sigma, so the points plotted are
close to independent: smoothing correlates every pixel within ~42000 px of its
neighbours and a per-pixel scatter would show ~10^7 points that are really a
few thousand.

Usage: python plot_resid_environment.py [--kernel-cmpc 10]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, "/home/yuanbian/project/LyC/code/analysis")
from plot_showcase_slab_multiz import (  # noqa: E402
    CACHE_DIR,
    HUBBLE,
    OUT_DIR,
    TEXT_FIG_DIR,
    setup_style,
)

MIN_HALOS = 50.0


def running(x, y, edges):
    idx = np.digitize(x, edges) - 1
    xs, ys, lo, hi = [], [], [], []
    for b in range(edges.size - 1):
        m = idx == b
        if m.sum() < 12:
            continue
        xs.append(0.5 * (edges[b] + edges[b + 1]))
        ys.append(np.median(y[m]))
        p16, p84 = np.percentile(y[m], [16, 84])
        lo.append(p16), hi.append(p84)
    return map(np.asarray, (xs, ys, lo, hi))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", type=int, nargs="+", default=[74, 92, 111, 121])
    ap.add_argument("--variant", default="dtm")
    ap.add_argument("--kernel-cmpc", type=float, default=10.0)
    args = ap.parse_args()

    data = []
    for snap in args.snaps:
        with np.load(CACHE_DIR / f"showcase_slab_snap{snap:03d}_{args.variant}.npz") as c:
            gm = np.asarray(c["grid_m"], float)
            gh = np.asarray(c["grid_mHI"], float)
            boxsize = float(c["boxsize"])
            npix = int(c["npix"])
            z = float(c["redshift"])
        with np.load(CACHE_DIR / f"residmap_snap{snap:03d}_{args.variant}.npz") as rc:
            rsum = np.asarray(rc["grid_rsum"], float)
            cnt = np.asarray(rc["grid_cnt"], float)
        pix = boxsize / 1000.0 / HUBBLE / npix
        sig = args.kernel_cmpc / pix
        rs, cs = gaussian_filter(rsum, sig), gaussian_filter(cnt, sig)
        keep = cs * 2.0 * np.pi * sig**2 >= MIN_HALOS
        resid = 100.0 * np.where(keep, rs / np.maximum(cs, 1e-30), np.nan)
        ms, hs = gaussian_filter(gm, sig), gaussian_filter(gh, sig)
        delta = ms / ms.mean()
        xhi = np.where(ms > 0, hs / np.maximum(ms, 1e-30), np.nan)

        st = max(int(sig), 1)  # one sample per kernel sigma
        sl = (slice(None, None, st), slice(None, None, st))
        r_, d_, x_ = resid[sl], delta[sl], xhi[sl]
        ok = np.isfinite(r_) & (d_ > 0) & np.isfinite(x_) & (x_ > 0)
        r_, ld_, lx_ = r_[ok], np.log10(d_[ok]), np.log10(x_[ok])
        data.append({
            "z": z, "r": r_, "ld": ld_, "lx": lx_,
            "cd": np.corrcoef(r_, ld_)[0, 1], "cx": np.corrcoef(r_, lx_)[0, 1],
        })
        print(f"[snap{snap:03d}] z={z:.2f}  {r_.size:,} independent samples  "
              f"corr(logdelta)={data[-1]['cd']:+.3f}  "
              f"corr(log xHI)={data[-1]['cx']:+.3f}", flush=True)

    setup_style(0.8)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.1))
    cmap = plt.get_cmap("plasma")
    colors = [cmap(t) for t in np.linspace(0.08, 0.74, len(data))]

    for ax, key, xlabel, ckey in (
        (axes[0], "ld", r"$\log_{10}\,\rho_{\rm gas}/\langle\rho_{\rm gas}\rangle$", "cd"),
        (axes[1], "lx", r"$\log_{10}\,x_{\rm HI}$", "cx"),
    ):
        allx = np.concatenate([d[key] for d in data])
        edges = np.linspace(*np.percentile(allx, [0.5, 99.5]), 19)
        for d, col in zip(data, colors):
            ax.scatter(d[key], d["r"], s=2.2, alpha=0.10, color=col,
                       linewidths=0, rasterized=True)
            xs, ys, lo, hi = running(d[key], d["r"], edges)
            ax.fill_between(xs, lo, hi, color=col, alpha=0.13, linewidth=0)
            ax.plot(xs, ys, color=col, lw=2.1,
                    label=rf"$z={d['z']:.2f}$   $r={d[ckey]:+.2f}$")
        ax.axhline(0.0, color="0.35", lw=0.8, ls=(0, (4, 3)), zorder=0)
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False, fontsize=9.4, loc="best", handlelength=1.4)
    axes[0].set_ylabel(
        r"$\langle f_{\rm esc}-\hat{f}(M_{\rm halo})\rangle\ [\%]$"
    )
    axes[1].tick_params(labelleft=False)
    ylo = min(np.percentile(d["r"], 0.5) for d in data)
    yhi = max(np.percentile(d["r"], 99.5) for d in data)
    pad = 0.12 * (yhi - ylo)
    for ax in axes:
        ax.set_ylim(ylo - pad, yhi + pad)
    fig.subplots_adjust(left=0.083, right=0.987, bottom=0.125, top=0.975, wspace=0.045)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "fig00c_resid_environment"
    fig.savefig(f"{stem}.pdf", dpi=300)
    fig.savefig(f"{stem}.png", dpi=250)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    import shutil
    for ext in ("pdf", "png"):
        shutil.copy2(f"{stem}.{ext}", TEXT_FIG_DIR / f"{stem.name}.{ext}")
    print(f"[saved] {stem}.pdf (and copied to text/fig)", flush=True)


if __name__ == "__main__":
    main()
