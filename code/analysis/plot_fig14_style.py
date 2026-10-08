#!/usr/bin/env python3
"""
Fig 14 style: mean f_esc and median f_abs vs M_halo for two dust variants.
2 rows × N columns for currently merged snaps with map data.
Row 0: mean f_esc (×F_ESC_CLOUD) per mass bin.
Row 1: median f_abs / F_ESC_CLOUD per mass bin with 16/84th percentile shading.
Two curves per panel: solid=dustfree, dashed=dtm.
"""

import os
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/multi_z"
os.makedirs(OUT_DIR, exist_ok=True)

F_ESC_CLOUD = 0.18

SNAPS = [
    (48,  "ion_048"),
    (57,  "ion_057"),
    (66,  "ion_066"),
    (80,  "ion_080"),
    (92,  "ion_092"),
    (116, "ion_116"),
    (121, "ion_121"),
]

VARIANTS = [
    ("dustfree", "No Dust",  "C0", "-"),
    ("dtm",      "DTM",      "C3", "--"),
]

MHALO_RANGE = (9.0, 13.5)
N_BINS  = 25
MIN_COUNT = 30

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 150,
})


def load_catalog(name, variant):
    path = f"{CAT_DIR}/{name}_{variant}.hdf5"
    with h5py.File(path, "r") as f:
        z  = float(f.attrs["Redshift"])
        h  = float(f.attrs["HubbleParam"])
        um = 1e10 / h
        N  = len(f["M_200"])
        M  = f["M_200"][:N] * um
        fe = f["f_esc"][:N] * F_ESC_CLOUD
        fa = f["f_abs"][:N]
    return z, M, fe, fa


def binned_mean(logx, y, xrange, min_count=30):
    edges = np.linspace(xrange[0], xrange[1], N_BINS + 1)
    cx  = 0.5 * (edges[:-1] + edges[1:])
    mn  = np.full(len(cx), np.nan)
    for i in range(len(cx)):
        m = (logx >= edges[i]) & (logx < edges[i + 1]) & np.isfinite(y)
        if m.sum() >= min_count:
            mn[i] = y[m].mean()
    return cx, mn


def binned_median(logx, y, xrange, min_count=30):
    edges = np.linspace(xrange[0], xrange[1], N_BINS + 1)
    cx  = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(cx), np.nan)
    p16 = np.full(len(cx), np.nan)
    p84 = np.full(len(cx), np.nan)
    for i in range(len(cx)):
        m = (logx >= edges[i]) & (logx < edges[i + 1]) & np.isfinite(y)
        if m.sum() >= min_count:
            med[i] = np.median(y[m])
            p16[i] = np.percentile(y[m], 16)
            p84[i] = np.percentile(y[m], 84)
    return cx, med, p16, p84


def set_log_xticks(ax, vrange):
    lo, hi = vrange
    ticks = [v for v in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([rf"$10^{{{v}}}$" for v in ticks])


def main():
    n_cols = len(SNAPS)
    n_rows = 2

    fig = plt.figure(figsize=(3.5 * n_cols + 0.8, 3.2 * n_rows + 0.4))
    gs  = GridSpec(n_rows, n_cols,
                   left=0.10, right=0.97, bottom=0.09, top=0.95,
                   hspace=0.0, wspace=0.0)

    for col, (snap, name) in enumerate(SNAPS):
        print(f"\n=== snap {snap:03d} ===", flush=True)

        ax_top = fig.add_subplot(gs[0, col])
        ax_bot = fig.add_subplot(gs[1, col])

        z_ref = None
        for variant, label, color, ls in VARIANTS:
            print(f"  {variant} ...", flush=True)
            try:
                z, M, fe, fa = load_catalog(name, variant)
            except Exception as exc:
                print(f"    skipping {variant}: {type(exc).__name__}: {exc}", flush=True)
                continue
            if z_ref is None:
                z_ref = z

            mask = (M > 1e9) & np.isfinite(fe) & np.isfinite(fa)
            logM = np.log10(M[mask])
            fe_m = fe[mask]
            # f_abs normalised to birth-cloud-escaped photons
            fa_norm = fa[mask] / F_ESC_CLOUD

            # Top row: mean f_esc
            cx, mn = binned_mean(logM, fe_m, MHALO_RANGE, MIN_COUNT)
            ok = np.isfinite(mn)
            ax_top.plot(cx[ok], mn[ok], color=color, ls=ls, lw=1.6,
                        label=label)

            # Bottom row: median f_abs/F_ESC_CLOUD with shading
            cx, med, p16, p84 = binned_median(logM, fa_norm, MHALO_RANGE, MIN_COUNT)
            ok = np.isfinite(med)
            ax_bot.plot(cx[ok], med[ok], color=color, ls=ls, lw=1.6)
            ax_bot.fill_between(cx[ok], p16[ok], p84[ok],
                                color=color, alpha=0.15)

        # z label
        if z_ref is not None:
            ax_top.text(0.97, 0.97, rf"$z = {z_ref:.1f}$",
                        transform=ax_top.transAxes, ha="right", va="top",
                        fontsize=10, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.8, lw=0))

        # Axis limits
        ax_top.set_xlim(MHALO_RANGE)
        ax_top.set_ylim(0.0, 1.0)
        ax_bot.set_xlim(MHALO_RANGE)
        ax_bot.set_ylim(0.0, 1.0)

        # Tick labels
        ax_top.set_xticklabels([])
        set_log_xticks(ax_bot, MHALO_RANGE)
        ax_bot.set_xlabel(r"$M_{\rm halo}\;(M_\odot)$")

        if col == 0:
            ax_top.set_ylabel(r"$\langle f_{\rm esc} \rangle$")
            ax_bot.set_ylabel(r"$f_{\rm abs}\,/\,f_{\rm esc,cloud}$")
            ax_top.legend(loc="lower right", fontsize=9, framealpha=0.85)
        else:
            ax_top.set_yticklabels([])
            ax_bot.set_yticklabels([])

        # Shared y ticks for all panels
        for ax in (ax_top, ax_bot):
            ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    out = os.path.join(OUT_DIR, "fig14_style.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out}", flush=True)


if __name__ == "__main__":
    main()
