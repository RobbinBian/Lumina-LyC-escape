#!/usr/bin/env python3
"""
Fig 12 style: angular statistics of escape fractions from HEALPix maps.
Rows: P(f>mean), sigma_esc, sigma/f_esc, half-flux-area, Gini coefficient.
Columns: currently merged snaps with map data.
Only massive halos (M_star > 10^9.5 M_sun) have map outputs.
"""

import os
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.gridspec import GridSpec

CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/multi_z"
os.makedirs(OUT_DIR, exist_ok=True)

F_ESC_CLOUD = 0.18
N_PIX = 1200  # HEALPix N_side=10 → 12*10^2 pixels

# Only snaps that have map data
SNAPS = [
    (48,  "ion_048"),
    (57,  "ion_057"),
    (66,  "ion_066"),
    (80,  "ion_080"),
    (92,  "ion_092"),
    (116, "ion_116"),
    (121, "ion_121"),
]

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 150,
})

# ── axes ranges ────────────────────────────────────────────────────────────
MHALO_RANGE = (10.0, 13.5)   # log10(M_halo / M_sun)
N_BINS  = 50
N_STATS = 20

# Per-row: (yrange, is_log, ylabel, yticks)
ROWS = [
    ((0.1,  0.9),  False, r"$P(f_{\rm esc} > \langle f_{\rm esc}\rangle)$",
     [0.2, 0.4, 0.6, 0.8]),
    ((-2.0, 0.0),  True,  r"$\sigma_{\rm esc}$",
     [-2, -1, 0]),
    ((-2.0, 0.0),  True,  r"$\sigma_{\rm esc} / \langle f_{\rm esc}\rangle$",
     [-2, -1, 0]),
    ((0.1,  0.6),  False, r"Half Flux Area",
     [0.1, 0.2, 0.3, 0.4, 0.5]),
    ((0.0,  0.8),  False, r"Gini Coefficient",
     [0.0, 0.2, 0.4, 0.6, 0.8]),
]

CMAP     = "plasma"
FREQ_NORM = LogNorm(vmin=1e-3, vmax=1.0)


# ── angular statistics ─────────────────────────────────────────────────────

def compute_stats(map_arr):
    """
    map_arr: (N, 1200) sightline f_esc values (already × F_ESC_CLOUD).
    Returns dict of (N,) arrays: P, sigma, sigma_norm, half_flux_area, gini.
    """
    N = map_arr.shape[0]
    mu = map_arr.mean(axis=1)              # mean per halo

    # P(f > mean)
    P = (map_arr > mu[:, None]).mean(axis=1)

    # sigma_esc
    sigma = map_arr.std(axis=1)

    # sigma / mean  (guard against mu=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_norm = np.where(mu > 0, sigma / mu, np.nan)

    # half flux area: min fraction of pixels covering 50% of total flux
    sorted_desc = np.sort(map_arr, axis=1)[:, ::-1]   # descending
    cumsum = np.cumsum(sorted_desc, axis=1)
    total  = sorted_desc.sum(axis=1, keepdims=True)
    total_safe = np.where(total > 0, total, 1.0)
    reached = cumsum >= 0.5 * total_safe
    half_idx = np.argmax(reached, axis=1) + 1          # 1-indexed pixel count
    # If total=0 the comparison is all-False; argmax returns 0 → set NaN
    half_flux_area = np.where(total[:, 0] > 0, half_idx / N_PIX, np.nan)

    # Gini coefficient (efficient sorted formula)
    sorted_asc = np.sort(map_arr, axis=1)              # ascending
    ii  = np.arange(1, N_PIX + 1, dtype=np.float64)   # (1200,)
    tot = sorted_asc.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gini = np.where(
            tot > 0,
            (2.0 * (ii * sorted_asc).sum(axis=1) / (N_PIX * tot)) - (N_PIX + 1) / N_PIX,
            np.nan,
        )

    return dict(P=P, sigma=sigma, sigma_norm=sigma_norm,
                half_flux_area=half_flux_area, gini=gini)


# ── 2D frequency histogram ─────────────────────────────────────────────────

def freq_hist2d_log(logx, logy, xrange, yrange):
    """Frequency density [dex^-1] for log-scale y."""
    xe = np.linspace(xrange[0], xrange[1], N_BINS + 1)
    ye = np.linspace(yrange[0], yrange[1], N_BINS + 1)
    dy = ye[1] - ye[0]
    H, _, _ = np.histogram2d(logx, logy, bins=[xe, ye])
    col = H.sum(axis=1, keepdims=True)
    col[col == 0] = np.nan
    return H / col / dy, xe, ye


def freq_hist2d_lin(logx, y_lin, xrange, yrange):
    """Frequency density [unit^-1] for linear-scale y (Gini row)."""
    xe = np.linspace(xrange[0], xrange[1], N_BINS + 1)
    ye = np.linspace(yrange[0], yrange[1], N_BINS + 1)
    dy = ye[1] - ye[0]
    H, _, _ = np.histogram2d(logx, y_lin, bins=[xe, ye])
    col = H.sum(axis=1, keepdims=True)
    col[col == 0] = np.nan
    return H / col / dy, xe, ye


# ── 1D binned statistics ───────────────────────────────────────────────────

def binned_stats(logx, y, xrange, min_count=5):
    edges = np.linspace(xrange[0], xrange[1], N_STATS + 1)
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


# ── tick label helper ──────────────────────────────────────────────────────

def set_log_yticks(ax, ticks):
    ax.set_yticks(ticks)
    ax.set_yticklabels([rf"$10^{{{v}}}$" for v in ticks])


def set_log_xticks(ax, vrange):
    lo, hi = vrange
    ticks = [v for v in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([rf"$10^{{{v}}}$" for v in ticks])


# ── main ───────────────────────────────────────────────────────────────────

def main():
    n_rows = len(ROWS)
    n_cols = len(SNAPS)

    fig = plt.figure(figsize=(3.8 * n_cols + 1.4, 3.0 * n_rows + 0.4))
    gs  = GridSpec(n_rows, n_cols + 1,
                   left=0.09, right=0.90, bottom=0.07, top=0.97,
                   hspace=0.06, wspace=0.05,
                   width_ratios=[1] * n_cols + [0.06])

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=FREQ_NORM)
    sm.set_array([])

    for col, (snap, name) in enumerate(SNAPS):
        path = f"{CAT_DIR}/{name}_dtm.hdf5"
        print(f"\n=== snap {snap:03d} ===", flush=True)

        with h5py.File(path, "r") as f:
            z  = float(f.attrs["Redshift"])
            h  = float(f.attrs["HubbleParam"])
            um = 1e10 / h

            if "map" not in f or f["map"].shape[0] == 0:
                print("  no map — skipping", flush=True)
                for row in range(n_rows):
                    ax = fig.add_subplot(gs[row, col])
                    ax.set_xlim(MHALO_RANGE)
                    if col == 0:
                        ax.set_ylabel(ROWS[row][2])
                    if row == 0:
                        ax.set_title(rf"$z={z:.1f}$", fontsize=10)
                continue

            map_arr  = f["map"][:].astype(np.float32) * F_ESC_CLOUD
            mgid     = f["massive_gid"][:].astype(int)
            M200_all = f["M_200"][:] * um
            M_mass   = M200_all[mgid]

        print(f"  N_massive={len(M_mass):,}  logM=[{np.log10(M_mass.min()):.2f},{np.log10(M_mass.max()):.2f}]", flush=True)

        # Compute stats
        st = compute_stats(map_arr)
        logM = np.log10(M_mass)

        # Quantities and row configs
        quantities = [
            st["P"],
            st["sigma"],
            st["sigma_norm"],
            st["half_flux_area"],
            st["gini"],
        ]

        for row, ((yrange, is_log, ylabel, yticks), qty) in enumerate(zip(ROWS, quantities)):
            ax = fig.add_subplot(gs[row, col])

            if is_log:
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_qty = np.where(qty > 0, np.log10(qty), np.nan)
                valid = np.isfinite(logM) & np.isfinite(log_qty)
                if valid.sum() > 2:
                    Hn, xe, ye = freq_hist2d_log(logM[valid], log_qty[valid],
                                                  MHALO_RANGE, yrange)
                    ax.pcolormesh(xe, ye, Hn.T, cmap=CMAP, norm=FREQ_NORM,
                                  rasterized=True)
                cx, med, p16, p84 = binned_stats(logM, log_qty, MHALO_RANGE)
            else:
                # Gini: linear y
                valid = np.isfinite(logM) & np.isfinite(qty)
                if valid.sum() > 2:
                    Hn, xe, ye = freq_hist2d_lin(logM[valid], qty[valid],
                                                  MHALO_RANGE, yrange)
                    ax.pcolormesh(xe, ye, Hn.T, cmap=CMAP, norm=FREQ_NORM,
                                  rasterized=True)
                cx, med, p16, p84 = binned_stats(logM, qty, MHALO_RANGE)

            ok = np.isfinite(med)
            ax.plot(cx[ok], med[ok], "k-",  lw=1.5)
            ax.plot(cx[ok], p16[ok], "k--", lw=0.9)
            ax.plot(cx[ok], p84[ok], "k--", lw=0.9)

            ax.set_xlim(MHALO_RANGE)
            ax.set_ylim(yrange)

            # Axis labels
            if col == 0:
                ax.set_ylabel(ylabel)
                if is_log:
                    set_log_yticks(ax, yticks)
                else:
                    ax.set_yticks(yticks)
            else:
                ax.set_yticklabels([])

            if row < n_rows - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$M_{\rm halo}\;(M_\odot)$")
                set_log_xticks(ax, MHALO_RANGE)

            # z label in top row
            if row == 0:
                ax.text(0.97, 0.97, rf"$z = {z:.1f}$",
                        transform=ax.transAxes, ha="right", va="top",
                        fontsize=10, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  alpha=0.8, lw=0))

            # Legend in bottom-left panel
            if row == 1 and col == 0:
                ax.legend(handles=[
                    plt.Line2D([], [], color="k", lw=1.5,        label="Median"),
                    plt.Line2D([], [], color="k", lw=0.9, ls="--", label=r"$\pm\sigma$"),
                ], loc="upper left", fontsize=8, framealpha=0.8)

    # Shared colorbar
    cax = fig.add_subplot(gs[:, n_cols])
    cb  = fig.colorbar(sm, cax=cax)
    cb.set_label(r"Frequency (dex$^{-1}$)", fontsize=9)
    cb.ax.tick_params(labelsize=8)

    out = os.path.join(OUT_DIR, "fig12_style.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out}", flush=True)


if __name__ == "__main__":
    main()
