#!/usr/bin/env python3
"""
Fig 10 style: 2D frequency histograms of f_esc and Ndot vs M_halo.
Fig 11 style: 2D frequency histograms of f_esc and Ndot vs SFR.
Both: 2 rows × N columns (all currently merged snaps).
"""

import os
import sys
import numpy as np
import h5py
import hdf5plugin  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.gridspec import GridSpec

CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/multi_z"
os.makedirs(OUT_DIR, exist_ok=True)

F_ESC_CLOUD = 0.18

SNAPS = [
    (24,  "ion_024"),
    (36,  "ion_036"),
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

# ── axes ranges (all in log10) ─────────────────────────────────────────────
MHALO_RANGE = (9.0,  12.5)   # log10(M_halo / M_sun), M > 10^9 cut per paper
SFR_RANGE   = (-2.0,  3.0)   # log10(SFR / M_sun yr-1)
FESC_RANGE  = (-3.0,  0.0)   # log10(f_esc)
NDOT_RANGE  = (45.0, 56.0)   # log10(Ndot / photons s-1)

N_BINS  = 50
N_STATS = 25   # bins for median curves

FREQ_NORM = LogNorm(vmin=1e-3, vmax=1.0)
CMAP_TOP  = "Blues"    # white → dark blue (dense)
CMAP_BOT  = "viridis"  # dark purple → yellow (dense)


# ── data loading ───────────────────────────────────────────────────────────

def load_catalog(snap_id, name, variant="dtm"):
    path = f"{CAT_DIR}/{name}_{variant}.hdf5"
    print(f"  Loading {os.path.basename(path)} ...", flush=True)
    with h5py.File(path, "r") as f:
        z  = float(f.attrs["Redshift"])
        h  = float(f.attrs["HubbleParam"])
        um = 1e10 / h
        N  = min(len(f["gid"]), len(f["M_200"]))
        d  = {
            "z": z, "h": h, "snap": snap_id, "N": N,
            "M_200":    (f["M_200"][:N] * um).astype(np.float32),
            "SFR":      f["SFR_200"][:N].astype(np.float32),
            "f_esc":    (f["f_esc"][:N] * F_ESC_CLOUD).astype(np.float32),
            "Ndot_int": f["Ndot_int"][:N],
        }
    return d


# ── 2D frequency density histogram ────────────────────────────────────────

def freq_hist2d(logx, logy, xrange, yrange):
    """Per-x-bin normalised frequency density [dex^-1]."""
    xedges = np.linspace(xrange[0], xrange[1], N_BINS + 1)
    yedges = np.linspace(yrange[0], yrange[1], N_BINS + 1)
    dy = yedges[1] - yedges[0]

    H, _, _ = np.histogram2d(logx, logy, bins=[xedges, yedges])
    col_sum = H.sum(axis=1, keepdims=True)
    col_sum[col_sum == 0] = np.nan
    Hn = H / col_sum / dy   # shape (nx, ny), dex^-1
    return Hn, xedges, yedges


# ── binned statistics ──────────────────────────────────────────────────────

def binned_stats(logx, logy, xrange, min_count=30):
    edges = np.linspace(xrange[0], xrange[1], N_STATS + 1)
    cx  = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(len(cx), np.nan)
    p16 = np.full(len(cx), np.nan)
    p84 = np.full(len(cx), np.nan)
    for i in range(len(cx)):
        m = (logx >= edges[i]) & (logx < edges[i + 1]) & np.isfinite(logy)
        if m.sum() >= min_count:
            med[i] = np.median(logy[m])
            p16[i] = np.percentile(logy[m], 16)
            p84[i] = np.percentile(logy[m], 84)
    return cx, med, p16, p84


# ── tick label helper ──────────────────────────────────────────────────────

def set_log_ticks(ax, axis="x", vrange=None, minor=False):
    """Set ticks at integer log10 positions with 10^n labels."""
    lo, hi = vrange
    ticks = [v for v in range(int(np.ceil(lo)), int(np.floor(hi)) + 1)]
    labels = [rf"$10^{{{v}}}$" for v in ticks]
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels)
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels(labels)


# ── panel drawing ──────────────────────────────────────────────────────────

def draw_fesc_panel(ax, logx, log_fesc, xrange, add_legend=False):
    Hn, xe, ye = freq_hist2d(logx, log_fesc, xrange, FESC_RANGE)
    ax.pcolormesh(xe, ye, Hn.T, cmap=CMAP_TOP, norm=FREQ_NORM, rasterized=True)

    cx, med, p16, p84 = binned_stats(logx, log_fesc, xrange)
    ok = np.isfinite(med)
    ax.plot(cx[ok], med[ok], "r-",  lw=1.5)
    ax.plot(cx[ok], p16[ok], "r--", lw=0.9)
    ax.plot(cx[ok], p84[ok], "r--", lw=0.9)

    ax.set_xlim(xrange)
    ax.set_ylim(FESC_RANGE)

    if add_legend:
        ax.legend(handles=[
            plt.Line2D([], [], color="r", lw=1.5,        label="Median"),
            plt.Line2D([], [], color="r", lw=0.9, ls="--", label=r"$\pm\sigma$"),
        ], loc="lower right", fontsize=8, framealpha=0.8)


def draw_ndot_panel(ax, logx, log_Nint, log_Nesc, xrange, add_legend=False):
    # Average frequency density of intrinsic + escaped distributions
    Hn_i, xe, ye = freq_hist2d(logx, log_Nint, xrange, NDOT_RANGE)
    Hn_e, _,  _  = freq_hist2d(logx, log_Nesc, xrange, NDOT_RANGE)
    Hn = 0.5 * (np.nan_to_num(Hn_i) + np.nan_to_num(Hn_e))
    Hn[Hn == 0] = np.nan

    ax.pcolormesh(xe, ye, Hn.T, cmap=CMAP_BOT, norm=FREQ_NORM, rasterized=True)

    for log_N, color, label in [
        (log_Nint, "k", "Intrinsic"),
        (log_Nesc, "b", "Escaped"),
    ]:
        cx, med, p16, p84 = binned_stats(logx, log_N, xrange)
        ok = np.isfinite(med)
        ax.plot(cx[ok], med[ok], "-",  color=color, lw=1.5, label=label)
        ax.plot(cx[ok], p16[ok], "--", color=color, lw=0.9)
        ax.plot(cx[ok], p84[ok], "--", color=color, lw=0.9)

    ax.set_xlim(xrange)
    ax.set_ylim(NDOT_RANGE)

    if add_legend:
        ax.legend(handles=[
            plt.Line2D([], [], color="k", lw=1.5,        label="Intrinsic"),
            plt.Line2D([], [], color="b", lw=1.5,        label="Escaped"),
            plt.Line2D([], [], color="k", lw=0.9, ls="--", label=r"$\pm\sigma$"),
        ], loc="upper left", fontsize=8, framealpha=0.8)


# ── figure builder ─────────────────────────────────────────────────────────

def make_figure(cats, xrange, xlabel, x_is_mass, out_path):
    n_cols = len(cats)
    fig = plt.figure(figsize=(3.5 * n_cols + 1.5, 7.5))
    gs  = GridSpec(2, n_cols + 1,
                   left=0.08, right=0.90, bottom=0.10, top=0.96,
                   hspace=0.05, wspace=0.04,
                   width_ratios=[1] * n_cols + [0.07])

    sm_top = plt.cm.ScalarMappable(cmap=CMAP_TOP, norm=FREQ_NORM)
    sm_bot = plt.cm.ScalarMappable(cmap=CMAP_BOT, norm=FREQ_NORM)
    sm_top.set_array([])
    sm_bot.set_array([])

    for col, d in enumerate(cats):
        z = d["z"]

        # ── masks ──
        M   = d["M_200"]
        sfr = d["SFR"]
        fe  = d["f_esc"]
        Nd  = d["Ndot_int"]

        if x_is_mass:
            # M_halo > 10^9 Msun cut (per paper)
            m_base = (M > 1e9) & np.isfinite(fe) & (fe > 0) & (Nd > 0)
            logx_base = np.log10(M[m_base])
        else:
            m_base = (sfr > 0) & np.isfinite(fe) & (fe > 0) & (Nd > 0)
            logx_base = np.log10(sfr[m_base])

        log_fesc = np.log10(fe[m_base])
        log_Nint = np.log10(Nd[m_base])
        log_Nesc = np.log10(Nd[m_base] * fe[m_base])

        # ── top panel: f_esc ──
        ax_top = fig.add_subplot(gs[0, col])
        draw_fesc_panel(ax_top, logx_base, log_fesc, xrange,
                        add_legend=(col == 0))

        ax_top.text(0.05, 0.05, rf"$z = {z:.1f}$",
                    transform=ax_top.transAxes, ha="left", va="bottom",
                    fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, lw=0))

        if col == 0:
            ax_top.set_ylabel(r"Halo $f_{\rm esc}$")
            set_log_ticks(ax_top, axis="y", vrange=FESC_RANGE)
        else:
            ax_top.set_yticklabels([])
        ax_top.set_xticklabels([])

        # ── bottom panel: Ndot ──
        ax_bot = fig.add_subplot(gs[1, col])
        draw_ndot_panel(ax_bot, logx_base, log_Nint, log_Nesc, xrange,
                        add_legend=(col == 0))

        if col == 0:
            ax_bot.set_ylabel(r"Halo $\dot{N}$ (photons s$^{-1}$)")
            set_log_ticks(ax_bot, axis="y", vrange=NDOT_RANGE)
        else:
            ax_bot.set_yticklabels([])

        ax_bot.set_xlabel(xlabel)
        set_log_ticks(ax_bot, axis="x", vrange=xrange)

    # ── colorbars ──
    cax_top = fig.add_subplot(gs[0, n_cols])
    cax_bot = fig.add_subplot(gs[1, n_cols])
    cb_top = fig.colorbar(sm_top, cax=cax_top)
    cb_bot = fig.colorbar(sm_bot, cax=cax_bot)
    for cb in (cb_top, cb_bot):
        cb.set_label(r"Frequency (dex$^{-1}$)", fontsize=9)
        cb.ax.tick_params(labelsize=8)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}", flush=True)


# ── main ───────────────────────────────────────────────────────────────────

def main():
    cats = []
    for snap, name in SNAPS:
        print(f"\n=== snap {snap:03d} ===", flush=True)
        cats.append(load_catalog(snap, name))

    print("\n--- Figure 10: vs M_halo ---", flush=True)
    make_figure(
        cats,
        xrange=MHALO_RANGE,
        xlabel=r"$M_{\rm halo}\;(M_\odot)$",
        x_is_mass=True,
        out_path=os.path.join(OUT_DIR, "fig10_style.png"),
    )

    print("\n--- Figure 11: vs SFR ---", flush=True)
    make_figure(
        cats,
        xrange=SFR_RANGE,
        xlabel=r"SFR $(M_\odot\,{\rm yr}^{-1})$",
        x_is_mass=False,
        out_path=os.path.join(OUT_DIR, "fig11_style.png"),
    )


if __name__ == "__main__":
    main()
