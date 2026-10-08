#!/usr/bin/env python3
"""
Figure 9 style: 3 rows × 4 columns of 2D histograms colored by mean f_esc.
Rows: SFR, Sigma_SFR (=SFR/pi/re^2), SFR/M_gas/R200^2 vs M_halo.
Columns: the four representative snapshots requested for the current paper set.
This ref-like version removes alpha blending so the bins read more like the
reference paper figure and less like a smoothed heatmap.
"""

import os
import sys
import time
import numpy as np
import h5py
import hdf5plugin  # noqa: F401 — must import to register LZ4/Blosc filters
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../pipeline"))
from config import get_simpath

# ── paths ──────────────────────────────────────────────────────────────────────
CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/multi_z"
os.makedirs(OUT_DIR, exist_ok=True)

F_ESC_CLOUD = 0.18  # sub-grid birth cloud escape fraction

SNAPS = [
    (36,  "ion_036"),  # z = 11.931
    (57,  "ion_057"),  # z = 8.897
    (80,  "ion_080"),  # z = 6.991
    (121, "ion_121"),  # z = 4.753
]

OUT_STEM = "fig9_style_selected4_reflike"
CACHE_DIR = "/home/yuanbian/project/LyC/figures/_intermediate_cache/multi_z"
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_PATH = os.path.join(CACHE_DIR, f"{OUT_STEM}_panel_stats_v2.npz")
CACHE_VERSION = 2

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10.5,
    "axes.labelsize": 13.5,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.minor.size": 2.2,
    "ytick.minor.size": 2.2,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "axes.linewidth": 0.78,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 150,
    "savefig.dpi": 360,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ── colormap / norm ────────────────────────────────────────────────────────────
CMAP = plt.cm.plasma
FESC_VMIN = 5.0e-2
FESC_VMAX = F_ESC_CLOUD
NORM = LogNorm(vmin=FESC_VMIN, vmax=FESC_VMAX)
MAX_CONTIGUOUS_REFF_READ = 1_000_000

# ── binning ────────────────────────────────────────────────────────────────────
XMIN, XMAX = 8.0, 12.0
N_BINS = 50

# log10 y-ranges per row
YRANGES = [
    (-4.0,  2.0),    # row 0: log10(SFR / Msun yr-1)
    (-6.0,  1.0),    # row 1: log10(Sigma_SFR / Msun yr-1 kpc-2)
    (-14.0, -9.0),   # row 2: log10(SFR / M_gas / R200^2 / yr-1 kpc-2)
]

ROW_YLABELS = [
    r"${\rm SFR}\;({\rm M}_\odot\,{\rm yr}^{-1})$",
    r"$\Sigma_{\rm SFR}\;({\rm M}_\odot\,{\rm yr}^{-1}\,{\rm kpc}^{-2})$",
    r"${\rm SFR}/M_{\rm gas}/R_{200}^2\;({\rm yr}^{-1}\,{\rm kpc}^{-2})$",
]

# ── data loading ───────────────────────────────────────────────────────────────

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
            "M_200":      f["M_200"][:N] * um,
            "R_200_ckph": f["R_200"][:N],            # ckpc/h
            "M_gas":      f["M_gas"][:N] * um,        # M_sun
            "M_stars":    f["M_stars"][:N] * um,      # M_sun
            "SFR":        f["SFR_200"][:N],           # M_sun/yr
            "f_esc":      f["f_esc"][:N] * F_ESC_CLOUD,
            "subhalo_id": f["subhalo_id"][:N].astype(np.int64),
        }
    d["R_200_pkpc"] = d["R_200_ckph"] / h / (1.0 + z)  # physical kpc
    return d


def load_re(snap, subhalo_ids, z, h):
    """Stellar half-mass radius [physical kpc] from FOF subhalo catalog."""
    fof = os.path.join(get_simpath(snap), f"fof_subhalo_tab_{snap:03d}.hdf5")
    print(f"  Loading re from {os.path.basename(fof)} ...", flush=True)
    out = np.full(len(subhalo_ids), np.nan, dtype=np.float32)
    valid_pos = np.flatnonzero(subhalo_ids >= 0)
    if len(valid_pos) == 0:
        return out

    with h5py.File(fof, "r", rdcc_nbytes=512 * 1024 * 1024) as f:
        ds = f["Subhalo/SubhaloHalfmassRadType"]
        source_handle = None
        if ds.is_virtual:
            sources = ds.virtual_sources()
            if len(sources) == 1:
                source_path = os.path.normpath(os.path.join(os.path.dirname(fof), sources[0].file_name))
                print(f"    using virtual source {os.path.basename(source_path)}", flush=True)
                source_handle = h5py.File(source_path, "r", rdcc_nbytes=512 * 1024 * 1024)
                ds = source_handle[sources[0].dset_name]

        n_sub = ds.shape[0]
        try:
            ids = subhalo_ids[valid_pos].astype(np.int64, copy=False)
            keep = ids < n_sub
            if not np.any(keep):
                return out

            ids = ids[keep]
            valid_pos = valid_pos[keep]
            order = np.argsort(ids, kind="mergesort")
            ids_sorted = ids[order]
            pos_sorted = valid_pos[order]

            i = 0
            last_report = time.monotonic()
            while i < len(ids_sorted):
                start = int(ids_sorted[i])
                stop = min(start + MAX_CONTIGUOUS_REFF_READ, n_sub)
                j = np.searchsorted(ids_sorted, stop, side="left")
                re_ckph = np.asarray(ds[start:stop, 4], dtype=np.float32)  # ckpc/h
                out[pos_sorted[i:j]] = re_ckph[ids_sorted[i:j] - start] / h / (1.0 + z)
                i = j
                now = time.monotonic()
                if now - last_report > 15.0 or i == len(ids_sorted):
                    print(
                        f"    re progress: ids {i:,}/{len(ids_sorted):,}; "
                        f"fof rows <= {stop:,}/{n_sub:,}",
                        flush=True,
                    )
                    last_report = now
        finally:
            if source_handle is not None:
                source_handle.close()
    return out


# ── statistics ─────────────────────────────────────────────────────────────────

def binned_stats(logx, logy, edges, min_count=30):
    """Median and 16th/84th percentile of logy in logx bins."""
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


def panel_stats(logM, logy, fesc, yrange):
    xedges = np.linspace(XMIN, XMAX, N_BINS + 1)
    yedges = np.linspace(yrange[0], yrange[1], N_BINS + 1)
    H_wt,  _, _ = np.histogram2d(logM, logy, bins=[xedges, yedges], weights=fesc)
    H_cnt, _, _ = np.histogram2d(logM, logy, bins=[xedges, yedges])
    stat_edges = np.linspace(XMIN, XMAX, N_BINS // 2 + 1)
    cx, med, p16, p84 = binned_stats(logM, logy, stat_edges)
    return H_cnt, H_wt, cx, med, p16, p84


def cache_is_complete(stats):
    expected_snaps = np.asarray([snap for snap, _ in SNAPS], dtype=np.int32)
    if "cache_version" not in stats.files or int(stats["cache_version"]) != CACHE_VERSION:
        return False
    if "snaps" not in stats.files or not np.array_equal(np.asarray(stats["snaps"], dtype=np.int32), expected_snaps):
        return False
    for snap, _ in SNAPS:
        prefix = f"snap{snap:03d}"
        for row in range(3):
            for suffix in ("count", "weighted", "stat_cx", "stat_med", "stat_p16", "stat_p84"):
                if f"{prefix}_row{row}_{suffix}" not in stats.files:
                    return False
    return True


def build_panel_cache():
    print(f"[cache] building {CACHE_PATH}", flush=True)
    payload = {
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
        "snaps": np.asarray([snap for snap, _ in SNAPS], dtype=np.int32),
        "x_edges": np.linspace(XMIN, XMAX, N_BINS + 1),
        "yranges": np.asarray(YRANGES, dtype=np.float64),
        "fesc_vmin": np.asarray(FESC_VMIN, dtype=np.float64),
        "fesc_vmax": np.asarray(FESC_VMAX, dtype=np.float64),
    }
    if os.path.exists(CACHE_PATH):
        try:
            with np.load(CACHE_PATH) as old:
                if (
                    "cache_version" in old.files
                    and int(old["cache_version"]) == CACHE_VERSION
                    and "snaps" in old.files
                    and np.array_equal(
                        np.asarray(old["snaps"], dtype=np.int32),
                        np.asarray([snap for snap, _ in SNAPS], dtype=np.int32),
                    )
                ):
                    payload.update({key: old[key] for key in old.files if key not in payload})
                    print(f"[cache] resuming partial cache {CACHE_PATH}", flush=True)
        except Exception as exc:
            print(f"[cache] ignoring unreadable partial cache: {exc}", flush=True)

    for snap, name in SNAPS:
        prefix = f"snap{snap:03d}"
        if all(
            f"{prefix}_row{row}_{suffix}" in payload
            for row in range(3)
            for suffix in ("count", "weighted", "stat_cx", "stat_med", "stat_p16", "stat_p84")
        ):
            print(f"[cache] snap{snap:03d}: already cached", flush=True)
            continue

        print(f"\n=== snap {snap:03d} ===", flush=True)
        d = load_catalog(snap, name)
        z, h = d["z"], d["h"]

        M     = d["M_200"]
        sfr   = d["SFR"]
        mgas  = d["M_gas"]
        r200  = d["R_200_pkpc"]
        fe    = d["f_esc"]
        mstar = d["M_stars"]

        logM_all = np.full_like(M, np.nan, dtype=np.float64)
        ok_m = M > 0
        logM_all[ok_m] = np.log10(M[ok_m])

        m0 = (M > 0) & (sfr > 0) & np.isfinite(fe)
        m2 = m0 & (mgas > 0) & (r200 > 0)

        # Reff is the expensive field.  Read it only for objects that can land
        # in the plotted x-range and have stellar mass in the catalog.
        m1_seed = (
            m0
            & (mstar > 0)
            & (d["subhalo_id"] >= 0)
            & (logM_all >= XMIN)
            & (logM_all <= XMAX)
        )
        re_seed = load_re(snap, d["subhalo_id"][m1_seed], z, h)
        m1_valid = (re_seed > 0) & np.isfinite(re_seed)

        logM_1 = logM_all[m1_seed][m1_valid]
        sfr_1 = sfr[m1_seed][m1_valid]
        fe_1 = fe[m1_seed][m1_valid]
        sigma_sfr = sfr_1 / (np.pi * re_seed[m1_valid] ** 2)

        sfr_norm = sfr[m2] / mgas[m2] / r200[m2] ** 2

        print(
            f"  valid: row0={m0.sum():,}  row1={m1_valid.sum():,}  row2={m2.sum():,}",
            flush=True,
        )

        rows_data = [
            (logM_all[m0], np.log10(sfr[m0]), fe[m0], YRANGES[0]),
            (logM_1, np.log10(np.clip(sigma_sfr, 1e-30, None)), fe_1, YRANGES[1]),
            (logM_all[m2], np.log10(np.clip(sfr_norm, 1e-40, None)), fe[m2], YRANGES[2]),
        ]

        payload[f"{prefix}_z"] = np.asarray(z, dtype=np.float64)
        for row, (logM_r, logy_r, fesc_r, yrange) in enumerate(rows_data):
            H_cnt, H_wt, cx, med, p16, p84 = panel_stats(logM_r, logy_r, fesc_r, yrange)
            payload[f"{prefix}_row{row}_count"] = H_cnt
            payload[f"{prefix}_row{row}_weighted"] = H_wt
            payload[f"{prefix}_row{row}_stat_cx"] = cx
            payload[f"{prefix}_row{row}_stat_med"] = med
            payload[f"{prefix}_row{row}_stat_p16"] = p16
            payload[f"{prefix}_row{row}_stat_p84"] = p84
        np.savez_compressed(CACHE_PATH, **payload)
        print(f"[cache] updated through snap{snap:03d}", flush=True)

    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[cache] wrote {CACHE_PATH}", flush=True)


def load_panel_cache():
    if os.path.exists(CACHE_PATH):
        stats = np.load(CACHE_PATH)
        if cache_is_complete(stats):
            print(f"[cache] loading {CACHE_PATH}", flush=True)
            return stats
        stats.close()
    build_panel_cache()
    return np.load(CACHE_PATH)


# ── panel drawing ──────────────────────────────────────────────────────────────

def draw_panel(ax, H_cnt, H_wt, cx, med, p16, p84, yrange, row, add_legend=False):
    H_mean = np.divide(H_wt, H_cnt, out=np.full_like(H_wt, np.nan), where=H_cnt > 0)

    xedges = 10.0 ** np.linspace(XMIN, XMAX, H_cnt.shape[0] + 1)
    yedges = 10.0 ** np.linspace(yrange[0], yrange[1], H_cnt.shape[1] + 1)
    H_plot = np.ma.masked_invalid(np.clip(H_mean.T, FESC_VMIN, FESC_VMAX))
    ax.pcolormesh(xedges, yedges, H_plot, cmap=CMAP, norm=NORM, shading="auto", rasterized=True)

    # Median and ±σ curves
    ok = np.isfinite(med)
    if ok.any():
        ax.plot(10.0 ** cx[ok], 10.0 ** med[ok], "k-",  lw=1.5)
        ax.plot(10.0 ** cx[ok], 10.0 ** p16[ok], "k--", lw=0.9)
        ax.plot(10.0 ** cx[ok], 10.0 ** p84[ok], "k--", lw=0.9)

    if add_legend:
        ax.legend(handles=[
            plt.Line2D([], [], color="k", lw=1.5,        label="Median"),
            plt.Line2D([], [], color="k", lw=0.9, ls="--", label=r"$\pm\sigma$"),
        ], loc="lower left", fontsize=7.5, framealpha=0.75)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(10.0 ** XMIN, 10.0 ** XMAX)
    ax.set_ylim(10.0 ** yrange[0], 10.0 ** yrange[1])
    ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
    if row == 0:
        ax.set_yticks([1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1, 1.0, 10.0, 100.0])
    elif row == 1:
        ax.set_yticks([1.0e-6, 1.0e-4, 1.0e-2, 1.0])
    else:
        ax.set_yticks([1.0e-14, 1.0e-13, 1.0e-12, 1.0e-11, 1.0e-10])
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    n_cols = len(SNAPS)
    n_rows = 3

    fig = plt.figure(figsize=(3.5 * n_cols + 0.95, 3.08 * n_rows + 0.15))
    gs  = fig.add_gridspec(n_rows, n_cols,
                           left=0.08, right=0.885, bottom=0.09, top=0.96,
                           hspace=0.0, wspace=0.0)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(n_cols)] for r in range(n_rows)]

    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=NORM)
    sm.set_array([])
    stats = load_panel_cache()

    for col, (snap, name) in enumerate(SNAPS):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        for row, yrange in enumerate(YRANGES):
            ax = axes[row][col]
            draw_panel(
                ax,
                stats[f"{prefix}_row{row}_count"],
                stats[f"{prefix}_row{row}_weighted"],
                stats[f"{prefix}_row{row}_stat_cx"],
                stats[f"{prefix}_row{row}_stat_med"],
                stats[f"{prefix}_row{row}_stat_p16"],
                stats[f"{prefix}_row{row}_stat_p84"],
                yrange,
                row,
                add_legend=(row == 2 and col == 0),
            )

            # x labels: bottom row only
            if row < n_rows - 1:
                ax.set_xticklabels([])

            # y labels: leftmost column only
            if col == 0:
                ax.set_ylabel(ROW_YLABELS[row], fontsize=11.5)
            else:
                ax.set_yticklabels([])

            # z label in top row
            if row == 0:
                ax.text(0.97, 0.96, rf"$z = {z:.1f}$",
                        transform=ax.transAxes, ha="right", va="top", fontsize=12.0)

    # Fix x tick labels for bottom row
    for col in range(n_cols):
        ax = axes[n_rows - 1][col]
        if col == n_cols - 1:
            ax.set_xticks([1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12])
        else:
            ax.set_xticks([1.0e8, 1.0e9, 1.0e10, 1.0e11])
        ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10.0))
        ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$", fontsize=13.0)

    # Single f_esc colorbar aligned to the middle row.
    panel_pos = axes[1][-1].get_position()
    cax = fig.add_axes([
        panel_pos.x1 + 0.0002,
        panel_pos.y0,
        0.0105,
        panel_pos.height,
    ])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$f_{\rm esc}$", fontsize=14.0)
    ticks = [0.05, 0.10, 0.12, 0.14, 0.16, 0.18]
    cb.set_ticks(ticks)
    cb.ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    cb.ax.yaxis.set_minor_locator(mticker.FixedLocator([0.08, 0.11, 0.13, 0.15, 0.17]))
    cb.ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which="major", labelsize=10.5, length=5.0, width=0.8)
    cb.ax.tick_params(which="minor", length=3.0, width=0.6)

    out = os.path.join(OUT_DIR, f"{OUT_STEM}.png")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".png", ".pdf"), bbox_inches="tight")
    stats.close()
    plt.close(fig)
    print(f"\nSaved: {out}", flush=True)


if __name__ == "__main__":
    main()
