#!/usr/bin/env python3
"""
Single-sightline observational bias of LyC escape fractions (fig16).

Uses the HEALPix escape-fraction maps of the massive spectral subsample to
quantify how a single line-of-sight measurement relates to the true
angle-averaged escape fraction:
  left  -- pixel-weighted joint distribution of f_esc(LOS) vs f_esc(4pi) at
           the last snapshot, with the running median and 16-84 percentiles
  right -- probability that one sightline over/under-estimates the true value
           by more than a factor of two, vs f_esc(4pi), for several redshifts.

All f_esc values are resolved (no birth-cloud factor), matching the per-halo
convention; the bias statistics are independent of the constant cloud factor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import AutoMinorLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lyc_plot_style import redshift_cmap_norm

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# snap 136 (z=4.00) is the provisional z<4.75 branch, excluded as elsewhere.
# 2026-08-19: 102/106 ADDED. They were held out while their catalogs were
# being rebuilt. Both are now promoted in catalogs_newgc (25.83M/27.26M rows)
# and clear both checks: _diag_vintage_crossing.py gives 0.00% of Ndot_int>0
# rows on star-free groups and a bit-identical M_200 against the group
# catalogue, and _diag_gid_gaps.py puts their largest contiguous gid gap at
# 180k/206k, on the same smooth trend as 97 (131k) and 111 (236k), not the
# 15.6M/7.5M an older note claimed. Their 1e8-1e9 Msun share is 8.5%/7.8%,
# likewise on trend between 97 (9.0%) and 111 (6.9%).
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
N_SIGHTLINES = 1200          # per halo, set by the HEALPix map resolution
MIN_HALOS_PER_BIN = 20       # was ~10; at 10 the lowest bins are 1-6 halos
# Two joint panels rather than one.  The old single panel used z=4.75 -- the
# lowest redshift and the best sampled, but also, as the right panel shows,
# the epoch of WEAKEST anisotropy, so it understated the bias for exactly the
# reionization-era systems this paper is about.  Showing z=6.99 alongside it
# makes the narrowing visible rather than merely quantified.
JOINT_SNAPS = (80, 121)
# Axes stay in RESOLVED units, deliberately.  Multiplying them by the constant
# birth-cloud factor (tried once, reverted) turns the calibration constant
# into a hard 18 per cent ceiling with all the probability mass piled exactly
# on it -- a subgrid parameter masquerading as an observable prediction, and
# one flatly contradicted by the 50-70 per cent leakers cited in Section 7.
# The statistic itself is ratio-based and unit-free; the text gives the
# resolved-to-total conversion in one sentence instead.
ROW_CHUNK = 4000
X_EDGES = np.linspace(-3.0, 0.0, 61)  # log10 f_esc(4pi)
Y_EDGES = np.linspace(-4.0, 0.5, 91)  # log10 f_esc(LOS)
R_EDGES = np.linspace(-3.0, 1.0, 161)  # log10 ratio LOS/4pi
ZERO_RATIO_LOG = -5.0  # sentinel for pixels with zero escaping flux
CACHE = CACHE_DIR / "sightline_bias_v2_dustfree_all15.npz"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.82,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def reduce_snapshot(snap: int) -> dict[str, object] | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        return None
    joint = np.zeros((X_EDGES.size - 1, Y_EDGES.size - 1), dtype=np.float64)
    ratio = np.zeros((X_EDGES.size - 1, R_EDGES.size - 1), dtype=np.float64)
    n_halo = 0
    with h5py.File(path, "r") as handle:
        if "map" not in handle or handle["map"].shape[0] == 0:
            return None
        z = float(handle.attrs["Redshift"])
        n_rows = handle["map"].shape[0]
        for start in range(0, n_rows, ROW_CHUNK):
            stop = min(start + ROW_CHUNK, n_rows)
            maps = np.clip(np.asarray(handle["map"][start:stop], dtype=np.float64), 0.0, None)
            f4pi = maps.mean(axis=1)
            good = np.isfinite(f4pi) & (f4pi > 0.0)
            if not np.any(good):
                continue
            maps = maps[good]
            f4pi = f4pi[good]
            n_halo += int(good.sum())
            logx = np.repeat(np.log10(f4pi), maps.shape[1])
            flos = maps.ravel()
            logy = np.where(flos > 0.0, np.log10(np.maximum(flos, 1e-30)), ZERO_RATIO_LOG)
            logr = logy - logx
            joint += np.histogram2d(
                logx, np.clip(logy, Y_EDGES[0], Y_EDGES[-1] - 1e-9), bins=(X_EDGES, Y_EDGES)
            )[0]
            ratio += np.histogram2d(
                logx, np.clip(logr, R_EDGES[0], R_EDGES[-1] - 1e-9), bins=(X_EDGES, R_EDGES)
            )[0]
    print(f"[snap {snap:03d}] z={z:.3f} n_halo={n_halo:,}")
    return {"z": z, "joint": joint, "ratio": ratio, "n_halo": n_halo}


def load_or_build() -> dict[str, object]:
    if CACHE.exists():
        data = dict(np.load(CACHE, allow_pickle=False))
        if set(int(s) for s in data["snaps"]) == set(SNAPS):
            print(f"[cache] {CACHE}")
            return data
    rows = {}
    for snap in SNAPS:
        row = reduce_snapshot(snap)
        if row is not None:
            rows[snap] = row
    data: dict[str, object] = {
        "snaps": np.asarray(sorted(rows), dtype=np.int64),
        "x_edges": X_EDGES,
        "y_edges": Y_EDGES,
        "r_edges": R_EDGES,
    }
    for snap, row in rows.items():
        for key, val in row.items():
            data[f"snap{snap:03d}_{key}"] = val
    np.savez_compressed(CACHE, **data)
    print(f"[cache saved] {CACHE}")
    return data


def quantile_from_hist(hist_row: np.ndarray, edges: np.ndarray, q: float) -> float:
    total = hist_row.sum()
    if total <= 0:
        return np.nan
    cdf = np.cumsum(hist_row) / total
    idx = np.searchsorted(cdf, q)
    idx = min(idx, hist_row.size - 1)
    return 0.5 * (edges[idx] + edges[idx + 1])


def main() -> None:
    setup_style()
    data = load_or_build()
    x_edges = np.asarray(data["x_edges"])
    y_edges = np.asarray(data["y_edges"])
    r_edges = np.asarray(data["r_edges"])
    x_cent = 0.5 * (x_edges[:-1] + x_edges[1:])
    x_phys_edges = 10.0 ** x_edges
    y_phys_edges = 10.0 ** y_edges
    cmap_z, norm_z = redshift_cmap_norm()

    fig, axes = plt.subplots(
        1, 3, figsize=(7.1, 2.85), constrained_layout=True,
        gridspec_kw={"width_ratios": (1.0, 1.0, 1.12)},
    )
    ax_js = list(axes[:2])
    ax_p = axes[2]

    # --- joint distributions, early and late
    pc = None
    for k, (ax_j, jsnap) in enumerate(zip(ax_js, JOINT_SNAPS)):
        joint = np.asarray(data[f"snap{jsnap:03d}_joint"])
        zj = float(data[f"snap{jsnap:03d}_z"])
        col_sum = joint.sum(axis=1, keepdims=True)
        cond = np.divide(joint, col_sum, out=np.zeros_like(joint), where=col_sum > 0)
        # Mask columns built from fewer than MIN_HALOS_PER_BIN halos, on the
        # same criterion as the summary lines, so single-halo columns are not
        # rendered with the weight of bins holding tens of thousands.
        thin = (col_sum[:, 0] < MIN_HALOS_PER_BIN * N_SIGHTLINES)
        cond = np.ma.masked_array(cond, mask=np.repeat(thin[:, None], cond.shape[1], axis=1))
        pc = ax_j.pcolormesh(
            x_phys_edges, y_phys_edges, cond.T,
            norm=mcolors.LogNorm(vmin=1e-4, vmax=1.0), cmap="magma", rasterized=True,
        )
        med = np.array([quantile_from_hist(joint[i], y_edges, 0.50) for i in range(x_cent.size)])
        p16 = np.array([quantile_from_hist(joint[i], y_edges, 0.16) for i in range(x_cent.size)])
        p84 = np.array([quantile_from_hist(joint[i], y_edges, 0.84) for i in range(x_cent.size)])
        ok = col_sum[:, 0] >= MIN_HALOS_PER_BIN * N_SIGHTLINES
        ax_j.plot(10.0 ** x_cent[ok], 10.0 ** med[ok], color="w", lw=1.1)
        ax_j.plot(10.0 ** x_cent[ok], 10.0 ** p16[ok], color="w", lw=0.7, ls="--")
        ax_j.plot(10.0 ** x_cent[ok], 10.0 ** p84[ok], color="w", lw=0.7, ls="--")
        # identity is a curve on linear-x/log-y axes; a two-point segment
        # renders straight in screen space and lands in the wrong place
        ident = np.linspace(0.033, 1.6, 300)
        ax_j.plot(ident, ident, color="#00c8ff", lw=0.8, ls=":")
        ax_j.set_xlim(0.33, 1.05)
        ax_j.set_yscale("log")
        ax_j.set_ylim(0.032, 1.7)
        ax_j.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax_j.set_yticks([0.03, 0.1, 0.3, 1.0])
        ax_j.set_yticklabels(["0.03", "0.1", "0.3", "1"])
        ax_j.set_xlabel(r"resolved $f_{\rm esc}\,(4\pi)$")
        ax_j.text(0.05, 0.95, f"$z={zj:.1f}$", transform=ax_j.transAxes, color="0.15",
                  ha="left", va="top", fontsize=8.4)
        if k == 0:
            ax_j.set_ylabel(r"resolved $f_{\rm esc}\,({\rm LOS})$")
        else:
            ax_j.tick_params(labelleft=False)
    cbar = fig.colorbar(pc, ax=ax_js, pad=0.015, fraction=0.055, location="right")
    cbar.set_label(r"$P(f_{\rm esc}^{\rm LOS}\,|\,f_{\rm esc}^{4\pi})$")

    # --- misestimation probabilities
    for snap in (int(s) for s in np.asarray(data["snaps"])):
        z = float(data[f"snap{snap:03d}_z"])
        ratio = np.asarray(data[f"snap{snap:03d}_ratio"])
        tot = ratio.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            lo_idx = np.searchsorted(r_edges, -np.log10(2.0)) - 1
            hi_idx = np.searchsorted(r_edges, np.log10(2.0))
            p_low = np.where(tot > 0, ratio[:, : lo_idx + 1].sum(axis=1) / tot, np.nan)
            p_high = np.where(tot > 0, ratio[:, hi_idx:].sum(axis=1) / tot, np.nan)
        good = tot >= MIN_HALOS_PER_BIN * N_SIGHTLINES
        color = cmap_z(norm_z(z))
        ax_p.plot(10.0 ** x_cent[good], p_low[good], "-", lw=1.2, color=color)
        ax_p.plot(10.0 ** x_cent[good], p_high[good], "--", lw=1.2, color=color)
    ax_p.plot([], [], "-", color="0.2", lw=1.0, label=r"$f^{\rm LOS} < f^{4\pi}/2$")
    ax_p.plot([], [], "--", color="0.2", lw=1.0, label=r"$f^{\rm LOS} > 2 f^{4\pi}$")
    # The old 0-0.16 limit silently truncated the curves: with a 10-halo cut
    # the low-f_esc end reaches 0.30, which is the figure's main point.
    ax_p.set_xlim(0.34, 1.02)
    ax_p.set_ylim(0.0, 0.245)
    ax_p.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax_p.set_xlabel(r"resolved $f_{\rm esc}\,(4\pi)$")
    ax_p.set_ylabel("probability one sightline\nis wrong by $>2\\times$")
    # Eight redshifts do not belong in a legend; the paper's canonical
    # redshift colour scale plus a colorbar carries them, leaving the legend
    # to do the one job a colorbar cannot -- distinguish the two line styles.
    ax_p.legend(loc="upper right", ncol=1, fontsize=7.0, handlelength=1.8,
                borderpad=0.35, framealpha=0.0)
    # Eight redshifts do not belong in a legend.  Colours stay on the paper's
    # global z scale so a given redshift looks the same in every figure, but
    # the bar is clipped to the range these data span -- otherwise two thirds
    # of it (z > 8, where no halo has escape maps) would be blank.
    cbz = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm_z, cmap=cmap_z), ax=ax_p,
        orientation="horizontal", location="top", fraction=0.062, pad=0.03,
    )
    cbz.ax.set_xlim(4.55, 7.75)
    cbz.set_ticks([5, 6, 7])
    cbz.set_label("Redshift", fontsize=8.4)
    cbz.ax.tick_params(labelsize=7.4)

    for ax in (*ax_js, ax_p):
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig16_sightline_bias.{ext}"
        fig.savefig(out)
        print(f"[saved] {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
