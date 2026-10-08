#!/usr/bin/env python3
"""
Rare bright-end leakers: angular anisotropy and dust effects.

Outputs three diagnostics:
  1. Anisotropy metrics vs escaped photon rate for DTM and dustfree maps.
  2. DTM/dustfree/suppression HEALPix map gallery for representative top leakers.
  3. Folded mu(|cos theta|) profiles for top leakers and mass-matched controls.

The catalog f_esc is the COLT CGM/halo escape fraction.  We multiply by the
birth-cloud factor F_ESC_CLOUD to get the total halo escape fraction used for
escaped photon rates.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import h5py
import hdf5plugin  # noqa: F401
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.colors import Normalize


CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
OUT_DIR = "/home/yuanbian/project/LyC/figures/multi_z"
os.makedirs(OUT_DIR, exist_ok=True)

F_ESC_CLOUD = 0.18
N_PIX = 1200
NSIDE = 10

# Use all currently available merged snapshots with enough massive halos.
STATS_SNAPS = [
    (57, "ion_057"),
    (80, "ion_080"),
    (121, "ion_121"),
]

# Representative redshifts for the map gallery and mu-profile comparison.
REP_SNAPS = [
    (57, "ion_057"),
    (80, "ion_080"),
    (121, "ion_121"),
]

TOP_FRACTION = 0.05
MIN_TOP = 4
RNG_SEED = 20260602


plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "figure.dpi": 160,
    "savefig.dpi": 180,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})


@dataclass
class SnapData:
    snap: int
    name: str
    z: float
    gid: np.ndarray
    log_mhalo: np.ndarray
    ndot_int: np.ndarray
    fesc_dtm: np.ndarray
    fesc_df: np.ndarray
    nesc_dtm: np.ndarray
    nesc_df: np.ndarray
    map_dtm: np.ndarray
    map_df: np.ndarray
    mu_dtm: np.ndarray
    mu_df: np.ndarray


def catalog_path(name: str, variant: str) -> str:
    return os.path.join(CAT_DIR, f"{name}_{variant}.hdf5")


def load_common_snap(snap: int, name: str) -> SnapData:
    """Load DTM and dustfree massive-halo data aligned on common massive_gid."""
    p_dtm = catalog_path(name, "dtm")
    p_df = catalog_path(name, "dustfree")

    with h5py.File(p_dtm, "r") as fd, h5py.File(p_df, "r") as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1e10 / h

        mg_d = fd["massive_gid"][:].astype(np.int64)
        mg_f = ff["massive_gid"][:].astype(np.int64)
        common, idx_d, idx_f = np.intersect1d(mg_d, mg_f, return_indices=True)
        if len(common) == 0:
            raise RuntimeError(f"snap {snap:03d}: no common massive halos")

        gid_d = fd["gid"][:]
        gid_f = ff["gid"][:]
        main_d = np.searchsorted(gid_d, common)
        main_f = np.searchsorted(gid_f, common)
        ok = (
            (main_d < len(gid_d)) & (gid_d[main_d] == common) &
            (main_f < len(gid_f)) & (gid_f[main_f] == common)
        )
        common = common[ok]
        idx_d = idx_d[ok]
        idx_f = idx_f[ok]
        main_d = main_d[ok]
        main_f = main_f[ok]

        mhalo = fd["M_200"][main_d] * mass_unit
        ndot_int = fd["Ndot_int"][main_d].astype(np.float64)
        fesc_dtm = fd["f_esc"][main_d].astype(np.float64) * F_ESC_CLOUD
        fesc_df = ff["f_esc"][main_f].astype(np.float64) * F_ESC_CLOUD

        map_dtm = fd["map"][idx_d].astype(np.float32) * F_ESC_CLOUD
        map_df = ff["map"][idx_f].astype(np.float32) * F_ESC_CLOUD
        mu_dtm = fd["mu"][idx_d].astype(np.float32) * F_ESC_CLOUD
        mu_df = ff["mu"][idx_f].astype(np.float32) * F_ESC_CLOUD

    valid = (
        (mhalo > 0) &
        np.isfinite(ndot_int) & (ndot_int > 0) &
        np.isfinite(fesc_dtm) & np.isfinite(fesc_df)
    )

    return SnapData(
        snap=snap,
        name=name,
        z=z,
        gid=common[valid],
        log_mhalo=np.log10(mhalo[valid]),
        ndot_int=ndot_int[valid],
        fesc_dtm=fesc_dtm[valid],
        fesc_df=fesc_df[valid],
        nesc_dtm=ndot_int[valid] * fesc_dtm[valid],
        nesc_df=ndot_int[valid] * fesc_df[valid],
        map_dtm=map_dtm[valid],
        map_df=map_df[valid],
        mu_dtm=mu_dtm[valid],
        mu_df=mu_df[valid],
    )


def gini_rows(arr: np.ndarray) -> np.ndarray:
    sorted_arr = np.sort(arr, axis=1)
    total = sorted_arr.sum(axis=1)
    n_pix = arr.shape[1]
    ii = np.arange(1, n_pix + 1, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        gini = (2.0 * (sorted_arr * ii).sum(axis=1) / (n_pix * total)) - (n_pix + 1) / n_pix
    return np.where(total > 0, gini, np.nan)


def half_flux_area(arr: np.ndarray) -> np.ndarray:
    sorted_desc = np.sort(arr, axis=1)[:, ::-1]
    total = sorted_desc.sum(axis=1)
    cumsum = np.cumsum(sorted_desc, axis=1)
    hit = cumsum >= 0.5 * total[:, None]
    idx = np.argmax(hit, axis=1) + 1
    return np.where(total > 0, idx / arr.shape[1], np.nan)


def top_fraction(arr: np.ndarray, frac: float = 0.10) -> np.ndarray:
    n_top = max(1, int(round(arr.shape[1] * frac)))
    part = np.partition(arr, -n_top, axis=1)[:, -n_top:]
    total = arr.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, part.sum(axis=1) / total, np.nan)


def binned_percentiles(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = 12, log_centers: bool = True):
    if log_centers:
        cen = np.sqrt(edges[:-1] * edges[1:])
    else:
        cen = 0.5 * (edges[:-1] + edges[1:])
    p16 = np.full(len(cen), np.nan)
    med = np.full(len(cen), np.nan)
    p84 = np.full(len(cen), np.nan)
    for i in range(len(cen)):
        m = (x >= edges[i]) & (x < edges[i + 1]) & np.isfinite(y)
        if m.sum() >= min_count:
            p16[i], med[i], p84[i] = np.nanpercentile(y[m], [16, 50, 84])
    return cen, p16, med, p84


def local_mass_residual(log_mass: np.ndarray, fesc: np.ndarray) -> np.ndarray:
    """Residual in log f_esc relative to a running median at fixed halo mass."""
    logf = np.log10(np.clip(fesc, 1e-8, None))
    order = np.argsort(log_mass)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))

    n = len(order)
    win = max(21, min(501, n // 20 if n >= 400 else n // 3))
    win = max(5, win)
    if win % 2 == 0:
        win += 1
    half = win // 2

    med_sorted = np.full(n, np.nan)
    logf_sorted = logf[order]
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        med_sorted[i] = np.nanmedian(logf_sorted[lo:hi])
    return logf - med_sorted[inv]


def percentile_rank(x: np.ndarray) -> np.ndarray:
    rank = np.empty(len(x), dtype=np.float64)
    order = np.argsort(x)
    rank[order] = np.linspace(0.0, 1.0, len(x), endpoint=True)
    return rank


def leaker_score(data: SnapData) -> np.ndarray:
    """High score means both escaped-photon-bright and high f_esc for its mass."""
    resid = local_mass_residual(data.log_mhalo, data.fesc_dtm)
    log_nesc = np.log10(np.clip(data.nesc_dtm, 1e-30, None))
    return percentile_rank(log_nesc) + percentile_rank(resid)


def binned_percentiles_logx(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = 12):
    cen = np.sqrt(edges[:-1] * edges[1:])
    p16 = np.full(len(cen), np.nan)
    med = np.full(len(cen), np.nan)
    p84 = np.full(len(cen), np.nan)
    for i in range(len(cen)):
        m = (x >= edges[i]) & (x < edges[i + 1]) & np.isfinite(y)
        if m.sum() >= min_count:
            p16[i], med[i], p84[i] = np.nanpercentile(y[m], [16, 50, 84])
    return cen, p16, med, p84


def top_leaker_mask(data: SnapData, frac: float = TOP_FRACTION) -> np.ndarray:
    n_top = max(MIN_TOP, int(np.ceil(frac * len(data.nesc_dtm))))
    n_top = min(n_top, len(data.nesc_dtm))
    score = leaker_score(data)
    idx = np.argpartition(score, -n_top)[-n_top:]
    mask = np.zeros(len(data.nesc_dtm), dtype=bool)
    mask[idx] = True
    return mask


def mass_matched_controls(log_mass: np.ndarray, top_mask: np.ndarray, snap: int) -> np.ndarray:
    """Select non-top controls with approximately the same mass distribution."""
    rng = np.random.default_rng(RNG_SEED + snap)
    controls = np.zeros(len(log_mass), dtype=bool)
    edges = np.arange(np.nanmin(log_mass) - 0.01, np.nanmax(log_mass) + 0.26, 0.25)

    for lo, hi in zip(edges[:-1], edges[1:]):
        top_bin = np.where(top_mask & (log_mass >= lo) & (log_mass < hi))[0]
        pool = np.where((~top_mask) & (~controls) & (log_mass >= lo) & (log_mass < hi))[0]
        if len(top_bin) == 0:
            continue
        if len(pool) < len(top_bin):
            pool = np.where((~top_mask) & (~controls) & (np.abs(log_mass - 0.5 * (lo + hi)) < 0.25))[0]
        if len(pool) == 0:
            continue
        take = min(len(pool), len(top_bin))
        chosen = rng.choice(pool, size=take, replace=False)
        controls[chosen] = True

    if controls.sum() < max(2, top_mask.sum() // 4):
        pool = np.where(~top_mask)[0]
        take = min(len(pool), top_mask.sum())
        order = np.argsort(log_mass[pool])
        qs = np.linspace(0, len(order) - 1, take).astype(int)
        controls[pool[order[qs]]] = True

    return controls


def plot_metric_summary(cache: dict[int, SnapData]) -> str:
    metric_rows = [
        ("Gini", gini_rows, (0.0, 0.32)),
        ("A50", half_flux_area, (0.32, 0.55)),
        ("Top 10% flux fraction", top_fraction, (0.105, 0.18)),
    ]

    fig, axes = plt.subplots(
        len(metric_rows), len(STATS_SNAPS),
        figsize=(8.0, 5.7),
        sharex=False,
        constrained_layout=False,
    )
    plt.subplots_adjust(left=0.075, right=0.99, bottom=0.09, top=0.94, hspace=0.08, wspace=0.08)

    colors = {"DTM": "#c23b22", "Dustfree": "#2c6db2"}
    styles = {"DTM": "-", "Dustfree": "--"}

    for col, (snap, _name) in enumerate(STATS_SNAPS):
        data = cache[snap]
        x_d = data.nesc_dtm
        x_f = data.nesc_df
        x_all = np.concatenate([x_d[np.isfinite(x_d) & (x_d > 0)], x_f[np.isfinite(x_f) & (x_f > 0)]])
        lo = np.floor(np.log10(np.nanpercentile(x_all, 1)))
        hi = np.ceil(np.log10(np.nanpercentile(x_all, 99.8)))
        edges = np.logspace(lo, hi, 13)

        top_mask = top_leaker_mask(data)

        for row, (ylabel, metric_func, ylim) in enumerate(metric_rows):
            ax = axes[row, col]
            y_d = metric_func(data.map_dtm)
            y_f = metric_func(data.map_df)

            for label, x, y in [("DTM", x_d, y_d), ("Dustfree", x_f, y_f)]:
                cen, p16, med, p84 = binned_percentiles(x, y, edges, log_centers=True)
                ok = np.isfinite(med)
                ax.plot(cen[ok], med[ok], color=colors[label], ls=styles[label], lw=1.4, label=label)
                ax.fill_between(cen[ok], p16[ok], p84[ok], color=colors[label], alpha=0.10, lw=0)

            x_top = np.nanmedian(data.nesc_dtm[top_mask])
            ax.axvline(x_top, color="0.25", lw=0.75, ls=":", alpha=0.9)

            ax.set_xscale("log")
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=5))
            ax.xaxis.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=40))
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())

            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.set_yticklabels([])
            if row == 0:
                ax.set_title(rf"$z={data.z:.1f}$", fontsize=9.5)
                if col == 0:
                    ax.legend(frameon=False, loc="upper left")
            if row < len(metric_rows) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$\dot{N}_{\rm esc}$ (photons s$^{-1}$)")

    out = os.path.join(OUT_DIR, "rare_leakers_anisotropy_vs_Nesc.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_metric_summary_residual(cache: dict[int, SnapData]) -> str:
    metric_rows = [
        ("Gini", gini_rows, (0.0, 0.32)),
        ("A50", half_flux_area, (0.32, 0.55)),
        ("Top 10% flux fraction", top_fraction, (0.105, 0.18)),
    ]

    fig, axes = plt.subplots(
        len(metric_rows), len(STATS_SNAPS),
        figsize=(8.0, 5.7),
        sharex=False,
        constrained_layout=False,
    )
    plt.subplots_adjust(left=0.075, right=0.99, bottom=0.09, top=0.94, hspace=0.08, wspace=0.08)

    colors = {"DTM": "#c23b22", "Dustfree": "#2c6db2"}
    styles = {"DTM": "-", "Dustfree": "--"}

    for col, (snap, _name) in enumerate(STATS_SNAPS):
        data = cache[snap]
        x_d = local_mass_residual(data.log_mhalo, data.fesc_dtm)
        x_f = local_mass_residual(data.log_mhalo, data.fesc_df)
        x_all = np.concatenate([x_d[np.isfinite(x_d)], x_f[np.isfinite(x_f)]])
        lo = np.nanpercentile(x_all, 1.0)
        hi = np.nanpercentile(x_all, 99.5)
        pad = 0.08 * (hi - lo)
        edges = np.linspace(lo - pad, hi + pad, 13)

        top_mask = top_leaker_mask(data)

        for row, (ylabel, metric_func, ylim) in enumerate(metric_rows):
            ax = axes[row, col]
            y_d = metric_func(data.map_dtm)
            y_f = metric_func(data.map_df)

            for label, x, y in [("DTM", x_d, y_d), ("Dustfree", x_f, y_f)]:
                cen, p16, med, p84 = binned_percentiles(x, y, edges, log_centers=False)
                ok = np.isfinite(med)
                ax.plot(cen[ok], med[ok], color=colors[label], ls=styles[label], lw=1.4, label=label)
                ax.fill_between(cen[ok], p16[ok], p84[ok], color=colors[label], alpha=0.10, lw=0)

            x_top = np.nanmedian(x_d[top_mask])
            ax.axvline(x_top, color="0.25", lw=0.75, ls=":", alpha=0.9)

            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(*ylim)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(4))

            if col == 0:
                ax.set_ylabel(ylabel)
            else:
                ax.set_yticklabels([])
            if row == 0:
                ax.set_title(rf"$z={data.z:.1f}$", fontsize=9.5)
                if col == 0:
                    ax.legend(frameon=False, loc="upper left")
            if row < len(metric_rows) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$\Delta\log f_{\rm esc}$ at fixed $M_{\rm halo}$")

    out = os.path.join(OUT_DIR, "rare_leakers_anisotropy_vs_fesc_residual.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def ring_pixel_centers(nside: int):
    lon = []
    lat = []
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)

    for ipix in range(1, npix + 1):
        if ipix <= ncap:
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ipix)))
            iphi = ipix - 2 * iring * (iring - 1)
            z = 1.0 - iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        elif ipix <= npix - ncap:
            ip = ipix - ncap - 1
            iring = ip // (4 * nside) + nside
            iphi = ip % (4 * nside) + 1
            z = (2 * nside - iring) * 2.0 / (3.0 * nside)
            shift = 0.5 if ((iring + nside) % 2 == 0) else 0.0
            phi = (iphi - shift) * np.pi / (2.0 * nside)
        else:
            ip = npix - ipix + 1
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ip)))
            iphi = ip - 2 * iring * (iring - 1)
            z = -1.0 + iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)

        lon.append(((phi + np.pi) % (2.0 * np.pi)) - np.pi)
        lat.append(np.arcsin(np.clip(z, -1.0, 1.0)))

    return np.asarray(lon), np.asarray(lat)


PIX_LON, PIX_LAT = ring_pixel_centers(NSIDE)


def select_gallery_index(data: SnapData) -> int:
    """Pick a representative bright-end leaker: high Nesc and nonzero dustfree map."""
    top_mask = top_leaker_mask(data, frac=max(TOP_FRACTION, 0.03))
    candidates = np.where(top_mask & (data.map_df.mean(axis=1) > 0))[0]
    if len(candidates) == 0:
        candidates = np.where(data.nesc_dtm > 0)[0]
    score = leaker_score(data)[candidates]
    return int(candidates[np.nanargmax(score)])


def plot_map_gallery(cache: dict[int, SnapData]) -> str:
    rows = len(REP_SNAPS)
    fig, axes = plt.subplots(
        rows, 3,
        figsize=(7.4, 2.25 * rows),
        subplot_kw={"projection": "mollweide"},
    )
    plt.subplots_adjust(left=0.02, right=0.97, bottom=0.05, top=0.93, hspace=0.12, wspace=0.04)

    fesc_vmax = 18.0
    supp_norm = Normalize(vmin=0.0, vmax=1.0)
    fesc_norm = Normalize(vmin=0.0, vmax=fesc_vmax)
    fesc_cmap = "magma"
    supp_cmap = "viridis"

    for row, (snap, _name) in enumerate(REP_SNAPS):
        data = cache[snap]
        idx = select_gallery_index(data)
        maps = [
            data.map_dtm[idx] * 100.0,
            data.map_df[idx] * 100.0,
        ]
        with np.errstate(divide="ignore", invalid="ignore"):
            supp = 1.0 - np.divide(data.map_dtm[idx], data.map_df[idx], out=np.full(N_PIX, np.nan), where=data.map_df[idx] > 0)
        supp = np.clip(supp, 0.0, 1.0)
        maps.append(supp)

        for col in range(3):
            ax = axes[row, col]
            if col < 2:
                sc = ax.scatter(
                    PIX_LON, PIX_LAT, c=maps[col], s=7, marker="s",
                    cmap=fesc_cmap, norm=fesc_norm, linewidths=0, rasterized=True,
                )
            else:
                sc = ax.scatter(
                    PIX_LON, PIX_LAT, c=maps[col], s=7, marker="s",
                    cmap=supp_cmap, norm=supp_norm, linewidths=0, rasterized=True,
                )
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.grid(False)
            if row == 0:
                ax.set_title(["DTM", "Dustfree", "Dust suppression"][col], fontsize=9.5)
            if col == 0:
                ax.text(
                    -0.06, 0.5,
                    rf"$z={data.z:.1f}$" + "\n" + rf"$\log M={data.log_mhalo[idx]:.2f}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8,
                )

    cax1 = fig.add_axes([0.20, 0.965, 0.28, 0.014])
    cb1 = fig.colorbar(plt.cm.ScalarMappable(norm=fesc_norm, cmap=fesc_cmap), cax=cax1, orientation="horizontal")
    cb1.set_label(r"$f_{\rm esc}$ (%)", labelpad=1)
    cb1.ax.tick_params(labelsize=7, pad=1)

    cax2 = fig.add_axes([0.62, 0.965, 0.24, 0.014])
    cb2 = fig.colorbar(plt.cm.ScalarMappable(norm=supp_norm, cmap=supp_cmap), cax=cax2, orientation="horizontal")
    cb2.set_label(r"$1-f_{\rm DTM}/f_{\rm dustfree}$", labelpad=1)
    cb2.ax.tick_params(labelsize=7, pad=1)

    out = os.path.join(OUT_DIR, "rare_leakers_map_gallery.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


ABS_MU_FACE_FIRST = 0.99 - np.arange(50) * 0.02
ABS_MU_EDGE_TO_FACE = ABS_MU_FACE_FIRST[::-1]


def fold_mu(mu: np.ndarray) -> np.ndarray:
    south = mu[:, :50]
    north = mu[:, 99:49:-1]
    folded = 0.5 * (south + north)
    return folded[:, ::-1]


def normalized_profiles(mu: np.ndarray) -> np.ndarray:
    prof = fold_mu(mu)
    mean = np.nanmean(prof, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        norm = np.divide(prof, mean[:, None], out=np.full_like(prof, np.nan), where=mean[:, None] > 0)
    return norm


def log_ratio_profiles(mu: np.ndarray) -> np.ndarray:
    norm = normalized_profiles(mu)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(norm > 0, np.log10(norm), np.nan)


def median_band(prof: np.ndarray):
    return np.nanpercentile(prof, [16, 50, 84], axis=0)


def plot_mu_profiles(cache: dict[int, SnapData]) -> str:
    fig, axes = plt.subplots(
        len(REP_SNAPS), 2,
        figsize=(6.6, 5.8),
        sharex=True,
        sharey=True,
    )
    plt.subplots_adjust(left=0.10, right=0.98, bottom=0.09, top=0.94, hspace=0.08, wspace=0.08)

    variant_info = [
        ("DTM", "mu_dtm", "#c23b22"),
        ("Dustfree", "mu_df", "#2c6db2"),
    ]

    for row, (snap, _name) in enumerate(REP_SNAPS):
        data = cache[snap]
        top_mask = top_leaker_mask(data)
        ctrl_mask = mass_matched_controls(data.log_mhalo, top_mask, snap)

        for col, (title, attr, color) in enumerate(variant_info):
            ax = axes[row, col]
            prof = log_ratio_profiles(getattr(data, attr))
            for mask, ls, label, alpha in [
                (top_mask, "-", "Top leakers", 0.18),
                (ctrl_mask, "--", "Mass-matched controls", 0.10),
            ]:
                if mask.sum() < 2:
                    continue
                p16, med, p84 = median_band(prof[mask])
                ax.fill_between(ABS_MU_EDGE_TO_FACE, p16, p84, color=color, alpha=alpha, lw=0)
                ax.plot(ABS_MU_EDGE_TO_FACE, med, color=color, ls=ls, lw=1.5, label=label)

            ax.set_xlim(0.0, 1.0)
            ax.set_ylim(-0.25, 0.25)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.axhline(0.0, color="0.55", lw=0.7, ls=":")
            if row == 0:
                ax.set_title(title, fontsize=9.5)
            if col == 0:
                ax.set_ylabel(rf"$z={data.z:.1f}$" + "\n" + r"$\log_{10}\,[f_{\rm esc}(|\cos\theta|)/\langle f_{\rm esc}\rangle]$")
            else:
                ax.set_yticklabels([])
            if row == len(REP_SNAPS) - 1:
                ax.set_xlabel(r"$|\cos\theta|$ (0=edge-on, 1=face-on)")
            else:
                ax.set_xticklabels([])
            if row == 0 and col == 0:
                ax.legend(frameon=False, loc="upper left")

    out = os.path.join(OUT_DIR, "rare_leakers_mu_profiles.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def print_summary(cache: dict[int, SnapData]) -> None:
    print("\nSummary for DTM-selected top leakers:", flush=True)
    for snap, _name in STATS_SNAPS:
        data = cache[snap]
        top_mask = top_leaker_mask(data)
        ctrl_mask = mass_matched_controls(data.log_mhalo, top_mask, snap)

        g_d = gini_rows(data.map_dtm)
        g_f = gini_rows(data.map_df)
        a_d = half_flux_area(data.map_dtm)
        a_f = half_flux_area(data.map_df)
        t_d = top_fraction(data.map_dtm)
        t_f = top_fraction(data.map_df)
        with np.errstate(divide="ignore", invalid="ignore"):
            dust_supp = 1.0 - data.fesc_dtm / data.fesc_df

        def med(arr, mask):
            return float(np.nanmedian(arr[mask])) if mask.sum() else np.nan

        frac_flux = float(np.nansum(data.nesc_dtm[top_mask]) / np.nansum(data.nesc_dtm))
        print(
            f"snap{snap:03d} z={data.z:.2f} N={len(data.gid):,} "
            f"top={top_mask.sum():,} top_flux={frac_flux:.3f} "
            f"Gini DTM top/ctrl={med(g_d, top_mask):.3f}/{med(g_d, ctrl_mask):.3f} "
            f"DF={med(g_f, top_mask):.3f}/{med(g_f, ctrl_mask):.3f} "
            f"A50 DTM top/ctrl={med(a_d, top_mask):.3f}/{med(a_d, ctrl_mask):.3f} "
            f"top10 DTM top/ctrl={med(t_d, top_mask):.3f}/{med(t_d, ctrl_mask):.3f} "
            f"dust_supp top/ctrl={med(dust_supp, top_mask):.3f}/{med(dust_supp, ctrl_mask):.3f}",
            flush=True,
        )


def main() -> None:
    needed = sorted({snap for snap, _ in STATS_SNAPS + REP_SNAPS})
    names = {snap: name for snap, name in STATS_SNAPS + REP_SNAPS}
    cache: dict[int, SnapData] = {}
    for snap in needed:
        print(f"Loading snap{snap:03d} ...", flush=True)
        cache[snap] = load_common_snap(snap, names[snap])
        d = cache[snap]
        print(f"  z={d.z:.3f}, common massive halos={len(d.gid):,}", flush=True)

    print_summary(cache)

    outs = [
        plot_metric_summary(cache),
        plot_metric_summary_residual(cache),
        plot_map_gallery(cache),
        plot_mu_profiles(cache),
    ]
    print("\nSaved figures:", flush=True)
    for out in outs:
        print(f"  {out}", flush=True)


if __name__ == "__main__":
    main()
