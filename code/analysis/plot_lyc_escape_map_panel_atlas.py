#!/usr/bin/env python3
"""
LyC escape map-panel atlas.

This is a more readable alternative to tiny insets: first show where selected
halos live in the f_cov--f_esc plane, then show large angular maps for those
same halos.
"""

from __future__ import annotations

from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNAP = 121
VARIANT = "dtm"
NSIDE = 10
F_ESC_CLOUD = 0.18
SIGMA_HI_912 = 6.30e-18
TAU1_TRANSMISSION = np.exp(-1.0)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.82,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int = SNAP, variant: str = VARIANT) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def ring_pixel_centers(nside: int) -> tuple[np.ndarray, np.ndarray]:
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


LON, LAT = ring_pixel_centers(NSIDE)


def scalar_indices_for_massive(handle: h5py.File) -> np.ndarray:
    gid_ds = handle["gid"]
    massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
    order = np.argsort(massive_gid)
    targets = massive_gid[order]
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    chunk_size = 1_000_000
    for start in range(0, int(gid_ds.shape[0]), chunk_size):
        stop = min(start + chunk_size, int(gid_ds.shape[0]))
        gids = np.asarray(gid_ds[start:stop], dtype=np.int64)
        if gids.size == 0:
            continue
        lo = int(np.searchsorted(targets, gids[0], side="left"))
        hi = int(np.searchsorted(targets, gids[-1], side="right"))
        if hi > lo:
            loc = np.searchsorted(gids, targets[lo:hi])
            ok = (loc < gids.size) & (gids[loc] == targets[lo:hi])
            target_pos = np.arange(lo, hi, dtype=np.int64)[ok]
            matched_sorted[target_pos] = start + loc[ok]
        if int(gids[-1]) >= int(targets[-1]):
            break
    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    idx = matched_sorted[unsort]
    if np.any(idx < 0):
        raise RuntimeError("Could not match all massive_gid entries")
    return idx


def load_sample() -> dict[str, np.ndarray | float]:
    path = catalog_path()
    print(f"[read] {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        idx = scalar_indices_for_massive(handle)
        maps_raw = np.clip(np.asarray(handle["map"][:], dtype=np.float32), 1.0e-8, 1.0)
        out = {
            "z": z,
            "gid": np.asarray(handle["massive_gid"][:], dtype=np.int64),
            "map_raw": maps_raw,
            "mhalo": np.asarray(handle["M_200"][idx], dtype=np.float64) * mass_unit,
            "sfr": np.asarray(handle["SFR_200"][idx], dtype=np.float64),
            "f_abs": np.asarray(handle["f_abs"][idx], dtype=np.float64),
            "f_hi": np.asarray(handle["f_HI"][idx], dtype=np.float64),
        }
    maps_cloud = maps_raw * F_ESC_CLOUD
    out["map_cloud"] = maps_cloud
    out["mean_fesc"] = maps_cloud.mean(axis=1)
    out["f_cov_tau1"] = np.mean(maps_raw < TAU1_TRANSMISSION, axis=1)
    return out


def choose_sequence(data: dict[str, np.ndarray | float]) -> np.ndarray:
    x = np.asarray(data["f_cov_tau1"])
    y = np.asarray(data["mean_fesc"])
    targets = np.asarray(
        [
            [0.03, 0.150],
            [0.06, 0.135],
            [0.12, 0.115],
            [0.22, 0.092],
            [0.38, 0.075],
            [0.60, 0.062],
            [0.88, 0.052],
        ]
    )
    valid = np.isfinite(x) & np.isfinite(y) & (y > 0.0)
    xv = x[valid]
    yv = y[valid]
    pool = np.flatnonzero(valid)
    chosen: list[int] = []
    for tx, ty in targets:
        dist = ((xv - tx) / 0.16) ** 2 + ((yv - ty) / 0.025) ** 2
        for pos in np.argsort(dist)[:200]:
            idx = int(pool[pos])
            if idx not in chosen:
                chosen.append(idx)
                break
    return np.asarray(chosen, dtype=np.int64)


def map_values(data: dict[str, np.ndarray | float], idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(data["map_raw"])[idx]
    cloud = np.asarray(data["map_cloud"])[idx]
    tau = -np.log(np.clip(raw, 1.0e-8, 1.0))
    nhi_eff = np.clip(tau / SIGMA_HI_912, 1.0e14, None)
    log_nhi = np.log10(nhi_eff)
    ratio = np.log10(np.clip(cloud / np.mean(cloud), 1.0e-3, 1.0e3))
    return 100.0 * cloud, log_nhi, ratio


def draw_moll(ax: plt.Axes, values: np.ndarray, cmap: str, norm, size: float = 9.0) -> None:
    ax.scatter(
        LON,
        LAT,
        c=values,
        s=size,
        marker="s",
        cmap=cmap,
        norm=norm,
        linewidths=0,
        rasterized=True,
    )
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(False)
    ax.set_facecolor("white")


def main() -> None:
    setup_style()
    data = load_sample()
    selected = choose_sequence(data)
    labels = [chr(ord("A") + i) for i in range(selected.size)]

    x = np.asarray(data["f_cov_tau1"])
    y = np.asarray(data["mean_fesc"])
    logm = np.log10(np.clip(np.asarray(data["mhalo"]), 1.0, None))
    z = float(data["z"])

    fig = plt.figure(figsize=(9.4, 11.25))
    gs = fig.add_gridspec(
        selected.size + 1,
        3,
        height_ratios=[1.75] + [1.0] * selected.size,
        left=0.075,
        right=0.93,
        bottom=0.045,
        top=0.96,
        hspace=0.24,
        wspace=0.035,
    )

    ax0 = fig.add_subplot(gs[0, :])
    hb = ax0.hexbin(
        x,
        y,
        C=logm,
        gridsize=48,
        mincnt=3,
        reduce_C_function=np.nanmedian,
        cmap="viridis",
        linewidths=0,
        alpha=0.78,
    )
    ax0.scatter(x, y, s=2.5, c="0.15", alpha=0.09, lw=0, rasterized=True)
    ax0.scatter(x[selected], y[selected], s=42, facecolor="none", edgecolor="#d94801", lw=1.15, zorder=5)
    for lab, idx in zip(labels, selected):
        ax0.text(x[idx] + 0.013, y[idx] + 0.002, lab, color="#d94801", weight="bold", fontsize=9.5)
    ax0.set_xlim(-0.04, 1.04)
    ax0.set_ylim(-0.005, 0.186)
    ax0.set_xlabel(r"$f_{\rm cov}(\tau_{912,eff}>1)$ from angular $f_{\rm esc}$", labelpad=1.5)
    ax0.set_ylabel(r"$\langle f_{\rm esc,LyC}(\Omega)\rangle$")
    ax0.text(0.02, 0.94, rf"$z={z:.2f}$ massive-halo angular-map sample", transform=ax0.transAxes, ha="left", va="top")
    cb0 = fig.colorbar(hb, ax=ax0, pad=0.012, fraction=0.045)
    cb0.set_label(r"$\log_{10}(M_{200}/M_\odot)$")

    fesc_norm = Normalize(vmin=0.0, vmax=18.0)
    nhi_norm = Normalize(vmin=16.1, vmax=17.9)
    ratio_norm = TwoSlopeNorm(vcenter=0.0, vmin=-0.75, vmax=0.75)
    col_specs = [
        (r"$f_{\rm esc,LyC}(\Omega)$ (%)", "inferno", fesc_norm),
        (r"$\log_{10} N_{\rm HI,eff}(\Omega)$", "RdBu_r", nhi_norm),
        (r"$\log_{10}[f_{\rm esc}(\Omega)/\langle f_{\rm esc}\rangle]$", "coolwarm", ratio_norm),
    ]

    map_axes: list[list[plt.Axes]] = []
    for row, (lab, idx) in enumerate(zip(labels, selected), start=1):
        row_axes = []
        fesc_pct, log_nhi, ratio = map_values(data, int(idx))
        values = [fesc_pct, log_nhi, ratio]
        for col, (title, cmap, norm) in enumerate(col_specs):
            ax = fig.add_subplot(gs[row, col], projection="mollweide")
            draw_moll(ax, values[col], cmap, norm, size=10.5)
            if row == 1:
                ax.set_title(title, fontsize=8.8, pad=5.5)
            if col == 0:
                mean_f = y[idx]
                fcov = x[idx]
                ax.text(
                    -0.12,
                    0.50,
                    rf"{lab}" + "\n" + rf"$f_{{\rm esc}}={mean_f:.3f}$" + "\n" + rf"$f_{{\rm cov}}={fcov:.2f}$",
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=7.5,
                )
            row_axes.append(ax)
        map_axes.append(row_axes)

    cbar_y = 0.012
    cbar_h = 0.012
    cbar_w = 0.235
    cbar_xs = [0.13, 0.405, 0.68]
    for x0, (title, cmap, norm) in zip(cbar_xs, col_specs):
        cax = fig.add_axes([x0, cbar_y, cbar_w, cbar_h])
        sm = ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cbar.ax.tick_params(labelsize=6.7, length=2.0)

    out = OUT_DIR / f"lyc_escape_map_panel_atlas_snap{SNAP:03d}.png"
    pdf = out.with_suffix(".pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out}", flush=True)


if __name__ == "__main__":
    main()
