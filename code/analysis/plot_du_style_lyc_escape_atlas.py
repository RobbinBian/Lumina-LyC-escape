#!/usr/bin/env python3
"""
Exploratory Du-style atlas plots for LyC escape.

The reference visual grammar is a parameter-space plot with small inset maps.
Here the parameter space is built from LyC-relevant quantities, and each inset
is the COLT angular escape map for a representative massive halo.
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
from matplotlib import cm
from matplotlib.colors import LogNorm, Normalize
from matplotlib.offsetbox import AnnotationBbox, OffsetImage

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SNAP = 121
VARIANT = "dtm"
F_ESC_CLOUD = 0.18
NSIDE = 10
SIGMA_HI_912 = 6.30e-18
TAU1_TRANSMISSION = np.exp(-1.0)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.5,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "axes.linewidth": 0.86,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int = SNAP, variant: str = VARIANT) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def ring_pixel_centers(nside: int) -> tuple[np.ndarray, np.ndarray]:
    """Approximate HEALPix RING pixel centers without requiring healpy."""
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


def load_massive_sample(snap: int = SNAP) -> dict[str, np.ndarray | float]:
    path = catalog_path(snap)
    print(f"[read] {path}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        idx = scalar_indices_for_massive(handle)

        maps_raw = np.clip(np.asarray(handle["map"][:], dtype=np.float32), 1.0e-8, 1.0)
        mhalo = np.asarray(handle["M_200"][idx], dtype=np.float64) * mass_unit
        mstar = np.asarray(handle["M_stars"][idx], dtype=np.float64) * mass_unit
        sfr = np.asarray(handle["SFR_200"][idx], dtype=np.float64)
        mgas = np.asarray(handle["M_gas"][idx], dtype=np.float64) * mass_unit
        r200_pkpc = np.asarray(handle["R_200"][idx], dtype=np.float64) / h / (1.0 + z)
        ndot = np.asarray(handle["Ndot_int"][idx], dtype=np.float64)
        f_abs = np.asarray(handle["f_abs"][idx], dtype=np.float64)
        f_hi = np.asarray(handle["f_HI"][idx], dtype=np.float64)
        gid = np.asarray(handle["massive_gid"], dtype=np.int64)

    maps_cloud = maps_raw * F_ESC_CLOUD
    mean_fesc = np.mean(maps_cloud, axis=1)
    anisotropy = np.divide(
        np.std(maps_cloud, axis=1),
        mean_fesc,
        out=np.full_like(mean_fesc, np.nan),
        where=mean_fesc > 0.0,
    )
    f_cov_tau1 = np.mean(maps_raw < TAU1_TRANSMISSION, axis=1)
    half_flux_area = half_flux_area_fraction(maps_cloud)
    gini = gini_coefficient(maps_cloud)
    sigma_sfr_vir = np.divide(
        sfr,
        np.pi * r200_pkpc**2,
        out=np.full_like(sfr, np.nan),
        where=r200_pkpc > 0.0,
    )
    gas_depletion = np.divide(
        sfr,
        mgas,
        out=np.full_like(sfr, np.nan),
        where=mgas > 0.0,
    )

    return {
        "z": z,
        "gid": gid,
        "map": maps_cloud,
        "mhalo": mhalo,
        "mstar": mstar,
        "sfr": sfr,
        "mgas": mgas,
        "r200_pkpc": r200_pkpc,
        "ndot": ndot,
        "f_abs": f_abs,
        "f_hi": f_hi,
        "mean_fesc": mean_fesc,
        "f_cov_tau1": f_cov_tau1,
        "anisotropy": anisotropy,
        "half_flux_area": half_flux_area,
        "gini": gini,
        "sigma_sfr_vir": sigma_sfr_vir,
        "gas_depletion": gas_depletion,
    }


def half_flux_area_fraction(values: np.ndarray) -> np.ndarray:
    sorted_desc = np.sort(values, axis=1)[:, ::-1]
    total = sorted_desc.sum(axis=1)
    cumsum = np.cumsum(sorted_desc, axis=1)
    reached = cumsum >= 0.5 * total[:, None]
    first = np.argmax(reached, axis=1) + 1
    return np.divide(first, values.shape[1], out=np.full(total.shape, np.nan), where=total > 0.0)


def gini_coefficient(values: np.ndarray) -> np.ndarray:
    sorted_asc = np.sort(values, axis=1)
    n = values.shape[1]
    ii = np.arange(1, n + 1, dtype=np.float64)
    total = sorted_asc.sum(axis=1)
    return np.divide(
        2.0 * (ii * sorted_asc).sum(axis=1),
        n * total,
        out=np.full(total.shape, np.nan),
        where=total > 0.0,
    ) - (n + 1.0) / n


def angular_rgb(values: np.ndarray, norm: Normalize, cmap_name: str = "inferno") -> np.ndarray:
    lon_edges = np.linspace(-np.pi, np.pi, 65)
    lat_edges = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 33)
    weighted = np.histogram2d(LAT, LON, bins=[lat_edges, lon_edges], weights=values)[0]
    counts = np.histogram2d(LAT, LON, bins=[lat_edges, lon_edges])[0]
    grid = np.divide(weighted, counts, out=np.full_like(weighted, np.nan), where=counts > 0.0)
    finite = np.isfinite(grid)
    fill = np.nanmedian(grid[finite]) if np.any(finite) else 0.0
    grid = np.where(finite, grid, fill)
    rgba = cm.get_cmap(cmap_name)(norm(grid))
    return (rgba[::-1, :, :3] * 255).astype(np.uint8)


def representative_indices(x: np.ndarray, y: np.ndarray, valid: np.ndarray, n_x: int = 4, n_y: int = 2) -> np.ndarray:
    pool = np.flatnonzero(valid)
    if pool.size == 0:
        return pool

    xx = x[pool]
    yy = y[pool]
    xq = np.nanquantile(xx, [0.03, 0.97])
    yq = np.nanquantile(yy, [0.05, 0.95])
    xn = (np.clip(xx, *xq) - xq[0]) / max(xq[1] - xq[0], 1.0e-12)
    yn = (np.clip(yy, *yq) - yq[0]) / max(yq[1] - yq[0], 1.0e-12)

    chosen: list[int] = []
    for tx in np.linspace(0.10, 0.90, n_x):
        for ty in np.linspace(0.16, 0.84, n_y):
            dist = (xn - tx) ** 2 + (yn - ty) ** 2
            order = np.argsort(dist)
            for pos in order[:50]:
                idx = int(pool[pos])
                if idx not in chosen:
                    chosen.append(idx)
                    break
    return np.asarray(chosen, dtype=np.int64)


def add_map_insets(
    ax: plt.Axes,
    data: dict[str, np.ndarray | float],
    x: np.ndarray,
    y: np.ndarray,
    selected: np.ndarray,
    norm: Normalize,
    zoom: float = 0.52,
) -> None:
    maps = np.asarray(data["map"])
    for idx in selected:
        rgb = angular_rgb(maps[idx], norm)
        image = OffsetImage(rgb, zoom=zoom, interpolation="nearest")
        box = AnnotationBbox(
            image,
            (float(x[idx]), float(y[idx])),
            frameon=True,
            bboxprops={"edgecolor": "0.12", "linewidth": 0.55, "facecolor": "white"},
            pad=0.03,
            zorder=5,
        )
        ax.add_artist(box)


def draw_atlas(
    data: dict[str, np.ndarray | float],
    x: np.ndarray,
    y: np.ndarray,
    color: np.ndarray,
    xlabel: str,
    ylabel: str,
    out_stem: str,
    xscale: str = "linear",
    yscale: str = "linear",
    color_label: str = r"$\log_{10}(M_{200}/M_\odot)$",
    xlim: tuple[float, float] | None = None,
    ylim: tuple[float, float] | None = None,
) -> Path:
    z = float(data["z"])
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(color) & (y > 0.0)
    if xscale == "log":
        valid &= x > 0.0
    if yscale == "log":
        valid &= y > 0.0

    setup_style()
    fig, ax = plt.subplots(figsize=(8.0, 5.55))
    if np.count_nonzero(valid) > 10:
        hb = ax.hexbin(
            x[valid],
            y[valid],
            C=color[valid],
            gridsize=42,
            reduce_C_function=np.nanmedian,
            mincnt=3,
            cmap="viridis",
            linewidths=0.0,
            alpha=0.72,
            xscale=xscale,
            yscale=yscale,
        )
        cb = fig.colorbar(hb, ax=ax, pad=0.012, fraction=0.045)
        cb.set_label(color_label)

    ax.scatter(x[valid], y[valid], s=3.5, c="0.15", alpha=0.11, lw=0, rasterized=True)

    selected = representative_indices(x, y, valid)
    fesc_norm = Normalize(vmin=0.0, vmax=F_ESC_CLOUD)
    add_map_insets(ax, data, x, y, selected, fesc_norm)
    ax.scatter(x[selected], y[selected], s=16, facecolor="none", edgecolor="#d94801", lw=0.75, zorder=6)

    ax.set_xscale(xscale)
    ax.set_yscale(yscale)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.text(0.02, 0.98, rf"$z={z:.2f}$ massive-halo map sample", transform=ax.transAxes, ha="left", va="top")
    ax.grid(alpha=0.14, lw=0.45)

    sm = cm.ScalarMappable(norm=fesc_norm, cmap="inferno")
    sm.set_array([])
    cax = ax.inset_axes([0.57, 0.925, 0.31, 0.027])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label(r"inset: angular $f_{\rm esc,LyC}$", labelpad=1.0, fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.0, length=2.2)
    cax.xaxis.set_label_position("top")
    cax.xaxis.set_ticks_position("top")

    out = OUT_DIR / f"{out_stem}_snap{SNAP:03d}.png"
    pdf = out.with_suffix(".pdf")
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out}", flush=True)
    return out


def main() -> None:
    data = load_massive_sample(SNAP)
    mhalo = np.asarray(data["mhalo"])
    log_mhalo = np.log10(np.clip(mhalo, 1.0, None))
    mean_fesc = np.asarray(data["mean_fesc"])

    draw_atlas(
        data,
        np.asarray(data["f_cov_tau1"]),
        mean_fesc,
        log_mhalo,
        xlabel=rf"$f_{{\rm cov}}(\tau_{{912,eff}}>1)$ from angular $f_{{\rm esc}}$",
        ylabel=rf"$\langle f_{{\rm esc,LyC}}(\Omega)\rangle$",
        out_stem="du_style_fcov_fesc_atlas",
        xlim=(-0.05, 1.05),
        ylim=(-0.006, 0.187),
    )

    draw_atlas(
        data,
        np.asarray(data["sigma_sfr_vir"]),
        mean_fesc,
        np.asarray(data["f_cov_tau1"]),
        xlabel=r"${\rm SFR}/(\pi R_{200}^2)\ [{\rm M_\odot\,yr^{-1}\,pkpc^{-2}}]$",
        ylabel=rf"$\langle f_{{\rm esc,LyC}}(\Omega)\rangle$",
        out_stem="du_style_sigmasfr_fesc_atlas",
        xscale="log",
        color_label=rf"$f_{{\rm cov}}(\tau_{{912,eff}}>1)$",
        ylim=(-0.006, 0.187),
    )

    draw_atlas(
        data,
        np.asarray(data["anisotropy"]),
        mean_fesc,
        np.asarray(data["half_flux_area"]),
        xlabel=rf"$\sigma[f_{{\rm esc}}(\Omega)]/\langle f_{{\rm esc}}(\Omega)\rangle$",
        ylabel=rf"$\langle f_{{\rm esc,LyC}}(\Omega)\rangle$",
        out_stem="du_style_anisotropy_fesc_atlas",
        color_label="half-flux solid-angle fraction",
        xlim=(0.0, 0.42),
        ylim=(-0.006, 0.187),
    )


if __name__ == "__main__":
    main()
