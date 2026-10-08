#!/usr/bin/env python3
"""Representative angular escape maps by mu-profile shape class."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[2]
# 2026-08-19: was /scratch/juno/dal613351/LyC/catalogs, another user's
# scratch space that does not exist here, so this script could never have
# run. Same defect already fixed in plot_mu_profile_shape_multiredshift.py.
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE_PATH = CACHE_DIR / "mu_shape_representative_maps_z6_v1.npz"

SNAP = 97
NSIDE = 10
NPIX = 12 * NSIDE**2
N_MU_BINS = 100
F_ESC_CLOUD = 0.18
SHAPES = ("Bowl", "Dome", "Rising", "Falling", "Flat")
SHAPE_COLORS = {
    "Bowl": "#4C72B0",
    "Dome": "#DD8452",
    "Rising": "#55A868",
    "Falling": "#C44E52",
    "Flat": "#8172B3",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.0,
            "xtick.labelsize": 6.6,
            "ytick.labelsize": 6.6,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def classify_shape(profile_norm: np.ndarray) -> str:
    variation = float(np.nanstd(profile_norm))
    if variation < 0.05:
        return "Flat"

    n_bins = profile_norm.size
    start = float(np.nanmean(profile_norm[: n_bins // 5]))
    end = float(np.nanmean(profile_norm[-n_bins // 5 :]))
    mid = float(np.nanmean(profile_norm[2 * n_bins // 5 : 3 * n_bins // 5]))

    slope = end - start
    curvature = mid - 0.5 * (start + end)
    if abs(curvature) > 0.5 * abs(slope):
        if curvature < -0.05:
            return "Bowl"
        if curvature > 0.05:
            return "Dome"
        return "Bowl" if curvature <= 0 else "Dome"
    return "Rising" if slope > 0 else "Falling"


def ring_pixel_centers(nside: int) -> tuple[np.ndarray, np.ndarray]:
    lon = []
    lat = []
    npix = 12 * nside**2
    ncap = 2 * nside * (nside - 1)

    for ipix in range(1, npix + 1):
        if ipix <= ncap:
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ipix)))
            iphi = ipix - 2 * iring * (iring - 1)
            z_coord = 1.0 - iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)
        elif ipix <= npix - ncap:
            ip = ipix - ncap - 1
            iring = ip // (4 * nside) + nside
            iphi = ip % (4 * nside) + 1
            z_coord = (2 * nside - iring) * 2.0 / (3.0 * nside)
            shift = 0.5 if ((iring + nside) % 2 == 0) else 0.0
            phi = (iphi - shift) * np.pi / (2.0 * nside)
        else:
            ip = npix - ipix + 1
            iring = int(0.5 * (1 + np.sqrt(1 + 2 * ip)))
            iphi = ip - 2 * iring * (iring - 1)
            z_coord = -1.0 + iring**2 / (3.0 * nside**2)
            phi = (iphi - 0.5) * np.pi / (2.0 * iring)

        lon.append(((phi + np.pi) % (2.0 * np.pi)) - np.pi)
        lat.append(np.arcsin(np.clip(z_coord, -1.0, 1.0)))

    return np.asarray(lon), np.asarray(lat)


def sky_unit_vectors(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    cos_lat = np.cos(lat)
    return np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))


def nearest_sky_grid(
    pixel_lon: np.ndarray,
    pixel_lat: np.ndarray,
    n_lon: int = 420,
    n_lat: int = 210,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lon_edges = np.linspace(-np.pi, np.pi, n_lon + 1)
    lat_edges = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_lat + 1)
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_grid, lat_grid = np.meshgrid(lon_centers, lat_centers)
    grid_vec = sky_unit_vectors(lon_grid.ravel(), lat_grid.ravel())
    pixel_vec = sky_unit_vectors(pixel_lon, pixel_lat)

    nearest = np.empty(grid_vec.shape[0], dtype=np.int32)
    chunk = 16000
    for start in range(0, grid_vec.shape[0], chunk):
        stop = min(start + chunk, grid_vec.shape[0])
        nearest[start:stop] = np.argmax(grid_vec[start:stop] @ pixel_vec.T, axis=1)

    lon_edges_grid, lat_edges_grid = np.meshgrid(lon_edges, lat_edges)
    return lon_edges_grid, lat_edges_grid, nearest.reshape(n_lat, n_lon)


def matched_halo_values(handle: h5py.File, massive_gid: np.ndarray) -> dict[str, np.ndarray]:
    gid = np.asarray(handle["gid"][:], dtype=np.int64)
    positions = np.searchsorted(gid, massive_gid)
    valid = positions < gid.size
    valid[valid] &= gid[positions[valid]] == massive_gid[valid]
    valid_rows = np.flatnonzero(valid)
    positions = positions[valid]
    order = np.argsort(positions)
    positions = positions[order]
    valid_rows = valid_rows[order]

    hubble = float(handle.attrs["HubbleParam"])
    mass_unit = 1.0e10 / hubble
    return {
        "rows": valid_rows,
        "fesc": np.asarray(handle["f_esc"][positions], dtype=float),
        "ndot": np.asarray(handle["Ndot_int"][positions], dtype=float),
        "mstar": np.asarray(handle["M_stars"][positions], dtype=float) * mass_unit,
        "mhalo": np.asarray(handle["M_200"][positions], dtype=float) * mass_unit,
    }


def select_representatives(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE_PATH.exists() and not force:
        with np.load(CACHE_PATH, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CATALOG_DIR / f"ion_{SNAP:03d}_dtm.hdf5"
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        redshift = float(handle.attrs["Redshift"])
        mu = np.asarray(handle["mu"][:], dtype=float)
        massive_gid = np.asarray(handle["massive_gid"][:], dtype=np.int64)
        values = matched_halo_values(handle, massive_gid)

        rows = values["rows"]
        mu = mu[rows]
        massive_gid = massive_gid[rows]
        mu_mean = np.nanmean(mu, axis=1, keepdims=True)
        mu_norm = np.divide(mu, mu_mean, out=np.ones_like(mu), where=mu_mean > 0)
        labels = np.asarray([classify_shape(profile) for profile in mu_norm])

        selected_rows = []
        selected_gids = []
        selected_counts = []
        selected_profiles = []
        selected_maps = []
        selected_fesc = []
        selected_ndot = []
        selected_mstar = []
        selected_mhalo = []
        selected_score = []

        for shape in SHAPES:
            mask = labels == shape
            candidates = np.flatnonzero(mask)
            if candidates.size == 0:
                raise RuntimeError(f"No {shape} profiles found in snap {SNAP}")

            median_profile = np.nanmedian(mu_norm[mask], axis=0)
            profile_distance = np.sqrt(np.nanmean((mu_norm[candidates] - median_profile) ** 2, axis=1))
            finite_fesc = np.clip(values["fesc"][mask], 1.0e-5, None)
            finite_mstar = np.clip(values["mstar"][mask], 1.0, None)
            fesc_penalty = np.abs(
                np.log10(np.clip(values["fesc"][candidates], 1.0e-5, None)) - np.nanmedian(np.log10(finite_fesc))
            )
            mass_penalty = np.abs(
                np.log10(np.clip(values["mstar"][candidates], 1.0, None)) - np.nanmedian(np.log10(finite_mstar))
            )
            norm_distance = np.nanmedian(profile_distance[np.isfinite(profile_distance)])
            score = profile_distance / max(norm_distance, 1.0e-6) + 0.15 * fesc_penalty + 0.10 * mass_penalty
            chosen = int(candidates[np.nanargmin(score)])
            row = int(rows[chosen])

            selected_rows.append(row)
            selected_gids.append(int(massive_gid[chosen]))
            selected_counts.append(int(candidates.size))
            selected_profiles.append(mu_norm[chosen])
            selected_maps.append(np.asarray(handle["map"][row], dtype=np.float32))
            selected_fesc.append(float(values["fesc"][chosen]))
            selected_ndot.append(float(values["ndot"][chosen]))
            selected_mstar.append(float(values["mstar"][chosen]))
            selected_mhalo.append(float(values["mhalo"][chosen]))
            selected_score.append(float(score[np.nanargmin(score)]))

    payload = {
        "snap": np.asarray(SNAP, dtype=np.int32),
        "redshift": np.asarray(redshift, dtype=float),
        "shape_names": np.asarray(SHAPES),
        "rows": np.asarray(selected_rows, dtype=np.int64),
        "gid": np.asarray(selected_gids, dtype=np.int64),
        "counts": np.asarray(selected_counts, dtype=np.int64),
        "profiles": np.asarray(selected_profiles, dtype=float),
        "maps": np.asarray(selected_maps, dtype=np.float32),
        "fesc": np.asarray(selected_fesc, dtype=float),
        "ndot": np.asarray(selected_ndot, dtype=float),
        "mstar": np.asarray(selected_mstar, dtype=float),
        "mhalo": np.asarray(selected_mhalo, dtype=float),
        "score": np.asarray(selected_score, dtype=float),
        "mu_centers": np.linspace(0.0, 1.0, N_MU_BINS),
    }
    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[write] {CACHE_PATH}", flush=True)
    return payload


def plot_gallery(data: dict[str, np.ndarray]) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lon, lat = ring_pixel_centers(NSIDE)
    lon_edges_grid, lat_edges_grid, nearest_grid = nearest_sky_grid(lon, lat)
    shape_names = [str(name) for name in data["shape_names"]]
    maps = F_ESC_CLOUD * np.asarray(data["maps"], dtype=float)
    fesc_halo = F_ESC_CLOUD * np.asarray(data["fesc"], dtype=float)
    profiles = np.asarray(data["profiles"], dtype=float)
    mu_centers = np.asarray(data["mu_centers"], dtype=float)
    redshift = float(data["redshift"])

    fig = plt.figure(figsize=(7.45, 4.15))
    gs = fig.add_gridspec(
        2,
        3,
        left=0.035,
        right=0.995,
        bottom=0.080,
        top=0.805,
        hspace=0.13,
        wspace=0.080,
    )

    cmap = "magma"
    norm = Normalize(vmin=0.0, vmax=F_ESC_CLOUD, clip=True)
    textbox = {"facecolor": "black", "edgecolor": "none", "alpha": 0.48, "pad": 1.1}
    map_axes = []
    prof_finite = profiles[np.isfinite(profiles)]
    ylo = max(0.0, np.floor((np.nanpercentile(prof_finite, 1.0) - 0.03) * 10.0) / 10.0)
    yhi = np.ceil((np.nanpercentile(prof_finite, 99.0) + 0.03) * 10.0) / 10.0
    yhi = max(yhi, 1.1)
    ax_prof = fig.add_subplot(gs[1, 2])
    map_positions = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1))

    for index, shape in enumerate(shape_names):
        ax_map = fig.add_subplot(gs[map_positions[index]], projection="mollweide")
        ax_map.pcolormesh(
            lon_edges_grid,
            lat_edges_grid,
            maps[index][nearest_grid],
            cmap=cmap,
            norm=norm,
            shading="flat",
            antialiased=False,
            rasterized=True,
        )
        ax_map.set_anchor("C")
        ax_map.set_title(shape, color=SHAPE_COLORS[shape], fontsize=9.0, pad=2)
        ax_map.set_xticklabels([])
        ax_map.set_yticklabels([])
        ax_map.grid(False)
        ax_map.text(
            0.04,
            0.08,
            rf"$N_{{\rm halo}}={int(data['counts'][index]):,}$"
            + "\n"
            + rf"$\langle f_{{\rm esc}}(\Omega)\rangle={float(fesc_halo[index]):.2f}$"
            + "\n"
            + rf"$\log M_\star={np.log10(float(data['mstar'][index])):.2f}$",
            transform=ax_map.transAxes,
            ha="left",
            va="bottom",
            color="white",
            fontsize=6.6,
            bbox=textbox,
        )
        map_axes.append(ax_map)

        ax_prof.plot(mu_centers, profiles[index], color=SHAPE_COLORS[shape], lw=1.15, label=shape)

    ax_prof.axhline(1.0, color="0.50", lw=0.55, ls=":")
    ax_prof.set_xlim(0.0, 1.0)
    ax_prof.set_ylim(ylo, yhi)
    ax_prof.set_xlabel(r"$\mu=\cos\theta$", labelpad=1)
    ax_prof.set_ylabel("")
    ax_prof.set_title(r"Profiles: $f_{\rm esc}(\mu)/\langle f_{\rm esc}(\Omega)\rangle$", fontsize=8.0, pad=2)
    ax_prof.grid(True, color="0.86", lw=0.35)
    ax_prof.tick_params(which="both", direction="in", top=True, right=True, pad=1.5)
    ax_prof.legend(loc="lower left", frameon=False, handlelength=1.4, fontsize=6.0)

    cax = fig.add_axes([0.205, 0.890, 0.59, 0.030])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(r"Halo $f_{\rm esc}(\Omega)$", labelpad=1)
    cb.set_ticks([0.0, 0.05, 0.10, 0.15, F_ESC_CLOUD])
    cb.ax.tick_params(labelsize=6.8, pad=1)
    cax.xaxis.set_label_position("top")
    cax.xaxis.set_ticks_position("top")

    fig.text(0.035, 0.890, rf"$z={redshift:.2f}$", ha="left", va="bottom", fontsize=8.5)

    out = OUT_DIR / "mu_shape_representative_angular_maps.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    data = select_representatives(force=False)
    plot_gallery(data)


if __name__ == "__main__":
    main()
