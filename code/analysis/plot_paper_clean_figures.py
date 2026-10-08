#!/usr/bin/env python3
"""
Paper-style Lumina LyC figures.

Rules for this pass:
  - no figure or panel titles;
  - one scientific content per figure;
  - median curves are shown with 16-84 percentile ranges whenever possible;
  - heatmaps are avoided in the main figure set.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "pipeline"))
from config import get_simpath  # noqa: E402

CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
FIG_DIR = ROOT / "figures" / "final_lumina_science"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "paper_clean"
ARCHIVE_DIR = ROOT / "figures" / "_intermediate_cache"

FIG_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SCALAR_CACHE = ARCHIVE_DIR / "prelim_science" / "prelim_scalar_stats_no086_v1.npz"
SUBBOX_CACHE = ARCHIVE_DIR / "prelim_science" / "prelim_subbox_env_stats_no086_v1.npz"
SCREEN_CACHE = ARCHIVE_DIR / "multi_z" / "science_direction_screen_stats_no086_v1.npz"
GEOM_CACHE = ARCHIVE_DIR / "geometry_effects" / "geometry_metrics_no086_v1.npz"
FULL_STATS_CACHE = CACHE_DIR / "paper_clean_full_catalog_binned_stats_no086_v1.npz"
SURFACE_DENSITY_CACHE = CACHE_DIR / "paper_clean_surface_density_stats_no086_v1.npz"
COMPACTNESS_CACHE = CACHE_DIR / "paper_clean_catalog_compactness_stats_no086_v1.npz"

SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 121]
PLOT_SNAPS = [48, 57, 74, 80, 92, 97, 121]
F_ESC_CLOUD = 0.18
L_BOX_CMPC = 500.0
V_BOX_CMPC3 = L_BOX_CMPC**3
STAR_AGE_EXCLUDE_SNAPS = {48}
BUILD_SURFACE_DENSITY_FIGURES = False

LOGM_HIST_EDGES = np.arange(7.0, 13.55, 0.05)
LOGM_HIST_CENTERS = 0.5 * (LOGM_HIST_EDGES[:-1] + LOGM_HIST_EDGES[1:])

MASS_EDGES = np.arange(7.0, 13.55, 0.25)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
LOGF_EDGES = np.linspace(-5.5, -0.35, 104)
LOGF_CENTERS = 0.5 * (LOGF_EDGES[:-1] + LOGF_EDGES[1:])
DUST_RATIO_EDGES = np.linspace(0.0, 1.2, 121)
DUST_RATIO_CENTERS = 0.5 * (DUST_RATIO_EDGES[:-1] + DUST_RATIO_EDGES[1:])
SIGMA_SFR_EDGES = np.linspace(-4.5, 2.0, 66)
SIGMA_SFR_CENTERS = 0.5 * (SIGMA_SFR_EDGES[:-1] + SIGMA_SFR_EDGES[1:])
LOGSFR_EDGES = np.linspace(-4.0, 3.0, 71)
LOGSFR_CENTERS = 0.5 * (LOGSFR_EDGES[:-1] + LOGSFR_EDGES[1:])
HALO_SIGMA_SFR_EDGES = np.linspace(-6.5, 1.0, 76)
HALO_SIGMA_SFR_CENTERS = 0.5 * (HALO_SIGMA_SFR_EDGES[:-1] + HALO_SIGMA_SFR_EDGES[1:])
GAS_NORM_SFR_DENSITY_EDGES = np.linspace(-16.5, -8.0, 86)
GAS_NORM_SFR_DENSITY_CENTERS = 0.5 * (GAS_NORM_SFR_DENSITY_EDGES[:-1] + GAS_NORM_SFR_DENSITY_EDGES[1:])

COLORS = {
    24: "#5E3C99",
    36: "#3B7BBF",
    48: "#0072B2",
    57: "#009E73",
    74: "#66A61E",
    80: "0.42",
    92: "#cf4c2a",
    97: "0.28",
    121: "#111111",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 260,
        }
    )


def ratio(num: np.ndarray | float, den: np.ndarray | float) -> np.ndarray:
    num_arr = np.asarray(num, dtype=float)
    den_arr = np.asarray(den, dtype=float)
    return np.divide(num_arr, den_arr, out=np.full_like(num_arr, np.nan, dtype=float), where=den_arr > 0)


def z_desc_order(z: np.ndarray) -> np.ndarray:
    return np.argsort(z)[::-1]


def apply_redshift_axis(ax, z: np.ndarray) -> None:
    ax.set_xlim(float(np.nanmax(z)) + 0.45, float(np.nanmin(z)) - 0.45)
    ax.set_xlabel("Redshift")


def savefig(fig, name: str) -> None:
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {path}", flush=True)


def quantiles_from_hist(centers: np.ndarray, hist: np.ndarray, quantiles=(0.16, 0.50, 0.84)) -> np.ndarray:
    out = np.full((hist.shape[0], len(quantiles)), np.nan, dtype=float)
    for i, weights in enumerate(hist):
        ok = np.isfinite(weights) & (weights > 0)
        total = float(np.nansum(weights[ok]))
        if total <= 0:
            continue
        x = centers[ok]
        w = weights[ok]
        order = np.argsort(x)
        x = x[order]
        w = w[order]
        cdf = np.cumsum(w) / np.sum(w)
        for j, q in enumerate(quantiles):
            out[i, j] = np.interp(q, cdf, x)
    return out


def weighted_quantile_from_hist(centers: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    ok = np.isfinite(centers) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(ok) == 0:
        return np.full(3, np.nan)
    x = centers[ok]
    w = weights[ok]
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return np.interp([0.16, 0.50, 0.84], cdf, x)


def path_for(snap: int, variant: str) -> Path:
    return CAT_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def compute_full_catalog_binned_stats() -> None:
    payload: dict[str, np.ndarray | float | int] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "mass_edges": MASS_EDGES,
        "mass_centers": MASS_CENTERS,
        "logf_edges": LOGF_EDGES,
        "logf_centers": LOGF_CENTERS,
        "dust_ratio_edges": DUST_RATIO_EDGES,
        "dust_ratio_centers": DUST_RATIO_CENTERS,
    }

    for snap in SNAPS:
        dtm_path = path_for(snap, "dtm")
        df_path = path_for(snap, "dustfree")
        print(f"[read] snap{snap:03d}", flush=True)
        with h5py.File(dtm_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(
            df_path, "r", rdcc_nbytes=256 * 1024 * 1024
        ) as ff:
            n_total = min(len(fd["M_200"]), len(ff["M_200"]))
            z = float(fd.attrs["Redshift"])
            h = float(fd.attrs["HubbleParam"])
            unit_mass = 1.0e10 / h

            fesc_hist = np.zeros((len(MASS_CENTERS), len(LOGF_CENTERS)), dtype=np.float64)
            fesc_weight_hist = np.zeros_like(fesc_hist)
            dust_hist = np.zeros((len(MASS_CENTERS), len(DUST_RATIO_CENTERS)), dtype=np.float64)
            dust_weight_hist = np.zeros_like(dust_hist)
            highmass_nesc: list[np.ndarray] = []
            highmass_logm: list[np.ndarray] = []

            step = 800_000
            for start in range(0, n_total, step):
                stop = min(start + step, n_total)
                if start and start % (step * 10) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mass = np.asarray(fd["M_200"][start:stop], dtype=np.float64) * unit_mass
                ndot = np.asarray(fd["Ndot_int"][start:stop], dtype=np.float64)
                fesc_dtm = np.asarray(fd["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                fesc_df = np.asarray(ff["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD

                valid = np.isfinite(mass) & (mass > 0) & np.isfinite(ndot) & (ndot > 0)
                valid &= np.isfinite(fesc_dtm) & np.isfinite(fesc_df)
                if np.count_nonzero(valid) == 0:
                    continue

                logm = np.log10(mass[valid])
                nd = ndot[valid]
                fd_dtm = np.clip(fesc_dtm[valid], 0.0, None)
                fd_df = np.clip(fesc_df[valid], 0.0, None)

                logf = np.log10(np.clip(fd_dtm, 10**LOGF_EDGES[0], 1.0))
                fesc_hist += np.histogram2d(logm, logf, bins=[MASS_EDGES, LOGF_EDGES])[0]
                fesc_weight_hist += np.histogram2d(logm, logf, bins=[MASS_EDGES, LOGF_EDGES], weights=nd * fd_dtm)[0]

                has_df_escape = fd_df > 0
                if np.count_nonzero(has_df_escape):
                    ratio_vals = np.clip(fd_dtm[has_df_escape] / fd_df[has_df_escape], 0.0, DUST_RATIO_EDGES[-1])
                    dust_weight = nd[has_df_escape] * fd_df[has_df_escape]
                    dust_hist += np.histogram2d(logm[has_df_escape], ratio_vals, bins=[MASS_EDGES, DUST_RATIO_EDGES])[0]
                    dust_weight_hist += np.histogram2d(
                        logm[has_df_escape], ratio_vals, bins=[MASS_EDGES, DUST_RATIO_EDGES], weights=dust_weight
                    )[0]

                high = logm >= 11.5
                if np.count_nonzero(high):
                    highmass_logm.append(logm[high].astype(np.float32))
                    highmass_nesc.append((nd[high] * fd_dtm[high]).astype(np.float64))

            key = f"snap{snap:03d}"
            payload[f"{key}_z"] = z
            payload[f"{key}_fesc_hist"] = fesc_hist
            payload[f"{key}_fesc_weight_hist"] = fesc_weight_hist
            payload[f"{key}_dust_hist"] = dust_hist
            payload[f"{key}_dust_weight_hist"] = dust_weight_hist
            payload[f"{key}_highmass_logm"] = (
                np.concatenate(highmass_logm).astype(np.float32) if highmass_logm else np.empty(0, dtype=np.float32)
            )
            payload[f"{key}_highmass_nesc"] = (
                np.concatenate(highmass_nesc).astype(np.float64) if highmass_nesc else np.empty(0, dtype=np.float64)
            )

    np.savez_compressed(FULL_STATS_CACHE, **payload)
    print(f"[write] {FULL_STATS_CACHE}", flush=True)


def load_full_stats() -> np.lib.npyio.NpzFile:
    if not FULL_STATS_CACHE.exists():
        compute_full_catalog_binned_stats()
    stats = np.load(FULL_STATS_CACHE)
    cached_snaps = tuple(np.asarray(stats["snaps"], dtype=int)) if "snaps" in stats.files else ()
    if cached_snaps != tuple(SNAPS):
        stats.close()
        compute_full_catalog_binned_stats()
        stats = np.load(FULL_STATS_CACHE)
    return stats


def compute_surface_density_stats() -> None:
    payload: dict[str, np.ndarray | float | int] = {
        "snaps": np.asarray(PLOT_SNAPS, dtype=np.int32),
        "sigma_sfr_edges": SIGMA_SFR_EDGES,
        "sigma_sfr_centers": SIGMA_SFR_CENTERS,
        "logsfr_edges": LOGSFR_EDGES,
        "logsfr_centers": LOGSFR_CENTERS,
        "logf_edges": LOGF_EDGES,
        "logf_centers": LOGF_CENTERS,
    }

    for snap in PLOT_SNAPS:
        path = path_for(snap, "dtm")
        print(f"[read surface-density] snap{snap:03d}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            n_total = len(handle["M_200"])
            unit_mass = 1.0e10 / h

            subhalo_id = np.asarray(handle["subhalo_id"][:], dtype=np.int64)
            valid_sid = subhalo_id >= 0
            max_sid = int(np.nanmax(subhalo_id[valid_sid])) + 1 if np.any(valid_sid) else 0

            fof = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
            print(f"  [read re] {fof.name}", flush=True)
            with h5py.File(fof, "r", rdcc_nbytes=256 * 1024 * 1024) as fof_handle:
                re_ckpc_h = np.asarray(fof_handle["Subhalo/SubhaloHalfmassRadType"][:max_sid, 4], dtype=np.float32)
            re_pkpc = re_ckpc_h / h / (1.0 + z)

            sigma_hist = np.zeros((len(SIGMA_SFR_CENTERS), len(LOGF_CENTERS)), dtype=np.float64)
            sfr_hist = np.zeros((len(LOGSFR_CENTERS), len(LOGF_CENTERS)), dtype=np.float64)

            step = 1_000_000
            for start in range(0, n_total, step):
                stop = min(start + step, n_total)
                mass = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * unit_mass
                sfr = np.asarray(handle["SFR_200"][start:stop], dtype=np.float64)
                fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD
                sid = subhalo_id[start:stop]

                valid = (mass > 1.0e9) & (sfr > 0) & np.isfinite(fesc) & (fesc > 0)
                valid &= sid >= 0
                valid &= sid < len(re_pkpc)
                if np.count_nonzero(valid) == 0:
                    continue

                re = re_pkpc[sid[valid]]
                valid_re = np.isfinite(re) & (re > 0)
                if np.count_nonzero(valid_re):
                    sigma = sfr[valid][valid_re] / (np.pi * re[valid_re] ** 2)
                    log_sigma = np.log10(np.clip(sigma, 10**SIGMA_SFR_EDGES[0], 10**SIGMA_SFR_EDGES[-1]))
                    logf_sigma = np.log10(np.clip(fesc[valid][valid_re], 10**LOGF_EDGES[0], 1.0))
                    sigma_hist += np.histogram2d(log_sigma, logf_sigma, bins=[SIGMA_SFR_EDGES, LOGF_EDGES])[0]

                log_sfr = np.log10(np.clip(sfr[valid], 10**LOGSFR_EDGES[0], 10**LOGSFR_EDGES[-1]))
                logf = np.log10(np.clip(fesc[valid], 10**LOGF_EDGES[0], 1.0))
                sfr_hist += np.histogram2d(log_sfr, logf, bins=[LOGSFR_EDGES, LOGF_EDGES])[0]

        key = f"snap{snap:03d}"
        payload[f"{key}_z"] = z
        payload[f"{key}_sigma_hist"] = sigma_hist
        payload[f"{key}_sfr_hist"] = sfr_hist

    np.savez_compressed(SURFACE_DENSITY_CACHE, **payload)
    print(f"[write] {SURFACE_DENSITY_CACHE}", flush=True)


def load_surface_density_stats() -> np.lib.npyio.NpzFile:
    if not SURFACE_DENSITY_CACHE.exists():
        compute_surface_density_stats()
    stats = np.load(SURFACE_DENSITY_CACHE)
    cached_snaps = tuple(np.asarray(stats["snaps"], dtype=int)) if "snaps" in stats.files else ()
    if cached_snaps != tuple(PLOT_SNAPS):
        stats.close()
        compute_surface_density_stats()
        stats = np.load(SURFACE_DENSITY_CACHE)
    return stats


def compute_catalog_compactness_stats() -> None:
    payload: dict[str, np.ndarray | float | int] = {
        "snaps": np.asarray(PLOT_SNAPS, dtype=np.int32),
        "halo_sigma_sfr_edges": HALO_SIGMA_SFR_EDGES,
        "halo_sigma_sfr_centers": HALO_SIGMA_SFR_CENTERS,
        "gas_norm_sfr_density_edges": GAS_NORM_SFR_DENSITY_EDGES,
        "gas_norm_sfr_density_centers": GAS_NORM_SFR_DENSITY_CENTERS,
        "logf_edges": LOGF_EDGES,
        "logf_centers": LOGF_CENTERS,
    }

    for snap in PLOT_SNAPS:
        path = path_for(snap, "dtm")
        print(f"[read compactness] snap{snap:03d}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            n_total = len(handle["M_200"])
            unit_mass = 1.0e10 / h

            sigma_hist = np.zeros((len(HALO_SIGMA_SFR_CENTERS), len(LOGF_CENTERS)), dtype=np.float64)
            gasnorm_hist = np.zeros((len(GAS_NORM_SFR_DENSITY_CENTERS), len(LOGF_CENTERS)), dtype=np.float64)

            step = 800_000
            for start in range(0, n_total, step):
                stop = min(start + step, n_total)
                mass = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * unit_mass
                mgas = np.asarray(handle["M_gas"][start:stop], dtype=np.float64) * unit_mass
                sfr = np.asarray(handle["SFR_200"][start:stop], dtype=np.float64)
                r200 = np.asarray(handle["R_200"][start:stop], dtype=np.float64) / h / (1.0 + z)
                fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64) * F_ESC_CLOUD

                valid = (mass > 1.0e9) & (sfr > 0) & (r200 > 0) & np.isfinite(fesc) & (fesc > 0)
                if np.count_nonzero(valid) == 0:
                    continue

                logf = np.log10(np.clip(fesc[valid], 10**LOGF_EDGES[0], 1.0))
                sigma = sfr[valid] / (np.pi * r200[valid] ** 2)
                log_sigma = np.log10(np.clip(sigma, 10**HALO_SIGMA_SFR_EDGES[0], 10**HALO_SIGMA_SFR_EDGES[-1]))
                sigma_hist += np.histogram2d(log_sigma, logf, bins=[HALO_SIGMA_SFR_EDGES, LOGF_EDGES])[0]

                has_gas = mgas[valid] > 0
                if np.count_nonzero(has_gas):
                    gasnorm = sfr[valid][has_gas] / mgas[valid][has_gas] / r200[valid][has_gas] ** 2
                    log_gasnorm = np.log10(
                        np.clip(gasnorm, 10**GAS_NORM_SFR_DENSITY_EDGES[0], 10**GAS_NORM_SFR_DENSITY_EDGES[-1])
                    )
                    gasnorm_hist += np.histogram2d(log_gasnorm, logf[has_gas], bins=[GAS_NORM_SFR_DENSITY_EDGES, LOGF_EDGES])[0]

        key = f"snap{snap:03d}"
        payload[f"{key}_z"] = z
        payload[f"{key}_halo_sigma_sfr_hist"] = sigma_hist
        payload[f"{key}_gas_norm_sfr_density_hist"] = gasnorm_hist

    np.savez_compressed(COMPACTNESS_CACHE, **payload)
    print(f"[write] {COMPACTNESS_CACHE}", flush=True)


def load_catalog_compactness_stats() -> np.lib.npyio.NpzFile:
    if not COMPACTNESS_CACHE.exists():
        compute_catalog_compactness_stats()
    stats = np.load(COMPACTNESS_CACHE)
    cached_snaps = tuple(np.asarray(stats["snaps"], dtype=int)) if "snaps" in stats.files else ()
    if cached_snaps != tuple(PLOT_SNAPS):
        stats.close()
        compute_catalog_compactness_stats()
        stats = np.load(COMPACTNESS_CACHE)
    return stats


def plot_sample_census() -> None:
    scalar = np.load(SCALAR_CACHE)
    geom = np.load(GEOM_CACHE)
    order = z_desc_order(scalar["z"])
    snap = scalar["snap"][order].astype(int)
    z = scalar["z"][order]
    n_valid = scalar["n_valid"][order]

    geom_count = {int(s): len(geom[f"snap{int(s):03d}_gid"]) for s in geom["snaps"]}
    n_geom = np.array([geom_count.get(int(s), 0) for s in snap], dtype=float)

    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.plot(z, n_valid, color="0.15", marker="o", lw=1.45, label="full catalog")
    ax.plot(z, n_geom, color="#2563eb", marker="s", lw=1.45, label="angular maps")
    ax.set_yscale("log")
    apply_redshift_axis(ax, z)
    ax.set_ylabel("Number of haloes")
    ax.legend(loc="lower left", handlelength=1.8)
    savefig(fig, "sample_census.png")


def plot_global_budget() -> None:
    scalar = np.load(SCALAR_CACHE)
    subbox = np.load(SUBBOX_CACHE)

    order = z_desc_order(scalar["z"])
    z = scalar["z"][order]
    rho_int = scalar["total_int"][order] / V_BOX_CMPC3
    rho_df = scalar["total_esc_df"][order] / V_BOX_CMPC3
    rho_dtm = scalar["total_esc"][order] / V_BOX_CMPC3

    sub_order = z_desc_order(subbox["z"])
    z_sub = subbox["z"][sub_order]
    sub_vol = float(subbox["subbox_length_cmpc"]) ** 3
    cell_rho = subbox["cell_esc"][sub_order] / sub_vol
    p16, p50, p84 = np.nanpercentile(cell_rho, [16, 50, 84], axis=1)

    fig, ax = plt.subplots(figsize=(3.65, 2.9))
    ax.fill_between(z_sub, p16, p84, color="#be123c", alpha=0.16, lw=0, label="100 cMpc, 16-84%")
    ax.plot(z_sub, p50, color="#be123c", alpha=0.55, lw=1.0, ls="--", label="100 cMpc median")
    ax.plot(z, rho_int, color="0.15", marker="o", lw=1.55, label="intrinsic")
    ax.plot(z, rho_df, color="#2563eb", marker="^", lw=1.45, label="escaped, dustfree")
    ax.plot(z, rho_dtm, color="#be123c", marker="s", lw=1.45, label="escaped, DTM")
    ax.set_yscale("log")
    apply_redshift_axis(ax, z)
    ax.set_ylabel(r"Photon rate density [s$^{-1}$ cMpc$^{-3}$]")
    ax.legend(loc="lower left", handlelength=1.7)
    savefig(fig, "global_lyc_budget.png")


def plot_source_mass_scale() -> None:
    scalar = np.load(SCALAR_CACHE)
    order = z_desc_order(scalar["z"])
    z = scalar["z"][order]
    mass_int = scalar["mass_int_hist"][order]
    mass_df = scalar["mass_esc_df_hist"][order]
    mass_dtm = scalar["mass_esc_hist"][order]

    q_int = np.array([weighted_quantile_from_hist(LOGM_HIST_CENTERS, h) for h in mass_int])
    q_df = np.array([weighted_quantile_from_hist(LOGM_HIST_CENTERS, h) for h in mass_df])
    q_dtm = np.array([weighted_quantile_from_hist(LOGM_HIST_CENTERS, h) for h in mass_dtm])

    fig, ax = plt.subplots(figsize=(3.65, 2.9))
    for q, color, marker, label, alpha in [
        (q_int, "0.15", "o", "intrinsic", 0.10),
        (q_df, "#2563eb", "^", "escaped, dustfree", 0.12),
        (q_dtm, "#be123c", "s", "escaped, DTM", 0.14),
    ]:
        ax.fill_between(z, q[:, 0], q[:, 2], color=color, alpha=alpha, lw=0)
        ax.plot(z, q[:, 1], color=color, marker=marker, lw=1.45, label=label)
    apply_redshift_axis(ax, z)
    ax.set_ylim(8.0, 12.6)
    ax.set_ylabel(r"Photon-weighted $\log M_{\rm halo}$")
    ax.legend(loc="upper left", handlelength=1.7)
    savefig(fig, "photon_weighted_halo_mass.png")


def high_mass_share(hist: np.ndarray, threshold: float) -> np.ndarray:
    mask = LOGM_HIST_CENTERS >= threshold
    return ratio(np.nansum(hist[:, mask], axis=1), np.nansum(hist, axis=1))


def plot_escaped_photon_mass_share() -> None:
    scalar = np.load(SCALAR_CACHE)
    order = z_desc_order(scalar["z"])
    z = scalar["z"][order]
    mass_esc = scalar["mass_esc_hist"][order]

    fig, ax = plt.subplots(figsize=(3.65, 2.85))
    for threshold, color in [
        (10.0, "#64748b"),
        (10.5, "#059669"),
        (11.0, "#ea580c"),
        (11.5, "#be123c"),
        (12.0, "#7e22ce"),
    ]:
        ax.plot(
            z,
            high_mass_share(mass_esc, threshold),
            color=color,
            marker="o",
            lw=1.35,
            label=rf"$M_{{\rm halo}}>10^{{{threshold:.1f}}}M_\odot$",
        )
    apply_redshift_axis(ax, z)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Escaped-photon share")
    ax.legend(loc="upper left", handlelength=1.4, fontsize=7.1)
    savefig(fig, "escaped_photon_mass_share.png")


def plot_subbox_escaped_emissivity_scatter() -> None:
    scalar = np.load(SCALAR_CACHE)
    subbox = np.load(SUBBOX_CACHE)

    full_order = z_desc_order(scalar["z"])
    z_full = scalar["z"][full_order]
    rho_full = scalar["total_esc"][full_order] / V_BOX_CMPC3

    sub_order = z_desc_order(subbox["z"])
    z_sub = subbox["z"][sub_order]
    sub_vol = float(subbox["subbox_length_cmpc"]) ** 3
    rho_cell = subbox["cell_esc"][sub_order] / sub_vol
    p05, p16, p50, p84, p95 = np.nanpercentile(rho_cell, [5, 16, 50, 84, 95], axis=1)

    fig, ax = plt.subplots(figsize=(3.65, 2.85))
    ax.fill_between(z_sub, p05, p95, color="#64748b", alpha=0.12, lw=0, label="100 cMpc, 5-95%")
    ax.fill_between(z_sub, p16, p84, color="#64748b", alpha=0.24, lw=0, label="100 cMpc, 16-84%")
    ax.plot(z_sub, p50, color="#334155", marker="o", lw=1.25, label="100 cMpc median")
    ax.plot(z_full, rho_full, color="#be123c", marker="s", lw=1.45, label="500 cMpc")
    ax.set_yscale("log")
    apply_redshift_axis(ax, z_sub)
    ax.set_ylabel(r"$\rho_{\rm esc}^{\rm DTM}$ [s$^{-1}$ cMpc$^{-3}$]")
    ax.legend(loc="lower left", handlelength=1.4, fontsize=7.1)
    savefig(fig, "subbox_escaped_emissivity_scatter.png")


def high_mass_dust_ratio(mass_ratio: np.ndarray, mass_share: np.ndarray, threshold: float) -> np.ndarray:
    mass_edges = np.array([7.0, 8.0, 9.0, 10.0, 10.5, 11.0, 11.5])
    mask = mass_edges >= threshold
    share = mass_share[:, mask]
    ratios = mass_ratio[:, mask]
    return ratio(np.nansum(share, axis=1), np.nansum(share / ratios, axis=1))


def plot_dust_transmission_redshift() -> None:
    data = np.load(SCREEN_CACHE)
    order = z_desc_order(data["dust_z"])
    z = data["dust_z"][order]
    total_ratio = data["dust_esc_ratio"][order]
    mass_ratio = data["dust_mass_bin_ratio"][order]
    mass_share = data["dust_mass_bin_esc_share_dtm"][order]

    fig, ax = plt.subplots(figsize=(3.65, 2.85))
    ax.plot(z, total_ratio, color="0.15", marker="o", lw=1.55, label="all haloes")
    for threshold, color in [(10.5, "#059669"), (11.0, "#ea580c"), (11.5, "#be123c")]:
        ax.plot(
            z,
            high_mass_dust_ratio(mass_ratio, mass_share, threshold),
            color=color,
            marker="o",
            lw=1.35,
            label=rf"$M_{{\rm halo}}>10^{{{threshold:.1f}}}M_\odot$",
        )
    ax.axhline(1.0, color="0.35", lw=0.8, ls=":")
    apply_redshift_axis(ax, z)
    ax.set_ylim(0.55, 1.035)
    ax.set_ylabel(r"$\dot{N}_{\rm esc}^{\rm DTM}/\dot{N}_{\rm esc}^{\rm dustfree}$")
    ax.legend(loc="lower left", handlelength=1.4, fontsize=7.1)
    savefig(fig, "dust_transmission_redshift.png")


def plot_young_star_photon_fraction() -> None:
    data = np.load(ARCHIVE_DIR / "prelim_science" / "prelim_star_age_stats_no086_v1.npz")
    keep = ~np.isin(data["snap"], list(STAR_AGE_EXCLUDE_SNAPS))
    order = z_desc_order(data["z"][keep])
    z = data["z"][keep][order]
    centers = data["age_centers_myr"]
    hist_int = data["hist_int"][keep][order]
    hist_esc = data["hist_esc"][keep][order]

    def frac_younger_than(hist: np.ndarray, age_myr: float) -> np.ndarray:
        young = centers <= age_myr
        return ratio(np.nansum(hist[:, young], axis=1), np.nansum(hist, axis=1))

    fig, ax = plt.subplots(figsize=(3.65, 2.85))
    ax.plot(z, frac_younger_than(hist_int, 5.0), color="#2563eb", ls="--", marker="^", lw=1.25, label="intrinsic, <5 Myr")
    ax.plot(z, frac_younger_than(hist_esc, 5.0), color="#be123c", ls="--", marker="s", lw=1.25, label="escaped, <5 Myr")
    ax.plot(z, frac_younger_than(hist_int, 10.0), color="#2563eb", marker="^", lw=1.45, label="intrinsic, <10 Myr")
    ax.plot(z, frac_younger_than(hist_esc, 10.0), color="#be123c", marker="s", lw=1.45, label="escaped, <10 Myr")
    apply_redshift_axis(ax, z)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("Photon fraction")
    ax.legend(loc="lower left", handlelength=1.7, fontsize=7.0)
    savefig(fig, "young_star_photon_fraction.png")


def plot_fesc_vs_mass(stats: np.lib.npyio.NpzFile) -> None:
    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    for snap in PLOT_SNAPS:
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        hist = stats[f"{key}_fesc_hist"]
        count = np.sum(hist, axis=1)
        q = quantiles_from_hist(LOGF_CENTERS, hist)
        ok = (count >= 50) & np.isfinite(q[:, 1])
        color = COLORS[snap]
        label = rf"$z={z:.1f}$"
        ax.fill_between(MASS_CENTERS[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.10, lw=0)
        ax.plot(MASS_CENTERS[ok], q[ok, 1], color=color, lw=1.45, label=label)
    ax.set_xlim(8.0, 12.8)
    ax.set_ylim(-1.55, -0.60)
    ax.set_xlabel(r"$\log M_{\rm halo}$")
    ax.set_ylabel(r"$\log f_{\rm esc}^{\rm DTM}$")
    ax.legend(loc="lower right", handlelength=1.6)
    savefig(fig, "fesc_vs_halo_mass_percentiles.png")


def plot_fesc_vs_sfr(surface_stats: np.lib.npyio.NpzFile) -> None:
    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    for snap in PLOT_SNAPS:
        key = f"snap{snap:03d}"
        z = float(surface_stats[f"{key}_z"])
        hist = surface_stats[f"{key}_sfr_hist"]
        count = np.sum(hist, axis=1)
        q = quantiles_from_hist(LOGF_CENTERS, hist)
        ok = (count >= 50) & np.isfinite(q[:, 1])
        if np.count_nonzero(ok) < 2:
            continue
        color = COLORS[snap]
        ax.fill_between(LOGSFR_CENTERS[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.10, lw=0)
        ax.plot(LOGSFR_CENTERS[ok], q[ok, 1], color=color, lw=1.35, label=rf"$z={z:.1f}$")
    ax.set_xlim(-3.0, 2.5)
    ax.set_ylim(-2.05, -0.55)
    ax.set_xlabel(r"$\log {\rm SFR}$ [$M_\odot\,{\rm yr}^{-1}$]")
    ax.set_ylabel(r"$\log f_{\rm esc}^{\rm DTM}$")
    ax.legend(loc="lower right", handlelength=1.5)
    savefig(fig, "fesc_vs_sfr_percentiles.png")


def plot_fesc_vs_sfr_surface_density(surface_stats: np.lib.npyio.NpzFile) -> None:
    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    for snap in PLOT_SNAPS:
        key = f"snap{snap:03d}"
        z = float(surface_stats[f"{key}_z"])
        hist = surface_stats[f"{key}_sigma_hist"]
        count = np.sum(hist, axis=1)
        q = quantiles_from_hist(LOGF_CENTERS, hist)
        ok = (count >= 50) & np.isfinite(q[:, 1])
        if np.count_nonzero(ok) < 2:
            continue
        color = COLORS[snap]
        ax.fill_between(SIGMA_SFR_CENTERS[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.10, lw=0)
        ax.plot(SIGMA_SFR_CENTERS[ok], q[ok, 1], color=color, lw=1.35, label=rf"$z={z:.1f}$")
    ax.set_xlim(-4.0, 1.5)
    ax.set_ylim(-2.05, -0.55)
    ax.set_xlabel(r"$\log \Sigma_{\rm SFR}$ [$M_\odot\,{\rm yr}^{-1}\,{\rm kpc}^{-2}$]")
    ax.set_ylabel(r"$\log f_{\rm esc}^{\rm DTM}$")
    ax.legend(loc="lower right", handlelength=1.5)
    savefig(fig, "fesc_vs_sfr_surface_density.png")


def plot_dust_transmission_vs_mass(stats: np.lib.npyio.NpzFile) -> None:
    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    for snap in PLOT_SNAPS:
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        hist = stats[f"{key}_dust_weight_hist"]
        weight = np.sum(hist, axis=1)
        q = quantiles_from_hist(DUST_RATIO_CENTERS, hist)
        ok = (weight > 0) & np.isfinite(q[:, 1])
        color = COLORS[snap]
        label = rf"$z={z:.1f}$"
        ax.fill_between(MASS_CENTERS[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.10, lw=0)
        ax.plot(MASS_CENTERS[ok], q[ok, 1], color=color, lw=1.45, label=label)
    ax.axhline(1.0, color="0.35", lw=0.8, ls=":")
    ax.set_xlim(8.0, 12.8)
    ax.set_ylim(0.48, 1.04)
    ax.set_xlabel(r"$\log M_{\rm halo}$")
    ax.set_ylabel(r"$f_{\rm esc}^{\rm DTM}/f_{\rm esc}^{\rm dustfree}$")
    ax.legend(loc="lower left", handlelength=1.6)
    savefig(fig, "dust_transmission_vs_halo_mass.png")


def plot_massive_tail(stats: np.lib.npyio.NpzFile) -> None:
    fig, ax = plt.subplots(figsize=(3.65, 2.85))
    for snap in PLOT_SNAPS:
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        nesc = np.asarray(stats[f"{key}_highmass_nesc"], dtype=float)
        nesc = nesc[np.isfinite(nesc) & (nesc > 0)]
        if nesc.size < 10:
            continue
        order = np.argsort(nesc)[::-1]
        y = np.cumsum(nesc[order]) / np.sum(nesc)
        x = (np.arange(1, nesc.size + 1) / nesc.size)
        ax.plot(x, y, color=COLORS[snap], lw=1.45, label=rf"$z={z:.1f}$")
    ax.set_xscale("log")
    ax.set_xlim(8.0e-5, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"Rank fraction among $M_{\rm halo}>10^{11.5}M_\odot$")
    ax.set_ylabel("Cumulative escaped-photon share")
    ax.legend(loc="lower right", handlelength=1.6)
    savefig(fig, "massive_leaker_tail.png")


def load_geometry_row(snap: int) -> dict[str, np.ndarray | float]:
    data = np.load(GEOM_CACHE)
    key = f"snap{snap:03d}_"
    return {
        "z": float(data[key + "z"]),
        "log_mhalo": np.asarray(data[key + "log_mhalo"], dtype=float),
        "fesc_df": np.asarray(data[key + "fesc_df"], dtype=float),
        "dust_supp": np.asarray(data[key + "dust_supp"], dtype=float),
        "a50": np.asarray(data[key + "a50_df"], dtype=float),
        "gini": np.asarray(data[key + "gini_df"], dtype=float),
    }


def binned_y_quantiles(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    q = np.full((len(centers), 3), np.nan)
    n = np.zeros(len(centers), dtype=int)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (x >= lo) & (x < hi) & np.isfinite(y)
        n[i] = int(np.count_nonzero(mask))
        if n[i] >= min_count:
            q[i] = np.nanpercentile(y[mask], [16, 50, 84])
    return centers, q, n


def plot_geometry_a50_fesc() -> None:
    row = load_geometry_row(121)
    logm = row["log_mhalo"]
    a50 = row["a50"]
    logf = np.log10(np.clip(row["fesc_df"], 1.0e-5, None))
    z = float(row["z"])

    mass_bins = [
        (11.0, 11.5, "#2563eb", r"$11.0\leq\log M_{\rm halo}<11.5$"),
        (11.5, 12.0, "#f59e0b", r"$11.5\leq\log M_{\rm halo}<12.0$"),
        (12.0, 13.5, "#be123c", r"$\log M_{\rm halo}\geq12.0$"),
    ]
    edges = np.linspace(0.28, 0.505, 10)

    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    for lo, hi, color, label in mass_bins:
        mask = (logm >= lo) & (logm < hi) & np.isfinite(a50) & np.isfinite(logf)
        x, q, n = binned_y_quantiles(a50[mask], logf[mask], edges, min_count=50)
        ok = (n >= 50) & np.isfinite(q[:, 1])
        if np.count_nonzero(ok) < 2:
            continue
        ax.fill_between(x[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.12, lw=0)
        ax.plot(x[ok], q[ok, 1], color=color, lw=1.45, label=label)
    ax.set_xlim(0.36, 0.505)
    ax.set_ylim(-1.10, -0.70)
    ax.set_xlabel(r"$A_{50}^{\rm dustfree}$")
    ax.set_ylabel(r"$\log f_{\rm esc}^{\rm dustfree}$")
    ax.legend(loc="lower right", handlelength=1.5)
    ax.text(0.05, 0.08, rf"$z={z:.2f}$", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5)
    savefig(fig, "geometry_a50_fesc_z4p75.png")


def plot_geometry_metric_vs_mass(metric: str, ylabel: str, filename: str, ylim: tuple[float, float]) -> None:
    data = np.load(GEOM_CACHE)
    fig, ax = plt.subplots(figsize=(3.75, 2.95))
    edges = np.arange(11.0, 13.55, 0.25)
    for snap in [57, 80, 121]:
        key = f"snap{snap:03d}_"
        if key + "log_mhalo" not in data:
            continue
        z = float(data[key + "z"])
        logm = np.asarray(data[key + "log_mhalo"], dtype=float)
        y = np.asarray(data[key + metric], dtype=float)
        x, q, n = binned_y_quantiles(logm, y, edges, min_count=30)
        ok = (n >= 30) & np.isfinite(q[:, 1])
        if np.count_nonzero(ok) < 2:
            continue
        color = COLORS[snap]
        ax.fill_between(x[ok], q[ok, 0], q[ok, 2], color=color, alpha=0.11, lw=0)
        ax.plot(x[ok], q[ok, 1], color=color, lw=1.35, label=rf"$z={z:.1f}$")
    ax.set_xlim(11.0, 12.85)
    ax.set_ylim(*ylim)
    ax.set_xlabel(r"$\log M_{\rm halo}$")
    ax.set_ylabel(ylabel)
    ax.legend(loc="best", handlelength=1.5)
    savefig(fig, filename)


def write_manifest(stats: np.lib.npyio.NpzFile) -> None:
    lines = [
        "Curated Lumina figure set",
        "=" * 25,
        "",
        "Style rules:",
        "  no plot titles; captions should carry the interpretation",
        "  one scientific content per file",
        "  median curves include 16-84 percentile ranges when applicable",
        "",
        "Figures:",
        "  sample_census.png",
        "  global_lyc_budget.png",
        "  subbox_escaped_emissivity_scatter.png",
        "  photon_weighted_halo_mass.png",
        "  escaped_photon_mass_share.png",
        "  fesc_vs_halo_mass_percentiles.png",
        "  dust_transmission_vs_halo_mass.png",
        "  dust_transmission_redshift.png",
        "  massive_leaker_tail.png",
        "  young_star_photon_fraction.png",
        "  geometry_a50_vs_halo_mass.png",
        "  geometry_gini_vs_halo_mass.png",
        "  geometry_a50_fesc_z4p75.png",
        "",
        "Selected full-catalog binned statistics:",
        "snap z N_highmass_leakers top1pct_highmass_escaped_share",
    ]
    for snap in PLOT_SNAPS:
        key = f"snap{snap:03d}"
        z = float(stats[f"{key}_z"])
        nesc = np.asarray(stats[f"{key}_highmass_nesc"], dtype=float)
        nesc = nesc[np.isfinite(nesc) & (nesc > 0)]
        if nesc.size:
            order = np.argsort(nesc)[::-1]
            n_top = max(1, int(np.ceil(0.01 * nesc.size)))
            share = float(np.sum(nesc[order[:n_top]]) / np.sum(nesc))
        else:
            share = np.nan
        lines.append(f"{snap:03d} {z:5.2f} {nesc.size:8d} {share:9.3f}")

    out = FIG_DIR / "README_curated_figures.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)


def main() -> None:
    setup_style()
    stats = load_full_stats()
    plot_sample_census()
    plot_global_budget()
    plot_subbox_escaped_emissivity_scatter()
    plot_source_mass_scale()
    plot_escaped_photon_mass_share()
    plot_fesc_vs_mass(stats)
    if BUILD_SURFACE_DENSITY_FIGURES:
        surface_stats = load_surface_density_stats()
        plot_fesc_vs_sfr(surface_stats)
        plot_fesc_vs_sfr_surface_density(surface_stats)
    plot_dust_transmission_vs_mass(stats)
    plot_dust_transmission_redshift()
    plot_massive_tail(stats)
    plot_young_star_photon_fraction()
    plot_geometry_metric_vs_mass("a50_df", r"$A_{50}^{\rm dustfree}$", "geometry_a50_vs_halo_mass.png", (0.30, 0.52))
    plot_geometry_metric_vs_mass("gini_df", "Gini", "geometry_gini_vs_halo_mass.png", (0.0, 0.32))
    plot_geometry_a50_fesc()
    write_manifest(stats)


if __name__ == "__main__":
    main()
