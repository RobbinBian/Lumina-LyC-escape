#!/usr/bin/env python3
"""Gas/opacity diagnostics for mu-profile representative halos.

This figure uses the five representative halos selected for
``mu_shape_representative_angular_maps`` and projects their gas, neutral
hydrogen, LyC optical depth, and angular escape maps in a Fig. 14-like layout.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import sys

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


ROOT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = ROOT / "code" / "analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from plot_escape_channel_mechanism import (  # noqa: E402
    F_ESC_CLOUD,
    HEI_EDGE_EV,
    NPIX,
    angular_a50,
    catalog_path,
    finite_percentile,
    healpix_ring_raster,
    load_gas_projection,
    scalar_indices_for_massive,
    setup_style,
)
from plot_escape_channel_mechanism import HaloCase  # noqa: E402
import plot_escape_channel_mechanism_raytraced as raytrace  # noqa: E402


OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
SNAP = 92
VARIANT = "dtm"
RAYTRACE_MODE = "lhat"
SHAPES = ("Bowl", "Dome", "Rising", "Falling", "Flat")


@dataclass
class AngularMetrics:
    mean: float
    sigma_over_mean: float
    a50: float
    top10: float
    gini: float
    p_above_mean: float
    p_gt_010: float
    dipole: float
    quadrupole: float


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


def gini(values: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))
    total = float(np.sum(x))
    if x.size == 0 or total <= 0.0:
        return np.nan
    idx = np.arange(1, x.size + 1, dtype=np.float64)
    return float(2.0 * np.sum(idx * x) / (x.size * total) - (x.size + 1.0) / x.size)


def top_fraction(values: np.ndarray, fraction: float = 0.10) -> float:
    x = np.sort(np.clip(np.asarray(values, dtype=np.float64), 0.0, None))[::-1]
    total = float(np.sum(x))
    if x.size == 0 or total <= 0.0:
        return np.nan
    k = max(1, int(np.ceil(fraction * x.size)))
    return float(np.sum(x[:k]) / total)


def ring_pixel_centers(nside: int) -> tuple[np.ndarray, np.ndarray]:
    lon: list[float] = []
    lat: list[float] = []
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


def angular_moments(values: np.ndarray) -> tuple[float, float]:
    x = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    total = float(np.sum(x))
    if x.size == 0 or total <= 0.0:
        return np.nan, np.nan
    nside = int(round(np.sqrt(x.size / 12.0)))
    if 12 * nside * nside != x.size:
        return np.nan, np.nan
    lon, lat = ring_pixel_centers(nside)
    cos_lat = np.cos(lat)
    vec = np.column_stack((cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)))
    weight = x / total
    dipole = float(np.linalg.norm(np.sum(weight[:, None] * vec, axis=0)))
    tensor = np.einsum("i,ij,ik->jk", weight, vec, vec) - np.eye(3) / 3.0
    eig = np.linalg.eigvalsh(tensor)
    quadrupole = float(eig[-1] - eig[0])
    return dipole, quadrupole


def angular_metrics(values: np.ndarray) -> AngularMetrics:
    x = np.clip(np.asarray(values, dtype=np.float64), 0.0, None)
    mean = float(np.nanmean(x))
    sigma = float(np.nanstd(x))
    dipole, quadrupole = angular_moments(x)
    return AngularMetrics(
        mean=mean,
        sigma_over_mean=sigma / mean if mean > 0.0 else np.nan,
        a50=angular_a50(x),
        top10=top_fraction(x, 0.10),
        gini=gini(x),
        p_above_mean=float(np.nanmean(x > mean)) if np.isfinite(mean) else np.nan,
        p_gt_010=float(np.nanmean(x > 0.10)),
        dipole=dipole,
        quadrupole=quadrupole,
    )


def load_representative_cases() -> tuple[float, list[str], list[HaloCase], dict[str, int]]:
    with h5py.File(catalog_path(SNAP, VARIANT), "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        scalar_idx = scalar_indices_for_massive(handle)
        massive_gid = np.asarray(handle["massive_gid"], dtype=np.int64)
        mu = np.asarray(handle["mu"][:], dtype=np.float64)

        mu_mean = np.nanmean(mu, axis=1, keepdims=True)
        mu_norm = np.divide(mu, mu_mean, out=np.ones_like(mu), where=mu_mean > 0.0)
        labels = np.asarray([classify_shape(profile) for profile in mu_norm])

        edges_ev = np.asarray(handle["bin_edges_eV"], dtype=np.float64)
        hard = edges_ev[:-1] >= HEI_EDGE_EV
        bin_ndot = np.asarray(handle["bin_Ndot"], dtype=np.float64)
        bin_fesc = np.clip(np.asarray(handle["bin_f_esc"], dtype=np.float64), 0.0, None)
        ndot_esc_bin = bin_ndot * bin_fesc
        ndot_esc = np.sum(ndot_esc_bin, axis=1)
        hesc = np.divide(
            np.sum(ndot_esc_bin[:, hard], axis=1),
            ndot_esc,
            out=np.full(ndot_esc.shape, np.nan, dtype=np.float64),
            where=ndot_esc > 0.0,
        )

        mstar_all = np.asarray(handle["M_stars"][scalar_idx], dtype=np.float64) * 1.0e10 / h
        fesc_all = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][scalar_idx], dtype=np.float64), 0.0, 1.0)

        cases: list[HaloCase] = []
        shape_counts: dict[str, int] = {}
        for shape in SHAPES:
            candidates = np.flatnonzero(labels == shape)
            shape_counts[shape] = int(candidates.size)
            if candidates.size == 0:
                print(f"[WARN] no {shape} profiles in snap{SNAP:03d}; skipping", flush=True)
                continue
            median_profile = np.nanmedian(mu_norm[candidates], axis=0)
            profile_distance = np.sqrt(np.nanmean((mu_norm[candidates] - median_profile) ** 2, axis=1))
            finite_fesc = np.clip(fesc_all[candidates], 1.0e-6, None)
            finite_mstar = np.clip(mstar_all[candidates], 1.0, None)
            fesc_penalty = np.abs(np.log10(np.clip(fesc_all[candidates], 1.0e-6, None)) - np.nanmedian(np.log10(finite_fesc)))
            mass_penalty = np.abs(np.log10(np.clip(mstar_all[candidates], 1.0, None)) - np.nanmedian(np.log10(finite_mstar)))
            norm_distance = np.nanmedian(profile_distance[np.isfinite(profile_distance)])
            score = profile_distance / max(norm_distance, 1.0e-6) + 0.15 * fesc_penalty + 0.10 * mass_penalty
            row = int(candidates[np.nanargmin(score)])
            gid = int(massive_gid[row])
            sidx = int(scalar_idx[row])
            mhalo = float(handle["M_200"][sidx]) * 1.0e10 / h
            mstar = float(handle["M_stars"][sidx]) * 1.0e10 / h
            ndot = float(handle["Ndot_int"][sidx])
            fesc = F_ESC_CLOUD * float(np.clip(handle["f_esc"][sidx], 0.0, 1.0))
            cases.append(
                HaloCase(
                    key=shape.lower(),
                    title=shape,
                    row=int(row),
                    gid=int(gid),
                    scalar_idx=sidx,
                    log_mhalo=float(np.log10(max(mhalo, 1.0))),
                    log_mstar=float(np.log10(max(mstar, 1.0))),
                    log_ndot=float(np.log10(max(ndot, 1.0))),
                    fesc=fesc,
                    hesc=float(hesc[row]),
                    fhi=float(np.clip(handle["f_HI"][sidx], 0.0, 1.0)),
                    fabs=float(np.clip(handle["f_abs"][sidx], 0.0, 1.0)),
                    lhat=np.asarray(handle["L_hat"][sidx], dtype=np.float64),
                )
            )
    return z, [case.title for case in cases], cases, shape_counts


def raytrace_output_path(case: HaloCase) -> Path:
    mode_tag = "" if RAYTRACE_MODE == "poly8" else f"_{RAYTRACE_MODE}"
    return raytrace.OUTPUT_DIR / f"fig14_ray{mode_tag}_s{SNAP:03d}_g{case.gid}_{VARIANT}.hdf5"


def prepare_raytrace_outputs(
    cases: list[HaloCase],
    z: float,
    *,
    run_raytrace: bool,
    rerun_raytrace: bool,
    rebuild_ics: bool,
    n_pixels: int,
    n_photons_per_star: int,
    n_photons_max: int,
) -> dict[int, Path]:
    paths: dict[int, Path] = {}
    if not run_raytrace:
        for case in cases:
            path = raytrace_output_path(case)
            if path.exists():
                paths[case.gid] = path
        return paths

    colt_exe = raytrace.choose_colt_exe()
    print(f"[INFO] using COLT for mu-shape raytrace: {colt_exe}", flush=True)
    for case in cases:
        try:
            ic_path = raytrace.ensure_ic(case, SNAP, rebuild=rebuild_ics)
            run = raytrace.write_colt_config(
                snap=SNAP,
                gid=case.gid,
                case=case,
                variant=VARIANT,
                ic_path=ic_path,
                dust_to_metal=float(raytrace.dtm_formula(z)),
                camera_mode=RAYTRACE_MODE,
                n_pixels=n_pixels,
                n_photons_per_star=n_photons_per_star,
                n_photons_max=n_photons_max,
            )
            raytrace.run_colt_job(run, colt_exe, rerun=rerun_raytrace)
            if run.output_path.exists():
                paths[case.gid] = run.output_path
        except Exception as exc:
            print(f"[WARN] raytrace failed for {case.title}:gid={case.gid}: {exc}", flush=True)
    return paths


def read_raytrace_images(cases: list[HaloCase], paths: dict[int, Path]) -> tuple[list[np.ndarray], list[float]]:
    images: list[np.ndarray] = []
    fescs: list[float] = []
    for case in cases:
        path = paths.get(case.gid)
        if path is None or not path.exists():
            images.append(np.full((NPIX, NPIX), np.nan, dtype=np.float64))
            fescs.append(np.nan)
            continue
        data = raytrace.read_camera(path, VARIANT, camera=0)
        image = np.asarray(data.images[data.camera], dtype=np.float64)
        images.append(raytrace.display_smooth(image))
        if data.fescs.size:
            fescs.append(F_ESC_CLOUD * float(data.fescs[data.camera]))
        else:
            fescs.append(np.nan)
    return images, fescs


def positive_limits(arrays: list[np.ndarray], fallback: tuple[float, float]) -> tuple[float, float]:
    vals = []
    for arr in arrays:
        flat = np.asarray(arr, dtype=np.float64).ravel()
        flat = flat[np.isfinite(flat) & (flat > 0.0)]
        if flat.size:
            vals.append(flat)
    if not vals:
        return fallback
    merged = np.concatenate(vals)
    lo, hi = np.nanpercentile(merged, [3.0, 99.7])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0.0 or lo >= hi:
        return fallback
    return float(lo), float(hi)


def plot_mu_shape_mechanism(args: argparse.Namespace) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    z, shape_names, cases, shape_counts = load_representative_cases()
    ray_paths = prepare_raytrace_outputs(
        cases,
        z,
        run_raytrace=args.run_raytrace,
        rerun_raytrace=args.rerun_raytrace,
        rebuild_ics=args.rebuild_ics,
        n_pixels=args.n_pixels,
        n_photons_per_star=args.n_photons_per_star,
        n_photons_max=args.n_photons_max,
    )
    ray_images, ray_fescs = read_raytrace_images(cases, ray_paths)
    projections = [load_gas_projection(case, SNAP) for case in cases]

    with h5py.File(catalog_path(SNAP, VARIANT), "r", rdcc_nbytes=64 * 1024 * 1024) as handle:
        angular_maps = [F_ESC_CLOUD * np.asarray(handle["map"][case.row], dtype=np.float64) for case in cases]
        mu_profiles = [np.asarray(handle["mu"][case.row], dtype=np.float64) for case in cases]

    metrics = [angular_metrics(amap) for amap in angular_maps]

    log_ngas = [np.log10(np.clip(proj.n_gas, 1.0e-12, None)) for proj in projections]
    log_nhi = [np.log10(np.clip(proj.nhi, 1.0e10, None)) for proj in projections]
    log_xhi = [np.log10(np.clip(proj.xhi, 1.0e-5, 1.0)) for proj in projections]
    log_tau = [np.log10(np.clip(proj.tau, 1.0e-6, None)) for proj in projections]

    ngas_lim = finite_percentile(log_ngas, (2.0, 98.0), (-4.0, 0.0))
    nhi_lim = finite_percentile(log_nhi, (2.0, 98.0), (16.0, 22.0))
    xhi_lim = (-4.0, 0.0)
    tau_lim = finite_percentile(log_tau, (2.0, 98.0), (-2.0, 4.0))
    tau_lim = (min(tau_lim[0], -1.5), max(tau_lim[1], 2.0))
    ray_lim = positive_limits(ray_images, (1.0e-8, 1.0))
    ray_cmap = plt.get_cmap("magma").copy()
    ray_cmap.set_bad("black")
    ray_cmap.set_under("black")

    fig, axes = plt.subplots(len(cases), 6, figsize=(12.6, 8.45))
    fig.subplots_adjust(left=0.030, right=0.994, bottom=0.145, top=0.905, wspace=0.0, hspace=0.0)
    columns = [
        r"$\log \langle n_{\rm gas}\rangle_V$",
        r"$\log N_{\rm HI}$",
        r"$\log x_{\rm HI}$",
        r"$\log \tau_{\rm LyC}$",
        r"ray-traced LyC",
        r"map",
    ]
    cbar_labels = [
        r"$\log_{10}\langle n_{\rm gas}\rangle_V\ [{\rm cm}^{-3}]$",
        r"$\log_{10}N_{\rm HI}\ [{\rm cm}^{-2}]$",
        r"$\log_{10}x_{\rm HI}$",
        r"$\log_{10}\tau_{\rm LyC}$",
        r"escaped LyC SB",
        r"$f_{\rm esc}(\Omega)$",
    ]
    for ax, title in zip(axes[0], columns):
        ax.set_title(title, pad=4)

    cmaps = ["magma", "viridis", "cividis", "inferno"]
    limits = [ngas_lim, nhi_lim, xhi_lim, tau_lim]
    images_for_cbar: list[object | None] = [None] * 6
    textbox = {"facecolor": "black", "edgecolor": "none", "alpha": 0.48, "pad": 1.0}

    for row, (shape, case, proj, amap, mu_prof, metric) in enumerate(
        zip(shape_names, cases, projections, angular_maps, mu_profiles, metrics)
    ):
        extent = (-proj.rvir_pkpc, proj.rvir_pkpc, -proj.rvir_pkpc, proj.rvir_pkpc)
        physical_maps = [log_ngas[row], log_nhi[row], log_xhi[row], log_tau[row]]
        for col, (data, cmap, lim) in enumerate(zip(physical_maps, cmaps, limits)):
            ax = axes[row, col]
            im = ax.imshow(
                data.T,
                origin="lower",
                extent=extent,
                cmap=cmap,
                vmin=lim[0],
                vmax=lim[1],
                interpolation="nearest",
                aspect="auto",
                rasterized=True,
            )
            if row == 0:
                images_for_cbar[col] = im
            ax.add_patch(Circle((0.0, 0.0), proj.rvir_pkpc, fill=False, ec="white", lw=0.62, alpha=0.75))
            if col in (1, 3):
                try:
                    ax.contour(
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        proj.tau.T,
                        levels=[1.0],
                        colors="white",
                        linewidths=0.50,
                        alpha=0.88,
                    )
                except Exception:
                    pass
            if np.any(np.isfinite(proj.source_map)) and float(np.nanmax(proj.source_map)) > 0.0:
                try:
                    ax.contour(
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        np.linspace(-proj.rvir_pkpc, proj.rvir_pkpc, NPIX),
                        proj.source_map.T,
                        levels=[0.20, 0.55],
                        colors="#66e6ff",
                        linewidths=[0.42, 0.60],
                        alpha=0.88,
                    )
                except Exception:
                    pass
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.62)

        ax0 = axes[row, 0]
        ax0.text(
            0.03,
            0.97,
            rf"{shape}"
            + "\n"
            + rf"gid={case.gid}, $\log M_{{\rm halo}}={case.log_mhalo:.2f}$"
            + "\n"
            + rf"$f_{{\rm esc}}={case.fesc:.3f}$, $A_{{50}}={metric.a50:.2f}$"
            + "\n"
            + rf"$G={metric.gini:.2f}$, $D_1={metric.dipole:.2f}$",
            transform=ax0.transAxes,
            ha="left",
            va="top",
            fontsize=6.45,
            color="white",
            bbox=textbox,
        )
        if row == 0:
            axes[row, 1].text(
                0.04,
                0.06,
                "cyan: LyC sources",
                transform=axes[row, 1].transAxes,
                ha="left",
                va="bottom",
                fontsize=6.0,
                color="#66e6ff",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.35, "pad": 0.8},
            )

        ax = axes[row, 4]
        extent = (-proj.rvir_pkpc, proj.rvir_pkpc, -proj.rvir_pkpc, proj.rvir_pkpc)
        ray_image = np.asarray(ray_images[row], dtype=np.float64)
        ray_image = np.where(np.isfinite(ray_image) & (ray_image > 0.0), ray_image, np.nan)
        im = ax.imshow(
            ray_image.T,
            origin="lower",
            extent=extent,
            cmap=ray_cmap,
            norm=mcolors.LogNorm(vmin=ray_lim[0], vmax=ray_lim[1]),
            interpolation="nearest",
            aspect="auto",
            rasterized=True,
        )
        if row == 0:
            images_for_cbar[4] = im
        ax.add_patch(Circle((0.0, 0.0), proj.rvir_pkpc, fill=False, ec="white", lw=0.62, alpha=0.75))
        if np.isfinite(ray_fescs[row]):
            ax.text(
                0.96,
                0.06,
                rf"$f_{{\rm esc}}={ray_fescs[row]:.3f}$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=5.9,
                color="white",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.42, "pad": 0.8},
            )
        elif ray_paths:
            ax.text(
                0.50,
                0.50,
                "no raytrace",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=6.3,
                color="white",
                bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.42, "pad": 0.8},
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.62)

        ax = axes[row, 5]
        sky = healpix_ring_raster(amap)
        im = ax.imshow(
            sky,
            origin="upper",
            cmap="plasma",
            vmin=0.0,
            vmax=F_ESC_CLOUD,
            interpolation="nearest",
            aspect="auto",
            rasterized=True,
        )
        if row == 0:
            images_for_cbar[5] = im
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.62)

        inset = ax.inset_axes([0.47, 0.10, 0.49, 0.37])
        mu_prof = np.asarray(mu_prof, dtype=np.float64)
        mu_x = np.linspace(0.0, 1.0, mu_prof.size)
        mu_mean = float(np.nanmean(mu_prof))
        mu_ratio = np.divide(mu_prof, mu_mean, out=np.full_like(mu_prof, np.nan), where=mu_mean > 0.0)
        good = np.isfinite(mu_ratio)
        if np.any(good):
            inset.plot(mu_x[good], mu_ratio[good], color="black", lw=0.9)
        inset.axhline(1.0, color="0.55", lw=0.45, ls="--")
        inset.set_xlim(0.0, 1.0)
        ymax = 1.45
        if np.any(good):
            ymax = min(max(1.25, float(np.nanpercentile(mu_ratio[good], 98.0)) * 1.08), 2.2)
        inset.set_ylim(0.75, ymax)
        inset.patch.set_facecolor("white")
        inset.patch.set_alpha(0.78)
        inset.tick_params(colors="black", labelsize=5.0, direction="in", length=2)
        for spine in inset.spines.values():
            spine.set_color("black")
            spine.set_linewidth(0.42)
        inset.set_xlabel(r"$\mu$", color="black", fontsize=5.5, labelpad=-1)
        inset.set_ylabel(r"$f/\langle f\rangle$", color="black", fontsize=5.2, labelpad=-2)

    fig.suptitle(
        rf"Gas and escape-channel structure of mu-profile representative halos, $z={z:.2f}$",
        y=0.985,
        fontsize=10.0,
    )
    for col, (im, label) in enumerate(zip(images_for_cbar, cbar_labels)):
        if im is None:
            continue
        cbar = fig.colorbar(
            im,
            ax=axes[:, col],
            orientation="horizontal",
            fraction=0.036,
            pad=0.048,
            aspect=32,
        )
        cbar.set_label(label, labelpad=1.1, fontsize=6.6)
        cbar.ax.tick_params(labelsize=5.9, direction="in", pad=1.0)

    out = OUT_DIR / "mu_shape_representative_mechanism.png"
    pdf = out.with_suffix(".pdf")
    fig.savefig(out)
    fig.savefig(pdf)
    plt.close(fig)

    text_fig = ROOT / "text" / "fig"
    text_fig.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out, text_fig / out.name)
    shutil.copy2(pdf, text_fig / pdf.name)

    summary_lines = [
        "Mu-profile representative gas/escape mechanism figure",
        f"snap {SNAP:03d}",
        f"z {z:.8f}",
        f"fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"raytrace_mode {RAYTRACE_MODE}",
        "shape_counts " + " ".join(f"{key}:{shape_counts.get(key, 0)}" for key in SHAPES),
        "shape gid logMhalo logMstar logNdot fesc ray_fesc Hesc f_HI f_dust gas_cells gas_cells_in_Rvir source_count tau_lt1_area A50 top10 Gini sigma_over_mean P_gt_mean P_gt_0p10 dipole quadrupole raytrace_path",
    ]
    for shape, case, proj, metric, rfesc in zip(shape_names, cases, projections, metrics, ray_fescs):
        rpath = ray_paths.get(case.gid)
        summary_lines.append(
            f"{shape} {case.gid:d} {case.log_mhalo:.5f} {case.log_mstar:.5f} {case.log_ndot:.5f} "
            f"{case.fesc:.6f} {rfesc:.6f} {case.hesc:.6f} {case.fhi:.6f} {case.fabs:.6f} "
            f"{proj.n_cells:d} {proj.n_kept:d} {proj.n_sources:d} {proj.tau_lt1_area:.6f} "
            f"{metric.a50:.6f} {metric.top10:.6f} {metric.gini:.6f} {metric.sigma_over_mean:.6f} "
            f"{metric.p_above_mean:.6f} {metric.p_gt_010:.6f} {metric.dipole:.6f} {metric.quadrupole:.6f} "
            f"{rpath if rpath is not None else 'missing'}"
        )
    summary = OUT_DIR / "mu_shape_representative_mechanism_summary.txt"
    summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    shutil.copy2(summary, text_fig / summary.name)
    print(f"[write] {out}", flush=True)
    print(f"[write] {pdf}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snap", type=int, default=SNAP, help="snapshot to use for mu-shape representatives")
    parser.add_argument("--run-raytrace", action="store_true", help="run COLT lhat camera outputs before plotting")
    parser.add_argument("--rerun-raytrace", action="store_true", help="rerun COLT even if raytrace outputs exist")
    parser.add_argument("--rebuild-ics", action="store_true", help="rebuild COLT IC files")
    parser.add_argument("--n-pixels", type=int, default=160)
    parser.add_argument("--n-photons-per-star", type=int, default=500)
    parser.add_argument("--n-photons-max", type=int, default=3_000_000)
    return parser.parse_args()


def main() -> None:
    global SNAP
    args = parse_args()
    SNAP = int(args.snap)
    plot_mu_shape_mechanism(args)


if __name__ == "__main__":
    main()
