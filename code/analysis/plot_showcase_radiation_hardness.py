#!/usr/bin/env python3
"""Preview UV intensity and spectral hardness in the paper's fixed slab."""

from __future__ import annotations

import argparse
import json

from plot_showcase_replacement_candidates import (
    CACHE_DIR, DEFAULT_SNAPS, HUBBLE, OUT_DIR, REN_INDEX, SMOOTH_CMPC,
    TEXT_STROKE, load_slab, setup_style, style_colorbar,
)
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import spearmanr


def project_uv(energies: np.ndarray, weights: np.ndarray, sigma: float):
    """Return relative UV energy and its 54.42--100 eV energy fraction."""
    if energies.ndim != 4 or energies.shape[-1] != 6:
        raise ValueError("Expected six energy groups in the last dimension")
    if weights.shape != (energies.shape[2],) or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid line-of-sight overlap weights")
    if not np.isfinite(energies).all() or np.any(energies < 0):
        raise ValueError("Radiation energies must be finite and nonnegative")
    uv = np.sum(energies[..., :3], axis=-1)
    # Smooth the projected energy sums before division, not local fractions.
    projected_uv = gaussian_filter(np.sum(uv * weights, axis=2), sigma, mode="wrap")
    projected_hard = gaussian_filter(
        np.sum(energies[..., 2] * weights, axis=2), sigma, mode="wrap"
    )
    if np.any(projected_uv <= 0):
        raise ValueError("The UV denominator is zero in at least one pixel")
    hardness = projected_hard / projected_uv
    if np.any((hardness < 0) | (hardness > 1 + 1e-12)):
        raise ValueError("Energy fractions must lie between zero and one")
    return projected_uv / projected_uv.mean(), hardness


def project_gas(density: np.ndarray, weights: np.ndarray, sigma: float):
    """Gas surface density relative to this slab's mean, at the radiation scale."""
    if density.ndim != 3 or weights.shape != (density.shape[2],):
        raise ValueError("Density and overlap weights have incompatible shapes")
    if not np.isfinite(density).all() or np.any(density < 0):
        raise ValueError("Gas density must be finite and nonnegative")
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid line-of-sight overlap weights")
    projected = gaussian_filter(np.sum(density * weights, axis=2), sigma, mode="wrap")
    if projected.mean() <= 0:
        raise ValueError("The gas surface-density mean must be positive")
    return projected / projected.mean()


def make_maps(snap: int, geometry: dict, gas_contours: bool = False) -> dict:
    energies, weights, header = load_slab("IonEnergies", REN_INDEX[snap], geometry)
    scalar, scalar_weights, scalar_header = load_slab("IonEnergy", REN_INDEX[snap], geometry)
    np.testing.assert_allclose(weights, scalar_weights)
    np.testing.assert_allclose(header["Redshift"], scalar_header["Redshift"], atol=1e-8)
    np.testing.assert_allclose(energies[..., :3].sum(axis=-1), scalar, rtol=1e-5, atol=0)
    sigma = SMOOTH_CMPC / (geometry["boxsize"] / 1000 / HUBBLE / energies.shape[0])
    radiation, hardness = project_uv(energies, weights, sigma)
    result = {"snap": snap, "z": float(header["Redshift"]),
              "radiation": radiation, "hardness": hardness}
    if gas_contours:
        density, gas_weights, gas_header = load_slab("Density", REN_INDEX[snap], geometry)
        np.testing.assert_allclose(weights, gas_weights)
        np.testing.assert_allclose(header["Redshift"], gas_header["Redshift"], atol=1e-8)
        if density.shape != energies.shape[:3]:
            raise ValueError("Gas and radiation grids must have identical spatial shapes")
        result["gas"] = project_gas(density, weights, sigma)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gas-contours", action="store_true",
                        help="Overlay projected gas density on the hardness row")
    args = parser.parse_args()
    with np.load(CACHE_DIR / "showcase_slab_snap097_dtm.npz") as cache:
        geometry = {k: cache[k].item() for k in ("boxsize", "z0", "depth", "axis")}
    if geometry["axis"] != 2:
        raise ValueError("This preview expects the paper's z-axis slab")
    maps = []
    for snap in DEFAULT_SNAPS:
        maps.append(make_maps(snap, geometry, gas_contours=args.gas_contours))
        print(f"[read] snap{snap:03d}, z={maps[-1]['z']:.5f}", flush=True)

    setup_style()
    fig = plt.figure(figsize=(11.19, 3.70))
    left, right, top = 0.012, 0.914, 0.978
    panel_w = (right - left) / len(maps)
    panel_h = panel_w * fig.get_figwidth() / fig.get_figheight()
    box_cmpc = geometry["boxsize"] / 1000 / HUBBLE
    rows = (
        ("radiation", "cividis", LogNorm(0.03, 3),
         r"$u_{\rm UV}\, /\, \langle u_{\rm UV}\rangle_{\rm slab}$"),
        ("hardness", "magma", LogNorm(1e-5, 0.1),
         r"$u_{54.42-100\,\mathrm{eV}}\, /\, u_{13.6-100\,\mathrm{eV}}$"),
    )
    stats = {
        "geometry": geometry,
        "grid": 320,
        "sigma_cmpc": SMOOTH_CMPC,
        "energy_bins_eV": [13.6, 24.59, 54.42, 100, 200, 500, 2000],
        "radiation_definition": "Energy in the first three groups, divided by its slab mean",
        "hardness_definition": "Projected and smoothed 54.42--100 eV energy divided by 13.6--100 eV energy; not a photon-number or AGN fraction",
        "projection": "Same 20 cMpc slab; partial-voxel overlap; periodic Gaussian smoothing before division",
        "energy_consistency": "First three IonEnergies groups reproduce scalar IonEnergy to rtol=1e-5 at every selected voxel",
        "energy_bin_source": "https://arxiv.org/html/2605.15310v1#S3.T1",
        "snapshots": [],
    }
    gas_levels = (1.1, 1.3)
    gas_styles = ("dashed", "solid")
    if args.gas_contours:
        stats["gas_definition"] = "Projected gas mass density, with the same overlap weights and Gaussian kernel, divided by its own slab mean"
        stats["gas_contour_levels"] = list(gas_levels)
        stats["gas_field_documentation"] = "https://www.thesan-project.com/thesan/cartesian.html"
    for i, (key, cmap, norm, label) in enumerate(rows):
        for j, item in enumerate(maps):
            ax = fig.add_axes([left + j * panel_w, top - (i + 1) * panel_h, panel_w, panel_h])
            im = ax.imshow(item[key].T, origin="lower", cmap=cmap, norm=norm,
                           interpolation="nearest", rasterized=True,
                           extent=(0, box_cmpc, 0, box_cmpc))
            ax.set_xticks([])
            ax.set_yticks([])
            if key == "hardness" and args.gas_contours:
                n = item["gas"].shape[0]
                centers = (np.arange(n) + 0.5) * box_cmpc / n
                contours = ax.contour(centers, centers, item["gas"].T,
                                      levels=gas_levels, colors="white",
                                      linewidths=0.48, linestyles=gas_styles, alpha=0.85)
                effects = [pe.Stroke(linewidth=0.9, foreground="0.15", alpha=0.55), pe.Normal()]
                if hasattr(contours, "set_path_effects"):
                    contours.set_path_effects(effects)
                else:
                    for collection in contours.collections:
                        collection.set_path_effects(effects)
                if j == 0:
                    handles = [Line2D([], [], color="white", lw=0.85, ls=ls)
                               for ls in gas_styles]
                    legend = ax.legend(handles, [f"{level:g}" for level in gas_levels],
                                       title=r"$\Sigma_{\rm gas}\, /\,\langle\Sigma_{\rm gas}\rangle_{\rm slab}$",
                                       loc="lower left", ncol=2, fontsize=10.0,
                                       title_fontsize=11.0, handlelength=1.4,
                                       handletextpad=0.35, columnspacing=0.7,
                                       borderpad=0.35, labelspacing=0.2,
                                       facecolor="0.12", edgecolor="none", framealpha=0.75)
                    for text in (*legend.get_texts(), legend.get_title()):
                        text.set_color("white")
            if i == 0:
                ax.text(0.5, 0.985, f"z = {item['z']:.2f}", transform=ax.transAxes,
                        ha="center", va="top", fontsize=17, color="white",
                        fontfamily="DejaVu Sans", fontweight="bold", path_effects=TEXT_STROKE)
            if i == 0 and j == 0:
                ax.plot([30, 130], [22, 22], color="white", lw=2)
                ax.text(30, 30, "100 cMpc", color="white", fontsize=10.7,
                        path_effects=TEXT_STROKE)
        cax = fig.add_axes([right, top - (i + 1) * panel_h, 0.009, panel_h])
        style_colorbar(fig.colorbar(im, cax=cax, extend="both"), norm, label)
        stats[f"{key}_limits"] = [float(norm.vmin), float(norm.vmax)]

    for item in maps:
        item_stats = {
            "snap": item["snap"], "z": item["z"],
            "radiation_p16_p50_p84": np.percentile(item["radiation"], [16, 50, 84]).tolist(),
            "hardness_p16_p50_p84": np.percentile(item["hardness"], [16, 50, 84]).tolist(),
            "hardness_vs_radiation_spearman": float(spearmanr(
                item["radiation"].ravel(), item["hardness"].ravel()).statistic),
        }
        if args.gas_contours:
            item_stats["gas_p16_p50_p84"] = np.percentile(item["gas"], [16, 50, 84]).tolist()
            item_stats["gas_area_above_contours"] = [float(np.mean(item["gas"] > x)) for x in gas_levels]
            item_stats["hardness_vs_gas_spearman"] = float(spearmanr(
                item["gas"].ravel(), item["hardness"].ravel()).statistic)
        stats["snapshots"].append(item_stats)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_gas" if args.gas_contours else ""
    stem = OUT_DIR / f"fig00_showcase_radiation_hardness{suffix}"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    stem.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    print(f"[saved] {stem}.pdf (preview only; manuscript unchanged)", flush=True)


if __name__ == "__main__":
    main()
