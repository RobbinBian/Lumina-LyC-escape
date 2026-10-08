#!/usr/bin/env python3
"""Preview radiation and temperature rows without replacing the paper figure."""

from __future__ import annotations

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.ndimage import gaussian_filter

from plot_showcase_slab_multiz import (
    CACHE_DIR, DEFAULT_SNAPS, HUBBLE, OUT_DIR, TEXT_STROKE,
    percentile_limits, setup_style, style_colorbar,
)

from showcase_radiation import (
    REN_BASE, REN_INDEX, SMOOTH_CMPC, load_slab, relative_energy_map, slab_weights,
)


def make_maps(snap: int, geometry: dict) -> dict:
    index = REN_INDEX[snap]
    energy, weights, header = load_slab("IonEnergy", index, geometry)
    temp, _, temp_header = load_slab("TemperatureVolumeWeighted", index, geometry)
    volume, _, vol_header = load_slab("Volume", index, geometry)
    z = float(header["Redshift"])
    for other in (temp_header, vol_header):
        np.testing.assert_allclose(float(other["Redshift"]), z, atol=1e-8)
    if np.any(energy < 0) or np.any(temp <= 0) or np.any(volume <= 0):
        raise ValueError(f"Invalid field values at snap {snap}")
    n = energy.shape[0]
    sigma = SMOOTH_CMPC / (geometry["boxsize"] / 1000.0 / HUBBLE / n)
    smooth = lambda a: gaussian_filter(a, sigma, mode="wrap")
    # IonEnergy is energy per voxel, not a photoionization rate. The constant
    # voxel volume and energy-unit conversion cancel in this relative field.
    relative_energy = relative_energy_map(energy, weights, sigma)
    temperature = smooth(np.sum(temp * volume * weights, axis=2)) / smooth(
        np.sum(volume * weights, axis=2)
    )
    return {"snap": snap, "z": z, "radiation": relative_energy, "temperature": temperature}


def main() -> None:
    with np.load(CACHE_DIR / "showcase_slab_snap097_dtm.npz") as cache:
        geometry = {k: cache[k].item() for k in ("boxsize", "z0", "depth", "axis")}
    if geometry["axis"] != 2:
        raise ValueError("This preview expects the paper's z-axis slab")
    maps = []
    for snap in DEFAULT_SNAPS:
        maps.append(make_maps(snap, geometry))
        print(f"[read] snap{snap:03d}, z={maps[-1]['z']:.5f}", flush=True)

    setup_style()
    fig = plt.figure(figsize=(11.19, 3.70))
    left, right, top = 0.012, 0.914, 0.978
    panel_w = (right - left) / len(maps)
    panel_h = panel_w * fig.get_figwidth() / fig.get_figheight()
    rows = (
        ("radiation", "cividis", r"$u_{\rm ion}/\langle u_{\rm ion}\rangle_{\rm slab}$"),
        ("temperature", "inferno", r"$\langle T\rangle_V\ [{\rm K}]$"),
    )
    stats = {
        "geometry": geometry,
        "grid": 320,
        "sigma_cmpc": SMOOTH_CMPC,
        "radiation_definition": "Slab-projected IonEnergy divided by its own slab mean; not Gamma_HI",
        "temperature_definition": "TemperatureVolumeWeighted, weighted by deposited Volume and partial-slab overlap",
        "field_documentation": "https://www.thesan-project.com/thesan/cartesian.html",
        "snapshots": [],
    }
    for i, (key, cmap, label) in enumerate(rows):
        norm = LogNorm(*percentile_limits([m[key] for m in maps], positive=True, pct=(1, 99)))
        for j, item in enumerate(maps):
            ax = fig.add_axes([left + j * panel_w, top - (i + 1) * panel_h, panel_w, panel_h])
            im = ax.imshow(item[key].T, origin="lower", cmap=cmap, norm=norm,
                           interpolation="nearest", rasterized=True, extent=(0, 500, 0, 500))
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.text(0.5, 0.985, f"z = {item['z']:.2f}", transform=ax.transAxes,
                        ha="center", va="top", fontsize=17, color="white",
                        fontfamily="DejaVu Sans", fontweight="bold", path_effects=TEXT_STROKE)
            if i == 0 and j == 0:
                ax.plot([30, 130], [22, 22], color="white", lw=2)
                ax.text(30, 30, "100 cMpc", color="white", fontsize=10.7,
                        path_effects=TEXT_STROKE)
        cax = fig.add_axes([right, top - (i + 1) * panel_h, 0.009, panel_h])
        style_colorbar(fig.colorbar(im, cax=cax), norm, label)
        stats[f"{key}_limits"] = [float(norm.vmin), float(norm.vmax)]

    for item in maps:
        stats["snapshots"].append({
            "snap": item["snap"], "z": item["z"],
            "radiation_p16_p50_p84": np.percentile(item["radiation"], [16, 50, 84]).tolist(),
            "temperature_p16_p50_p84_K": np.percentile(item["temperature"], [16, 50, 84]).tolist(),
        })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "fig00_showcase_replacement_candidates"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.035)
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)
    stem.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2), flush=True)
    print(f"[saved] {stem}.pdf (preview only; manuscript unchanged)", flush=True)


if __name__ == "__main__":
    main()
