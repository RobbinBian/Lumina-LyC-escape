#!/usr/bin/env python3
"""
Visualize angular escape-channel morphology directly.

For a fixed halo-mass bin, galaxies are split into narrow/middle/broad
dust-free A50 terciles.  Instead of using A50 itself as the plotting axis,
we show the median cumulative escaped-flux profile after sorting sky pixels
from brightest to faintest.  A steep curve means most escaping LyC comes
through a small solid angle; a curve close to the diagonal is broad.
"""

from __future__ import annotations

import os
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE_PATH = ROOT / "figures" / "geometry_effects" / "geometry_metrics_no086_v1.npz"
OUT_DIR = ROOT / "figures" / "geometry_story"
os.makedirs(OUT_DIR, exist_ok=True)

FIG_PATH = OUT_DIR / "escape_channel_profiles.png"
SUMMARY_PATH = OUT_DIR / "escape_channel_profiles_summary.txt"

SNAPS = [80, 121]
MASS_BIN = (11.5, 12.0)
MASS_LABEL = r"$11.5\leq\log M_{\rm halo}<12.0$"
MAX_PER_GROUP = 1600
RNG_SEED = 731

GROUPS = [
    ("narrow", "#7c2d12"),
    ("middle", "#64748b"),
    ("broad", "#2563eb"),
]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10.0,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
        }
    )


def catalog_path(snap: int, variant: str) -> Path:
    return CAT_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def sorted_cdf(maps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    values = np.clip(maps.astype(np.float64), 0.0, None)
    values.sort(axis=1)
    values = values[:, ::-1]
    total = values.sum(axis=1)
    valid = total > 0
    values = values[valid]
    total = total[valid]
    cdf = np.cumsum(values, axis=1) / total[:, None]
    sky = np.arange(1, cdf.shape[1] + 1, dtype=float) / cdf.shape[1]
    p16, med, p84 = np.nanpercentile(cdf, [16, 50, 84], axis=0)
    return sky, p16, med, p84


def median_half_flux_area(maps: np.ndarray) -> float:
    values = np.clip(maps.astype(np.float64), 0.0, None)
    values.sort(axis=1)
    values = values[:, ::-1]
    total = values.sum(axis=1)
    valid = total > 0
    values = values[valid]
    total = total[valid]
    cdf = np.cumsum(values, axis=1)
    hit = cdf >= 0.5 * total[:, None]
    idx = np.argmax(hit, axis=1) + 1
    return float(np.nanmedian(idx / values.shape[1]))


def group_indices(a50: np.ndarray) -> dict[str, np.ndarray]:
    q1, q2 = np.nanpercentile(a50, [33.333, 66.667])
    return {
        "narrow": np.where(a50 <= q1)[0],
        "middle": np.where((a50 > q1) & (a50 < q2))[0],
        "broad": np.where(a50 >= q2)[0],
    }


def load_snapshot_selection(data: np.lib.npyio.NpzFile, snap: int) -> dict[str, np.ndarray | float]:
    prefix = f"snap{snap:03d}_"
    mhalo = data[prefix + "log_mhalo"]
    sel = (mhalo >= MASS_BIN[0]) & (mhalo < MASS_BIN[1])
    return {
        "z": float(data[prefix + "z"]),
        "gid": data[prefix + "gid"][sel],
        "a50": data[prefix + "a50_df"][sel],
        "fesc_df": data[prefix + "fesc_df"][sel],
        "fesc_dtm": data[prefix + "fesc_dtm"][sel],
        "dust_supp": data[prefix + "dust_supp"][sel],
    }


def map_indices_for_gids(handle: h5py.File, gids: np.ndarray) -> np.ndarray:
    massive_gid = handle["massive_gid"][:].astype(np.int64)
    order = np.argsort(massive_gid)
    sorted_gid = massive_gid[order]
    pos = np.searchsorted(sorted_gid, gids)
    ok = (pos < sorted_gid.size) & (sorted_gid[pos] == gids)
    if not np.all(ok):
        missing = int(np.count_nonzero(~ok))
        raise RuntimeError(f"{missing} selected gids were not found in massive_gid")
    return order[pos]


def read_group_maps(snap: int, variant: str, gids: np.ndarray) -> np.ndarray:
    with h5py.File(catalog_path(snap, variant), "r", rdcc_nbytes=64 * 1024 * 1024) as handle:
        idx = np.sort(map_indices_for_gids(handle, gids))
        return handle["map"][idx].astype(np.float32)


def choose_sample(indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    if indices.size <= MAX_PER_GROUP:
        return indices
    return np.sort(rng.choice(indices, size=MAX_PER_GROUP, replace=False))


def plot_profiles() -> None:
    setup_style()
    rng = np.random.default_rng(RNG_SEED)
    data = np.load(CACHE_PATH)
    selections = [load_snapshot_selection(data, snap) for snap in SNAPS]

    fig, axes = plt.subplots(2, len(SNAPS), figsize=(11.2, 6.2), sharex=True, sharey=True, constrained_layout=True)
    lines = [
        "Escape-channel profile summary",
        "=" * 36,
        f"Mass bin: {MASS_BIN[0]:.1f} <= logMhalo < {MASS_BIN[1]:.1f}",
        "Groups are A50 terciles within the same snapshot and mass bin.",
        "",
        "snap z variant group N median_input_A50 median_profile_A50 median_fesc_dustfree median_dust_supp",
    ]

    for col, (snap, sel) in enumerate(zip(SNAPS, selections)):
        z = float(sel["z"])
        groups = group_indices(sel["a50"])
        selected_gids: dict[str, np.ndarray] = {}
        for group_name, _color in GROUPS:
            picked = choose_sample(groups[group_name], rng)
            selected_gids[group_name] = sel["gid"][picked]

        maps_by_variant: dict[str, dict[str, np.ndarray]] = {"dustfree": {}, "dtm": {}}
        for variant in maps_by_variant:
            for group_name, _color in GROUPS:
                maps_by_variant[variant][group_name] = read_group_maps(snap, variant, selected_gids[group_name])

        for row, variant in enumerate(["dustfree", "dtm"]):
            ax = axes[row, col]
            for group_name, color in GROUPS:
                maps = maps_by_variant[variant][group_name]
                sky, p16, med, p84 = sorted_cdf(maps)
                profile_a50 = median_half_flux_area(maps)
                ax.plot(sky, med, color=color, lw=2.0, label=group_name)
                ax.fill_between(sky, p16, p84, color=color, alpha=0.08, lw=0)

                group_all = groups[group_name]
                lines.append(
                    f"{snap:03d} {z:5.2f} {variant:8s} {group_name:>6s} {selected_gids[group_name].size:5d} "
                    f"{np.nanmedian(sel['a50'][group_all]):7.3f} {profile_a50:7.3f} "
                    f"{np.nanmedian(sel['fesc_df'][group_all]):9.4f} "
                    f"{np.nanmedian(sel['dust_supp'][group_all]):8.3f}"
                )

            ax.plot([0, 1], [0, 1], color="0.55", lw=0.8, ls=":", label="uniform" if row == 0 and col == 0 else None)
            ax.axhline(0.5, color="0.4", lw=0.8, ls="--")
            if row == 0:
                ax.set_title(rf"$z={z:.1f}$")
            if col == 0:
                ax.set_ylabel(("dustfree" if variant == "dustfree" else "DTM") + "\n" + "cumulative escaped flux")
            if row == 1:
                ax.set_xlabel("sky fraction, sorted bright to faint")
            ax.set_xlim(0.0, 0.55)
            ax.set_ylim(0.0, 0.78)
            ax.tick_params(which="both", direction="in", top=True, right=True)

    axes[0, -1].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Angular escape-channel morphology in {MASS_LABEL} haloes", y=1.03, fontsize=13)
    fig.savefig(FIG_PATH, bbox_inches="tight")
    plt.close(fig)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
    print(f"[write] {FIG_PATH}", flush=True)
    print(f"[write] {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    plot_profiles()
