#!/usr/bin/env python3
"""
Catalog-only Yeh Fig. 9 analogue with a normalized fesc colour bar.

The original exploratory version used the stellar half-mass radius from the FOF
catalog for one row, which makes the plot expensive and fragile for the largest
Lumina snapshots.  This version uses only fields present in the LyC catalog:
SFR_200, M_gas, R_200, M_200, and f_esc.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


ROOT = Path(__file__).resolve().parents[2]
CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "final_lumina_science"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "effective_sfr_surface_density_catalog"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OUT_FIG = OUT_DIR / "effective_sfr_surface_density_catalog_normalized.png"
OUT_TXT = OUT_DIR / "effective_sfr_surface_density_catalog_summary.txt"
CACHE = CACHE_DIR / "effective_sfr_surface_density_catalog_stats_no086_v1.npz"

F_ESC_CLOUD = 0.18
SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 121]
X_RANGE = (8.0, 12.8)
X_EDGES = np.linspace(*X_RANGE, 58)
X_CENTERS = 0.5 * (X_EDGES[:-1] + X_EDGES[1:])

ROWS = [
    {
        "key": "sfr",
        "label": r"$\log {\rm SFR}_{200}$ [$M_\odot\,{\rm yr}^{-1}$]",
        "edges": np.linspace(-4.0, 3.0, 71),
    },
    {
        "key": "halo_sigma_sfr",
        "label": r"$\log ({\rm SFR}_{200}/\pi R_{200}^2)$ [$M_\odot\,{\rm yr}^{-1}\,{\rm kpc}^{-2}$]",
        "edges": np.linspace(-7.5, 0.5, 81),
    },
    {
        "key": "effective_sfr_surface_density",
        "label": r"$\log ({\rm SFR}_{200}/M_{\rm gas}/R_{200}^2)$ [$\mathrm{yr}^{-1}\,\mathrm{kpc}^{-2}$]",
        "edges": np.linspace(-16.0, -8.0, 81),
    },
]

CMAP = plt.cm.plasma
NORM = Normalize(vmin=0.0, vmax=1.0)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.8,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 260,
        }
    )


def catalog_path(snap: int) -> Path:
    return CAT_DIR / f"ion_{snap:03d}_dtm.hdf5"


def hist_quantiles(y_centers: np.ndarray, hist: np.ndarray, quantiles=(0.16, 0.50, 0.84)) -> np.ndarray:
    out = np.full((hist.shape[0], len(quantiles)), np.nan)
    for i, weights in enumerate(hist):
        ok = np.isfinite(weights) & (weights > 0)
        if np.count_nonzero(ok) == 0:
            continue
        y = y_centers[ok]
        w = weights[ok]
        cdf = np.cumsum(w) / np.sum(w)
        out[i] = np.interp(quantiles, cdf, y)
    return out


def compute_cache() -> None:
    payload: dict[str, np.ndarray | float | int] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "x_edges": X_EDGES,
        "x_centers": X_CENTERS,
    }
    for row in ROWS:
        payload[f"{row['key']}_edges"] = row["edges"]
        payload[f"{row['key']}_centers"] = 0.5 * (row["edges"][:-1] + row["edges"][1:])

    for snap in SNAPS:
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue

        print(f"[read] snap{snap:03d}: {path.name}", flush=True)
        with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            unit_mass = 1.0e10 / h
            n_total = min(len(handle["M_200"]), len(handle["f_esc"]))

            count = {row["key"]: np.zeros((len(X_CENTERS), len(row["edges"]) - 1), dtype=np.float64) for row in ROWS}
            weighted = {row["key"]: np.zeros_like(count[row["key"]]) for row in ROWS}

            step = 900_000
            for start in range(0, n_total, step):
                stop = min(start + step, n_total)
                if start and start % (step * 10) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                m200 = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * unit_mass
                sfr = np.asarray(handle["SFR_200"][start:stop], dtype=np.float64)
                mgas = np.asarray(handle["M_gas"][start:stop], dtype=np.float64) * unit_mass
                r200 = np.asarray(handle["R_200"][start:stop], dtype=np.float64) / h / (1.0 + z)
                fesc_norm = np.asarray(handle["f_esc"][start:stop], dtype=np.float64)

                base = (m200 > 0) & (sfr > 0) & (r200 > 0) & np.isfinite(fesc_norm)
                if np.count_nonzero(base) == 0:
                    continue

                logm = np.log10(m200[base])
                colour_weight = np.clip(fesc_norm[base], 0.0, 1.0)

                row_values = {
                    "sfr": np.log10(np.clip(sfr[base], 10 ** ROWS[0]["edges"][0], 10 ** ROWS[0]["edges"][-1])),
                    "halo_sigma_sfr": np.log10(
                        np.clip(
                            sfr[base] / (np.pi * r200[base] ** 2),
                            10 ** ROWS[1]["edges"][0],
                            10 ** ROWS[1]["edges"][-1],
                        )
                    ),
                }

                gas_ok = mgas[base] > 0
                eff = np.full(np.count_nonzero(base), np.nan)
                eff[gas_ok] = sfr[base][gas_ok] / mgas[base][gas_ok] / r200[base][gas_ok] ** 2
                row_values["effective_sfr_surface_density"] = np.log10(
                    np.clip(eff, 10 ** ROWS[2]["edges"][0], 10 ** ROWS[2]["edges"][-1])
                )

                for row in ROWS:
                    key = row["key"]
                    y = row_values[key]
                    valid = np.isfinite(logm) & np.isfinite(y)
                    if np.count_nonzero(valid) == 0:
                        continue
                    count[key] += np.histogram2d(logm[valid], y[valid], bins=[X_EDGES, row["edges"]])[0]
                    weighted[key] += np.histogram2d(
                        logm[valid],
                        y[valid],
                        bins=[X_EDGES, row["edges"]],
                        weights=colour_weight[valid],
                    )[0]

        prefix = f"snap{snap:03d}"
        payload[f"{prefix}_z"] = z
        for row in ROWS:
            key = row["key"]
            payload[f"{prefix}_{key}_count"] = count[key]
            payload[f"{prefix}_{key}_weighted_fesc_norm"] = weighted[key]

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)


def load_stats() -> np.lib.npyio.NpzFile:
    if not CACHE.exists():
        compute_cache()
    stats = np.load(CACHE)
    cached_snaps = tuple(np.asarray(stats["snaps"], dtype=int)) if "snaps" in stats.files else ()
    if cached_snaps != tuple(SNAPS):
        stats.close()
        compute_cache()
        stats = np.load(CACHE)
    return stats


def draw_panel(ax, count: np.ndarray, weighted: np.ndarray, y_edges: np.ndarray, y_centers: np.ndarray, legend=False) -> None:
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_fesc = weighted / count
    rgba = CMAP(NORM(np.nan_to_num(mean_fesc.T, nan=0.0)))
    if np.nanmax(count) > 0:
        alpha = np.sqrt(count.T / np.nanmax(count))
    else:
        alpha = np.zeros_like(count.T)
    rgba[..., 3] = np.where(count.T > 0, np.clip(alpha, 0.0, 1.0), 0.0)
    ax.imshow(rgba, origin="lower", aspect="auto", interpolation="nearest", extent=[*X_RANGE, y_edges[0], y_edges[-1]])

    q = hist_quantiles(y_centers, count)
    n = np.sum(count, axis=1)
    ok = (n >= 50) & np.isfinite(q[:, 1])
    ax.plot(X_CENTERS[ok], q[ok, 1], color="k", lw=1.15)
    ax.plot(X_CENTERS[ok], q[ok, 0], color="k", lw=0.75, ls="--")
    ax.plot(X_CENTERS[ok], q[ok, 2], color="k", lw=0.75, ls="--")
    if legend:
        ax.legend(
            handles=[
                plt.Line2D([], [], color="k", lw=1.15, label="median"),
                plt.Line2D([], [], color="k", lw=0.75, ls="--", label="16-84%"),
            ],
            loc="lower left",
            handlelength=1.5,
        )


def plot() -> None:
    setup_style()
    stats = load_stats()
    snaps = [int(s) for s in stats["snaps"] if f"snap{int(s):03d}_z" in stats.files]
    snaps = sorted(snaps, key=lambda s: float(stats[f"snap{s:03d}_z"]), reverse=True)

    fig, axes = plt.subplots(len(ROWS), len(snaps), figsize=(2.05 * len(snaps), 6.2), sharex=True, constrained_layout=True)
    if len(snaps) == 1:
        axes = axes[:, None]

    for col, snap in enumerate(snaps):
        prefix = f"snap{snap:03d}"
        z = float(stats[f"{prefix}_z"])
        for row_idx, row in enumerate(ROWS):
            ax = axes[row_idx, col]
            key = row["key"]
            y_edges = stats[f"{key}_edges"]
            y_centers = stats[f"{key}_centers"]
            count = stats[f"{prefix}_{key}_count"]
            weighted = stats[f"{prefix}_{key}_weighted_fesc_norm"]
            draw_panel(ax, count, weighted, y_edges, y_centers, legend=(row_idx == len(ROWS) - 1 and col == 0))
            ax.set_xlim(X_RANGE)
            ax.set_ylim(y_edges[0], y_edges[-1])
            if col == 0:
                ax.set_ylabel(row["label"])
            else:
                ax.set_yticklabels([])
            if row_idx == 0:
                ax.text(0.94, 0.94, rf"$z={z:.1f}$", transform=ax.transAxes, ha="right", va="top", fontsize=7.8)
            if row_idx < len(ROWS) - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(r"$\log M_{\rm halo}$")

    sm = plt.cm.ScalarMappable(norm=NORM, cmap=CMAP)
    cb = fig.colorbar(sm, ax=axes, location="right", fraction=0.025, pad=0.01)
    cb.set_label(r"$\langle f_{\rm esc}\rangle/f_{\rm esc,cloud}$")
    fig.savefig(OUT_FIG, bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {OUT_FIG}", flush=True)

    lines = [
        "Catalog-only effective SFR surface density figure",
        "=" * 52,
        "Rows use only LyC catalog fields: SFR_200, R_200, M_gas, M_200, f_esc.",
        "Colour is normalized halo transmission: mean raw catalog f_esc = physical f_esc / f_esc,cloud.",
        "snap z",
    ]
    lines.extend(f"{snap:03d} {float(stats[f'snap{snap:03d}_z']):5.2f}" for snap in snaps)
    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {OUT_TXT}", flush=True)


def main() -> None:
    plot()


if __name__ == "__main__":
    main()
