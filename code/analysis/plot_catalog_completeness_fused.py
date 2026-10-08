#!/usr/bin/env python3
"""Fused catalog coverage figure: halo completeness plus sample-count context."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import get_simpath


AUDIT_DIR = ROOT / "figures" / "catalog_audit_full" / "science"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "catalog_completeness_fused_v1.npz"

# 2026-08-19: extended to all 14 usable snapshots. This cache is the
# DENOMINATOR of the fig5/fig6 completeness curve, so a short list here
# silently limits that figure even though fig5_fig6's own SNAPS is complete.
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
CHUNK_SIZE = 4_000_000
CACHE_VERSION = 1

REDSHIFT_COLOR_ANCHORS = {
    24: (15.02, "#6a3d9a"),
    36: (11.93, "#3182bd"),
    48: (10.01, "#00a1a7"),
    57: (8.90, "#2f9e44"),
    74: (7.46, "#84af25"),
    80: (6.99, "#d89c27"),
    92: (6.29, "#cf4c2a"),
    97: (5.99, "#c44c24"),
    121: (4.75, "#b22222"),
}
REDSHIFT_TICKS = np.asarray([5.0, 7.0, 9.0, 11.0, 13.0, 15.0])


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9.0,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.3,
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def scalar_path(snap: int) -> Path:
    return AUDIT_DIR / f"scalar_{snap:03d}_dtm.npz"


def fof_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def load_selected_scalar(snap: int) -> dict[str, np.ndarray | float | int]:
    path = scalar_path(snap)
    with np.load(path, allow_pickle=False) as data:
        return {
            "z": float(data["z"]),
            "h": float(data["h"]),
            "n_halo": int(data["n_halo"]),
            "mass_edges": np.asarray(data["mass_edges"], dtype=np.float64),
            "mstar_edges": np.asarray(data["mstar_edges"], dtype=np.float64),
            "hist_log_mhalo_count": np.asarray(data["hist_log_mhalo_count"], dtype=np.float64),
            "hist_log_mstar_count": np.asarray(data["hist_log_mstar_count"], dtype=np.float64),
        }


def open_resolved_dataset(path: Path, dataset_name: str) -> tuple[h5py.Dataset, list[h5py.File]]:
    handles: list[h5py.File] = []
    master = h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024)
    handles.append(master)
    ds = master[dataset_name]
    if ds.is_virtual:
        sources = ds.virtual_sources()
        if len(sources) == 1:
            source_path = (path.parent / sources[0].file_name).resolve()
            source = h5py.File(source_path, "r", rdcc_nbytes=256 * 1024 * 1024)
            handles.append(source)
            ds = source[sources[0].dset_name]
    return ds, handles


def hist_all_halo_mass(snap: int, mass_edges: np.ndarray, h: float) -> np.ndarray:
    path = fof_path(snap)
    print(f"[fof] snap{snap:03d}: {path}", flush=True)
    ds, handles = open_resolved_dataset(path, "Group/Group_M_Crit200")
    hist = np.zeros(len(mass_edges) - 1, dtype=np.float64)
    conv = 1.0e10 / h
    n_total = int(ds.shape[0])

    try:
        for start in range(0, n_total, CHUNK_SIZE):
            stop = min(start + CHUNK_SIZE, n_total)
            if start and start % (CHUNK_SIZE * 4) == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)
            mass = np.asarray(ds[start:stop], dtype=np.float64) * conv
            valid = np.isfinite(mass) & (mass > 0.0)
            if np.any(valid):
                hist += np.histogram(np.log10(mass[valid]), bins=mass_edges)[0]
    finally:
        for handle in reversed(handles):
            handle.close()
    return hist


def cumulative_completeness(selected: np.ndarray, total: np.ndarray) -> np.ndarray:
    num = np.cumsum(selected[::-1])[::-1]
    den = np.cumsum(total[::-1])[::-1]
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0.0)


def differential_completeness(selected: np.ndarray, total: np.ndarray) -> np.ndarray:
    return np.divide(selected, total, out=np.full_like(selected, np.nan, dtype=np.float64), where=total > 0.0)


def smooth_counts(values: np.ndarray, width: int = 5) -> np.ndarray:
    kernel = np.ones(width, dtype=np.float64) / float(width)
    pad = width // 2
    padded = np.pad(np.asarray(values, dtype=np.float64), pad_width=pad, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def completeness_mass(
    mass_centers: np.ndarray,
    cumulative: np.ndarray,
    target: float,
) -> float:
    valid = np.isfinite(cumulative) & (cumulative > 0.0)
    if np.count_nonzero(valid) < 2:
        return np.nan

    x = np.log10(np.asarray(mass_centers[valid], dtype=np.float64))
    y = np.maximum.accumulate(np.asarray(cumulative[valid], dtype=np.float64))
    if target < y[0] or target > y[-1]:
        return np.nan

    logm = float(np.interp(target, y, x))
    return 10.0**logm


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    payload: dict[str, np.ndarray] = {
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
        "snaps": np.asarray(SNAPS, dtype=np.int32),
    }

    mass_edges_ref = None
    mstar_edges_ref = None
    mstar_total = None

    for snap in SNAPS:
        selected = load_selected_scalar(snap)
        mass_edges = np.asarray(selected["mass_edges"], dtype=np.float64)
        mstar_edges = np.asarray(selected["mstar_edges"], dtype=np.float64)
        hist_sel = np.asarray(selected["hist_log_mhalo_count"], dtype=np.float64)
        hist_mstar = np.asarray(selected["hist_log_mstar_count"], dtype=np.float64)

        if mass_edges_ref is None:
            mass_edges_ref = mass_edges
        elif not np.allclose(mass_edges_ref, mass_edges):
            raise RuntimeError(f"mass edges mismatch at snap{snap:03d}")

        if mstar_edges_ref is None:
            mstar_edges_ref = mstar_edges
            mstar_total = np.zeros(len(mstar_edges) - 1, dtype=np.float64)
        elif not np.allclose(mstar_edges_ref, mstar_edges):
            raise RuntimeError(f"mstar edges mismatch at snap{snap:03d}")

        assert mstar_total is not None
        mstar_total += hist_mstar

        hist_all = hist_all_halo_mass(snap, mass_edges, float(selected["h"]))
        mass_centers = 10.0 ** (0.5 * (mass_edges[:-1] + mass_edges[1:]))
        diff = differential_completeness(hist_sel, hist_all)
        cum = cumulative_completeness(hist_sel, hist_all)
        m50 = completeness_mass(mass_centers, cum, 0.5)
        m90 = completeness_mass(mass_centers, cum, 0.9)

        prefix = f"snap{snap:03d}"
        payload[f"{prefix}_z"] = np.asarray(selected["z"], dtype=np.float64)
        payload[f"{prefix}_n_selected"] = np.asarray(selected["n_halo"], dtype=np.int64)
        payload[f"{prefix}_selected_hist"] = hist_sel
        payload[f"{prefix}_all_hist"] = hist_all
        payload[f"{prefix}_diff_comp"] = diff
        payload[f"{prefix}_cum_comp"] = cum
        payload[f"{prefix}_m50"] = np.asarray(m50, dtype=np.float64)
        payload[f"{prefix}_m90"] = np.asarray(m90, dtype=np.float64)
        print(
            f"[snap {snap:03d}] z={float(selected['z']):.2f} "
            f"Nsel={int(selected['n_halo']):,} "
            f"M50={m50:.3e} Msun M90={m90:.3e} Msun",
            flush=True,
        )

    if mass_edges_ref is None or mstar_edges_ref is None or mstar_total is None:
        raise RuntimeError("No snapshot data were loaded.")

    payload["mass_edges"] = mass_edges_ref
    payload["mstar_edges"] = mstar_edges_ref
    payload["mstar_total_hist"] = mstar_total

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_cache(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        return build_cache()

    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}

    if int(payload.get("cache_version", -1)) != CACHE_VERSION:
        return build_cache()
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    return payload


def redshift_colormap(stats: dict[str, np.ndarray]) -> tuple[mcolors.Colormap, mcolors.Normalize, dict[int, float]]:
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in SNAPS}
    anchors = sorted(REDSHIFT_COLOR_ANCHORS.values(), key=lambda item: item[0])
    z_min = anchors[0][0]
    z_max = anchors[-1][0]
    stops = [((z - z_min) / (z_max - z_min), color) for z, color in anchors]
    cmap = mcolors.LinearSegmentedColormap.from_list("lumina_redshift_fixed", stops)
    norm = mcolors.Normalize(z_min, z_max)
    return cmap, norm, z_by_snap


def plot(force: bool = False) -> Path:
    setup_style()
    stats = load_cache(force=force)
    cmap, norm, z_by_snap = redshift_colormap(stats)

    mass_edges = np.asarray(stats["mass_edges"], dtype=np.float64)
    mass_centers = 10.0 ** (0.5 * (mass_edges[:-1] + mass_edges[1:]))
    nhalo_hist = np.zeros_like(mass_centers)
    for snap in SNAPS:
        nhalo_hist += np.asarray(stats[f"snap{snap:03d}_all_hist"], dtype=np.float64)

    fig, ax_comp = plt.subplots(figsize=(6.7, 4.7))
    fig.subplots_adjust(left=0.12, right=0.86, bottom=0.12, top=0.95)
    ax_hist = ax_comp.twinx()
    ax_hist.patch.set_alpha(0.0)
    ax_hist.set_zorder(0)
    ax_comp.set_zorder(1)
    ax_comp.patch.set_alpha(0.0)

    z_values = []
    colors = []
    for snap in sorted(SNAPS, key=lambda item: z_by_snap[item]):
        z = z_by_snap[snap]
        color = cmap(norm(z))
        selected_hist = np.asarray(stats[f"snap{snap:03d}_selected_hist"], dtype=np.float64)
        all_hist = np.asarray(stats[f"snap{snap:03d}_all_hist"], dtype=np.float64)
        cum = np.asarray(stats[f"snap{snap:03d}_cum_comp"], dtype=np.float64)
        diff = differential_completeness(smooth_counts(selected_hist), smooth_counts(all_hist))
        cum_den = np.cumsum(all_hist[::-1])[::-1]
        cum_plot = np.full_like(cum, np.nan)
        cum_valid = np.isfinite(cum) & (cum_den >= 20.0)
        if np.any(cum_valid):
            cum_plot[cum_valid] = np.maximum.accumulate(cum[cum_valid])

        diff_plot = np.full_like(diff, np.nan)
        diff_valid = np.isfinite(diff) & (all_hist >= 20.0)
        diff_plot[diff_valid] = diff[diff_valid]
        mask = mass_centers >= 1.0e8

        ax_comp.plot(mass_centers[mask], cum_plot[mask], color=color, lw=1.75, solid_capstyle="round", zorder=3)
        ax_comp.plot(mass_centers[mask], diff_plot[mask], color=color, lw=1.45, ls="--", dash_capstyle="round", zorder=3)

        z_values.append(z)
        colors.append(color)

    ax_hist.bar(
        mass_centers,
        nhalo_hist,
        width=np.diff(mass_edges) * 0.92,
        color="0.58",
        edgecolor="0.34",
        linewidth=0.40,
        alpha=0.34,
        align="center",
        zorder=0,
    )
    ax_hist.set_yscale("log")
    ax_hist.set_ylim(1.0e4, max(1.0e8, 1.15 * float(np.nanmax(nhalo_hist))))
    ax_hist.set_ylabel(r"$N_{\rm halo}$")
    ax_hist.yaxis.set_major_locator(LogLocator(base=10.0))
    ax_hist.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax_hist.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax_hist.yaxis.set_minor_formatter(NullFormatter())
    ax_hist.tick_params(which="major", length=5.2, width=0.85)
    ax_hist.tick_params(which="minor", length=3.0, width=0.75)

    ax_comp.set_xscale("log")
    ax_comp.set_yscale("log")
    ax_comp.set_xlim(1.0e8, 2.5e12)
    ax_comp.set_ylim(8.0e-4, 1.05)
    ax_comp.axhline(0.5, color="k", ls=":", lw=1.1)
    ax_comp.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
    ax_comp.set_ylabel("Halo Completeness")
    ax_comp.xaxis.set_major_locator(LogLocator(base=10.0))
    ax_comp.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax_comp.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax_comp.xaxis.set_minor_formatter(NullFormatter())
    ax_comp.yaxis.set_major_locator(LogLocator(base=10.0))
    ax_comp.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax_comp.yaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10)))
    ax_comp.yaxis.set_minor_formatter(NullFormatter())
    ax_comp.tick_params(which="major", length=5.5, width=0.85)
    ax_comp.tick_params(which="minor", length=3.2, width=0.75)

    style_handles = [
        Line2D([0], [0], color="#6f2cff", lw=1.75, label=r"$f_{\rm comp}(>M_{\rm halo})$"),
        Line2D([0], [0], color="#6f2cff", lw=1.45, ls="--", label=r"$f_{\rm comp}(M_{\rm halo})$"),
    ]
    ax_comp.legend(handles=style_handles, loc="center right", bbox_to_anchor=(0.97, 0.62), frameon=False)

    cax = ax_comp.inset_axes([0.18, 0.06, 0.62, 0.035])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels([f"{tick:.0f}" for tick in REDSHIFT_TICKS])
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)

    ax_comp.text(0.03, 0.95, "Catalog completeness", transform=ax_comp.transAxes, va="top", ha="left", fontsize=10.5)

    out = OUT_DIR / "fig_catalog_completeness_overlay.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild the cached completeness histograms.")
    args = parser.parse_args()
    plot(force=args.force)


if __name__ == "__main__":
    main()
