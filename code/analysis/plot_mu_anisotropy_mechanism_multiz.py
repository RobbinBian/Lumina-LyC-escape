#!/usr/bin/env python3
"""Multi-redshift mechanism diagnostics for mu-profile anisotropy.

This figure uses only halos with stored angular escape maps/profiles.  It is a
massive angular-map subset diagnostic, not a full-catalog statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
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
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[2]
# 2026-08-19: was /scratch/juno/dal613351/LyC/catalogs, another user's
# scratch space that does not exist here, so this script could never have
# run. Same defect already fixed in plot_mu_profile_shape_multiredshift.py.
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE_PATH = CACHE_DIR / "mu_anisotropy_mechanism_multiz_v1.npz"

F_ESC_CLOUD = 0.18
OPEN_THRESHOLD = 0.05
CHUNK_SIZE = 1_000_000
MAP_CHUNK_SIZE = 4096
MIN_SNAP_HALOS = 50
MIN_TREND_COUNT = 10
N_X_BINS = 34
N_Y_BINS = 46

MU_CENTERS = np.linspace(-0.99, 0.99, 100)
POLE_MASK = np.abs(MU_CENTERS) > 0.8
EQUATOR_MASK = np.abs(MU_CENTERS) < 0.2
NORTH_MASK = MU_CENTERS > 0.8
SOUTH_MASK = MU_CENTERS < -0.8

FIG07_COLORS = {
    24: "#6a3d9a",
    36: "#3182bd",
    48: "#00a1a7",
    57: "#2f9e44",
    74: "#84af25",
    80: "#d89c27",
    86: "#d55e00",
    92: "#cf4c2a",
    97: "#c44c24",
    121: "#111111",
}


@dataclass(frozen=True)
class XSpec:
    key: str
    title: str
    label: str
    edges: np.ndarray | None = None


X_SPECS = (
    XSpec("f_hi", r"$f_{\rm HI}$", r"$f_{\rm HI}$", np.linspace(0.0, 0.60, N_X_BINS + 1)),
    XSpec("f_abs", r"$f_{\rm abs}$", r"$f_{\rm abs}$", np.linspace(0.0, 0.60, N_X_BINS + 1)),
    XSpec(
        "log_ndot_mgas",
        r"$\dot N_{\rm int}/M_{\rm gas}$",
        r"$\log_{10}(\dot N_{\rm int}/M_{\rm gas})$",
        None,
    ),
    XSpec(
        "c_open",
        r"$C_{\rm open}$",
        r"$C_{\rm open}=P_\Omega[f_{\rm esc}(\Omega)>0.05]$",
        np.linspace(0.0, 1.0, N_X_BINS + 1),
    ),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 7.5,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.78,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def available_snaps() -> list[int]:
    snaps: list[int] = []
    for path in sorted(CATALOG_DIR.glob("ion_*_dtm.hdf5")):
        snap = int(path.stem.split("_")[1])
        with h5py.File(path, "r") as handle:
            if (
                "map" in handle
                and "mu" in handle
                and "massive_gid" in handle
                and int(handle["massive_gid"].shape[0]) > 0
            ):
                snaps.append(snap)
    return snaps


def scalar_indices_for_massive(handle: h5py.File, massive_gid: np.ndarray) -> np.ndarray:
    gid_ds = handle["gid"]
    order = np.argsort(massive_gid)
    targets = massive_gid[order]
    matched_sorted = np.full(targets.size, -1, dtype=np.int64)
    for start in range(0, int(gid_ds.shape[0]), CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, int(gid_ds.shape[0]))
        gids = np.asarray(gid_ds[start:stop], dtype=np.int64)
        if gids.size == 0:
            continue
        lo = int(np.searchsorted(targets, gids[0], side="left"))
        hi = int(np.searchsorted(targets, gids[-1], side="right"))
        if hi > lo:
            loc = np.searchsorted(gids, targets[lo:hi])
            ok = (loc < gids.size) & (gids[loc] == targets[lo:hi])
            matched_sorted[np.arange(lo, hi, dtype=np.int64)[ok]] = start + loc[ok]
        if int(gids[-1]) >= int(targets[-1]):
            break
    unsort = np.empty_like(order)
    unsort[order] = np.arange(order.size)
    idx = matched_sorted[unsort]
    if np.any(idx < 0):
        missing = int(np.count_nonzero(idx < 0))
        raise RuntimeError(f"Could not match {missing} massive_gid entries")
    return idx


def valid_l_axis_mask(flags: np.ndarray) -> np.ndarray:
    if flags.size == 0:
        return np.ones(0, dtype=bool)
    out = np.ones(flags.size, dtype=bool)
    for index, flag in enumerate(flags):
        if isinstance(flag, bytes):
            text = flag.decode("utf-8", errors="ignore")
        else:
            text = str(flag)
        out[index] = text != "skipped"
    return out


def open_sky_fraction(handle: h5py.File) -> np.ndarray:
    maps = handle["map"]
    n_halo = int(maps.shape[0])
    out = np.full(n_halo, np.nan, dtype=np.float64)
    raw_threshold = OPEN_THRESHOLD / F_ESC_CLOUD
    for start in range(0, n_halo, MAP_CHUNK_SIZE):
        stop = min(start + MAP_CHUNK_SIZE, n_halo)
        chunk = np.asarray(maps[start:stop], dtype=np.float32)
        out[start:stop] = np.mean(chunk > raw_threshold, axis=1)
    return out


def ratio_logs(mu_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = F_ESC_CLOUD * np.clip(mu_raw, 0.0, None)
    pole = np.nanmean(mu[:, POLE_MASK], axis=1)
    equator = np.nanmean(mu[:, EQUATOR_MASK], axis=1)
    north = np.nanmean(mu[:, NORTH_MASK], axis=1)
    south = np.nanmean(mu[:, SOUTH_MASK], axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        pole_eq = np.where((pole > 0.0) & (equator > 0.0), pole / equator, np.nan)
        strong = np.maximum(north, south)
        weak = np.minimum(north, south)
        ns = np.where((strong > 0.0) & (weak > 0.0), strong / weak, np.nan)
        return np.log10(pole_eq), np.log10(ns)


def read_snapshot(snap: int) -> dict[str, np.ndarray | float | int]:
    path = catalog_path(snap)
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        redshift = float(handle.attrs["Redshift"])
        hubble = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / hubble
        massive_gid = np.asarray(handle["massive_gid"][:], dtype=np.int64)
        scalar_idx = scalar_indices_for_massive(handle, massive_gid)

        mu = np.asarray(handle["mu"][:], dtype=np.float32)
        log_pole_eq, log_ns = ratio_logs(mu)
        c_open = open_sky_fraction(handle)

        mgas = np.asarray(handle["M_gas"][scalar_idx], dtype=np.float64) * mass_unit
        ndot = np.asarray(handle["Ndot_int"][scalar_idx], dtype=np.float64)
        f_hi = np.asarray(handle["f_HI"][scalar_idx], dtype=np.float64)
        f_abs = np.asarray(handle["f_abs"][scalar_idx], dtype=np.float64)
        if "L_flag" in handle:
            valid_l = valid_l_axis_mask(np.asarray(handle["L_flag"][scalar_idx]))
        else:
            valid_l = np.ones(scalar_idx.size, dtype=bool)

    with np.errstate(divide="ignore", invalid="ignore"):
        log_ndot_mgas = np.log10(ndot / mgas)
    valid = (
        valid_l
        & np.isfinite(log_pole_eq)
        & np.isfinite(log_ns)
        & np.isfinite(c_open)
        & np.isfinite(f_hi)
        & np.isfinite(f_abs)
        & np.isfinite(log_ndot_mgas)
    )
    return {
        "z": redshift,
        "n_map": int(massive_gid.size),
        "n_valid": int(np.count_nonzero(valid)),
        "f_hi": f_hi[valid],
        "f_abs": f_abs[valid],
        "log_ndot_mgas": log_ndot_mgas[valid],
        "c_open": c_open[valid],
        "log_pole_eq": log_pole_eq[valid],
        "log_ns": log_ns[valid],
    }


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    if CACHE_PATH.exists() and not force:
        with np.load(CACHE_PATH, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    snaps = available_snaps()
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(snaps, dtype=np.int32),
        "open_threshold": np.asarray(OPEN_THRESHOLD, dtype=np.float64),
    }
    for snap in snaps:
        print(f"[read] snap{snap:03d}", flush=True)
        row = read_snapshot(snap)
        prefix = f"snap{snap:03d}"
        for key, value in row.items():
            payload[f"{prefix}_{key}"] = np.asarray(value)
        print(
            f"  z={float(row['z']):.2f} N_map={int(row['n_map']):,} N_valid={int(row['n_valid']):,}",
            flush=True,
        )
    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[write] {CACHE_PATH}", flush=True)
    return payload


def redshift_colormap(
    snaps: list[int],
    stats: dict[str, np.ndarray],
) -> tuple[LinearSegmentedColormap, Normalize, dict[int, float], np.ndarray]:
    z_by_snap = {snap: float(stats[f"snap{snap:03d}_z"]) for snap in snaps}
    z_values = np.asarray([z_by_snap[snap] for snap in snaps], dtype=np.float64)
    known = [snap for snap in snaps if snap in FIG07_COLORS]
    ordered = sorted(known, key=lambda item: z_by_snap[item])
    z_min = float(np.nanmin(z_values))
    z_max = float(np.nanmax(z_values))
    stops = []
    for snap in ordered:
        pos = 0.0 if z_max == z_min else (z_by_snap[snap] - z_min) / (z_max - z_min)
        stops.append((pos, FIG07_COLORS[snap]))
    if len(stops) < 2:
        stops = [(0.0, "#333333"), (1.0, "#999999")]
    cmap = LinearSegmentedColormap.from_list("fig07_redshift", stops)
    tick_snaps = [snap for snap in [121, 97, 80, 57, 48] if snap in z_by_snap]
    z_ticks = np.asarray([z_by_snap[snap] for snap in tick_snaps], dtype=np.float64)
    return cmap, Normalize(z_min, z_max), z_by_snap, z_ticks


def concatenate(stats: dict[str, np.ndarray], snaps: list[int], key: str) -> np.ndarray:
    arrays = [np.asarray(stats[f"snap{snap:03d}_{key}"], dtype=np.float64) for snap in snaps]
    arrays = [arr[np.isfinite(arr)] for arr in arrays if arr.size]
    if not arrays:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(arrays)


def robust_edges(values: np.ndarray, n_bins: int, pad_frac: float = 0.06) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.linspace(0.0, 1.0, n_bins + 1)
    low, high = np.nanpercentile(values, [0.7, 99.3])
    if not np.isfinite(low) or not np.isfinite(high) or low == high:
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if low == high:
        low -= 0.5
        high += 0.5
    pad = pad_frac * (high - low)
    return np.linspace(low - pad, high + pad, n_bins + 1)


def row_edges(stats: dict[str, np.ndarray], snaps: list[int], key: str, lower_zero: bool = False) -> np.ndarray:
    values = concatenate(stats, snaps, key)
    edges = robust_edges(values, N_Y_BINS, pad_frac=0.08)
    if lower_zero:
        high = max(float(edges[-1]), float(np.nanpercentile(values[np.isfinite(values)], 99.5)) if values.size else 1.0)
        if high <= 0.0 or not np.isfinite(high):
            high = 1.0
        edges = np.linspace(0.0, high, N_Y_BINS + 1)
    if not lower_zero and edges[0] > 0.0:
        edges[0] = 0.0
    if not lower_zero and edges[0] < 0.0 < edges[-1]:
        span = max(abs(edges[0]), abs(edges[-1]))
        edges = np.linspace(-span, span, N_Y_BINS + 1)
    return edges


def binned_median(x: np.ndarray, y: np.ndarray, x_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    med = np.full(centers.size, np.nan, dtype=np.float64)
    bin_id = np.searchsorted(x_edges, x, side="right") - 1
    for index in range(centers.size):
        mask = (bin_id == index) & np.isfinite(y)
        if np.count_nonzero(mask) >= MIN_TREND_COUNT:
            med[index] = float(np.nanmedian(y[mask]))
    return centers, med


def smooth_curve(values: np.ndarray, width: int = 3) -> np.ndarray:
    out = np.asarray(values, dtype=np.float64).copy()
    if width <= 1:
        return out
    half = width // 2
    for index in range(out.size):
        if not np.isfinite(out[index]):
            continue
        lo = max(0, index - half)
        hi = min(out.size, index + half + 1)
        window = out[lo:hi]
        window = window[np.isfinite(window)]
        if window.size >= 2:
            out[index] = float(np.nanmedian(window))
    return out


def draw_density(ax: plt.Axes, x: np.ndarray, y: np.ndarray, x_edges: np.ndarray, y_edges: np.ndarray) -> None:
    ok = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(ok) == 0:
        return
    hist = np.histogram2d(x[ok], y[ok], bins=[x_edges, y_edges])[0]
    positive = hist[hist > 0.0]
    if positive.size:
        ax.pcolormesh(
            x_edges,
            y_edges,
            hist.T,
            cmap="Greys",
            norm=LogNorm(vmin=1.0, vmax=float(np.nanmax(positive))),
            shading="auto",
            rasterized=True,
            alpha=0.58,
        )


def plot(force: bool = False) -> Path:
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = build_cache(force=force)
    all_snaps = [int(snap) for snap in np.asarray(stats["snaps"], dtype=np.int32)]
    plot_snaps = [snap for snap in all_snaps if int(stats[f"snap{snap:03d}_n_valid"]) >= MIN_SNAP_HALOS]
    if not plot_snaps:
        raise RuntimeError("No snapshots have enough valid angular-map halos.")

    cmap, norm, z_by_snap, z_ticks = redshift_colormap(plot_snaps, stats)
    x_edges_by_key = {
        spec.key: spec.edges if spec.edges is not None else robust_edges(concatenate(stats, plot_snaps, spec.key), N_X_BINS)
        for spec in X_SPECS
    }
    y_edges_by_key = {
        "log_pole_eq": row_edges(stats, plot_snaps, "log_pole_eq", lower_zero=False),
        "log_ns": row_edges(stats, plot_snaps, "log_ns", lower_zero=True),
    }

    fig, axes = plt.subplots(2, len(X_SPECS), figsize=(7.45, 3.85), sharey="row")
    y_specs = (
        ("log_pole_eq", r"$\log_{10} A_{\rm pole/eq}$"),
        ("log_ns", r"$\log_{10} A_{\rm N/S}$"),
    )

    for col, spec in enumerate(X_SPECS):
        x_edges = np.asarray(x_edges_by_key[spec.key], dtype=np.float64)
        all_x = concatenate(stats, plot_snaps, spec.key)
        for row, (y_key, y_label) in enumerate(y_specs):
            ax = axes[row, col]
            y_edges = np.asarray(y_edges_by_key[y_key], dtype=np.float64)
            all_y = concatenate(stats, plot_snaps, y_key)
            n_pair = min(all_x.size, all_y.size)
            draw_density(ax, all_x[:n_pair], all_y[:n_pair], x_edges, y_edges)
            ax.axhline(0.0, color="0.40", lw=0.62, ls=":")

            for snap in plot_snaps:
                x = np.asarray(stats[f"snap{snap:03d}_{spec.key}"], dtype=np.float64)
                y = np.asarray(stats[f"snap{snap:03d}_{y_key}"], dtype=np.float64)
                ok = np.isfinite(x) & np.isfinite(y)
                if np.count_nonzero(ok) < MIN_TREND_COUNT:
                    continue
                centers, med = binned_median(x[ok], y[ok], x_edges)
                med = smooth_curve(med, width=3)
                keep = np.isfinite(med)
                if np.count_nonzero(keep) >= 2:
                    ax.plot(centers[keep], med[keep], color=cmap(norm(z_by_snap[snap])), lw=1.18, alpha=0.98)

            ax.set_xlim(float(x_edges[0]), float(x_edges[-1]))
            ax.set_ylim(float(y_edges[0]), float(y_edges[-1]))
            ax.grid(True, color="0.87", lw=0.30)
            ax.tick_params(which="both", direction="in", top=True, right=True)
            if row == 0:
                ax.set_title(spec.title, pad=2.0)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(spec.label)
            if col == 0:
                ax.set_ylabel(y_label)
            else:
                ax.tick_params(labelleft=False)

    axes[0, 0].text(
        0.035,
        0.055,
        "angular-map subset only\ncolored lines: redshift medians",
        transform=axes[0, 0].transAxes,
        ha="left",
        va="bottom",
        fontsize=5.7,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 0.7},
    )
    axes[1, 0].legend(
        handles=[
            Line2D([0], [0], color="0.25", lw=3.0, alpha=0.45, label="all-z density"),
            Line2D([0], [0], color="#d55e00", lw=1.2, label="median trend"),
        ],
        loc="upper left",
        handlelength=1.3,
        borderpad=0.15,
        labelspacing=0.24,
    )

    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.155, top=0.770, hspace=0.08, wspace=0.075)

    sm = ScalarMappable(norm=norm, cmap=cmap)
    cax = fig.add_axes([0.225, 0.875, 0.565, 0.050])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_label("Redshift")
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    if z_ticks.size:
        cbar.set_ticks(z_ticks)
        cbar.set_ticklabels([f"{tick:.1f}" for tick in z_ticks])
    cbar.ax.invert_xaxis()

    omitted = [snap for snap in all_snaps if snap not in plot_snaps]
    if omitted:
        omitted_text = ", ".join(rf"$z={float(stats[f'snap{snap:03d}_z']):.1f}$" for snap in omitted)
        fig.text(0.985, 0.012, "small sample omitted: " + omitted_text, ha="right", va="bottom", fontsize=5.6)

    out = OUT_DIR / "fig18k_mu_anisotropy_mechanism_multiz.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


if __name__ == "__main__":
    plot()
