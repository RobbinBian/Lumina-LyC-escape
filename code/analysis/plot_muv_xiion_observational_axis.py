#!/usr/bin/env python3
"""M_UV-axis LyC diagnostics for observational comparison.

This figure joins per-FoF BPASS 1500A luminosities from ``muv_*.hdf5`` to the
corrected LyC catalogs and measures the quantities observers usually discuss:
f_esc(M_UV), escaped emissivity per UV magnitude, and xi_ion(M_UV, z).

M_UV and the xi_ion denominator L_nu,1500 use the dust-attenuated
``L_uv_1500_dustcorr`` field (Gnedin+14 Appendix B, computed in
compute_group_uv_luminosity.py), not the intrinsic ``L_uv_1500``
(2026-08-08, Aaron's request). That correction is zero at z >= 8, so only
the z <~ 7 snapshots actually shift.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
ANALYSIS_DIR = ROOT / "code" / "analysis"
for path in (PIPELINE_DIR, ANALYSIS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import get_simpath, POOL_BASE  # noqa: E402
from lyc_plot_style import redshift_cmap_norm  # noqa: E402
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox  # noqa: E402


CATALOG_DIR = Path(POOL_BASE) / "catalogs_newgc"
# 2026-08-20: muv_*.hdf5 regenerated under catalogs_newgc, so this is no longer
# a separate location. compute_group_uv_luminosity.py reads only upstream data
# (PartType4, GroupLenType, fof_subhalo_tab and the BPASS table), none of which
# the newgc rebuild or the corrfix pass touched, so the content matches the old
# files in catalogs/. Keeping everything under one directory removes the
# exception rather than relying on that argument.
MUV_DIR = CATALOG_DIR

# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"

# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
DEFAULT_SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# 2026-08-14 -> 2026-08-19: 121 REINSTATED. It was excluded while
# ion_121_dustfree.hdf5 was still being resumed/merged by 60 in-flight SLURM
# tasks (job array resume121f), so the gid join in muv_121.hdf5 (written
# 2026-08-08) was against a moving target: _diag_muv_ion_join.py then found
# 67.5% of matched rows deviating by more than 2x, p16-p84 spanning
# 0.037-13.8. ion_121_dustfree.hdf5 last changed 2026-08-17 and the same
# diagnostic now reads median ratio 0.838, p16-p84 0.773-0.917, >2x fraction
# 3.64%, indistinguishable from every other snapshot, on all 30,204,800 ion
# rows (100% of the catalog matched). muv_121.hdf5 did not need regenerating
# after all; the file was always fine, the catalog under it was not.
TEMP_UNRELIABLE_JOIN_SNAPS: set[int] = set()
CACHE_VERSION = 3  # bumped: L_uv now dust-attenuated (Gnedin+14), not intrinsic
F_ESC_CLOUD = 0.18
C_ANG_PER_S = 2.9979e18
LAMBDA_UV_ANG = 1500.0
AB_MUV_ZEROPOINT = 51.595
MUV_EDGES = np.arange(-24.0, -11.0 + 0.5, 0.5)
MUV_CENTERS = 0.5 * (MUV_EDGES[:-1] + MUV_EDGES[1:])


# Style matched to fig5_style_photon_density_catalog.pdf (2026-08-08
# request): same STIX fonts, frame weight, tick convention, and
# white-outlined line treatment as plot_fig5_fig6_catalog_style.py.
FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
FRAME_LW = 1.45
LINE_EDGE = "white"
LINE_EDGE_EXTRA = 1.20


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            # 2026-08-11: scaled so the rendered text matches
            # fig5_style_photon_density_catalog.pdf (12.39pt effective at
            # \columnwidth) once LaTeX scales this PDF too.
            "font.size": 12.63,
            "axes.labelsize": 13.52,
            "xtick.labelsize": 11.62,
            "ytick.labelsize": 11.62,
            "legend.fontsize": 10.87,
            "axes.linewidth": FRAME_LW,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": False,
            "ytick.right": False,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 360,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def line_outline(lw: float, extra: float = LINE_EDGE_EXTRA, foreground: str = LINE_EDGE) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=foreground),
        pe.Normal(),
    ]


def style_panel(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.55, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False, color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)


def budget_median_muv(sum_esc_row: np.ndarray, muv_edges: np.ndarray) -> float:
    """M_UV brighter than which 50% of the escaped budget in this row is produced.

    Same cumulative-from-the-bright-end convention as M_UV^50 in the
    fig20/muv_truncation figure, so the two are directly comparable.
    """
    vals = np.asarray(sum_esc_row, dtype=float)
    if muv_edges.size != vals.size + 1 or np.any(~np.isfinite(vals)) or np.any(vals < 0):
        raise ValueError("Expected finite nonnegative photon rates and their bin edges")
    total = float(vals.sum())
    if total <= 0.0:
        return float("nan")
    cum = np.r_[0.0, np.cumsum(vals) / total]
    return float(np.interp(0.5, cum, muv_edges))


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def muv_path(snap: int) -> Path:
    return MUV_DIR / f"muv_{snap:03d}.hdf5"


def cache_path() -> Path:
    return CACHE_DIR / "muv_xiion_observational_axis_dustfree.npz"


def fof_path(snap: int) -> Path:
    return Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def discover_muv_snaps() -> list[int]:
    snaps: list[int] = []
    for path in sorted(MUV_DIR.glob("muv_*.hdf5")):
        try:
            snaps.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return snaps


def discover_lyc_dtm_snaps() -> list[int]:
    snaps: list[int] = []
    for path in sorted(CATALOG_DIR.glob(f"ion_*_{VARIANT}.hdf5")):
        try:
            snaps.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return snaps


def box_volume_cMpc3(snap: int) -> float:
    # Read BoxSize from the merged LyC catalog itself: identical information,
    # and immune to reorganizations of the simulation group-catalog trees.
    cat = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    with h5py.File(cat, "r") as handle:
        h = float(handle.attrs.get("HubbleParam", 0.6766))
        box_ckpc_h = float(handle.attrs["BoxSize"])
    return (box_ckpc_h / (1000.0 * h)) ** 3


def l_lambda_to_l_nu(l_lambda: np.ndarray) -> np.ndarray:
    return l_lambda * (LAMBDA_UV_ANG**2) / C_ANG_PER_S


def l_nu_to_muv(l_nu: np.ndarray) -> np.ndarray:
    return -2.5 * np.log10(l_nu) + AB_MUV_ZEROPOINT


def simmonds2024_log_xiion(z: float, muv: np.ndarray) -> np.ndarray:
    """JADES emission-line sample, Simmonds+24 (2310.01112), 3.9 <= z <= 8.9."""
    return 0.05 * float(z) + 0.11 * np.asarray(muv, dtype=np.float64) + 27.33


def build_luv_lookup(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with h5py.File(path, "r") as handle:
        if "L_uv_1500_dustcorr" not in handle:
            raise KeyError(
                f"{path} has no L_uv_1500_dustcorr -- rerun "
                "compute_group_uv_luminosity.py for this snapshot first."
            )
        gid = np.asarray(handle["gid"][:], dtype=np.int64)
        luv = np.asarray(handle["L_uv_1500_dustcorr"][:], dtype=np.float64)
        ndot_bpass = np.asarray(handle["Ndot_bpass"][:], dtype=np.float64)
        redshift = float(handle.attrs["Redshift"])
    if gid.size == 0:
        raise ValueError(f"{path} has no UV rows.")
    n = int(np.max(gid)) + 1
    luv_by_gid = np.zeros(n, dtype=np.float64)
    ndot_by_gid = np.zeros(n, dtype=np.float64)
    valid = (gid >= 0) & np.isfinite(luv) & (luv > 0.0)
    luv_by_gid[gid[valid]] = luv[valid]
    ndot_by_gid[gid[valid]] = ndot_bpass[valid]
    return luv_by_gid, ndot_by_gid, redshift


def add_rows_to_bins(
    gid: np.ndarray,
    ndot_int: np.ndarray,
    ndot_esc: np.ndarray,
    luv_by_gid: np.ndarray,
    ndot_bpass_by_gid: np.ndarray,
    accum: dict[str, np.ndarray],
) -> int:
    in_lookup = (gid >= 0) & (gid < luv_by_gid.size)
    if not np.any(in_lookup):
        return 0
    gid = gid[in_lookup]
    ndot_int = ndot_int[in_lookup]
    ndot_esc = ndot_esc[in_lookup]
    luv = luv_by_gid[gid]
    ndot_bpass = ndot_bpass_by_gid[gid]
    lnu = l_lambda_to_l_nu(luv)
    valid = (
        np.isfinite(lnu)
        & (lnu > 0.0)
        & np.isfinite(ndot_int)
        & (ndot_int > 0.0)
        & np.isfinite(ndot_esc)
        & (ndot_esc >= 0.0)
    )
    if not np.any(valid):
        return 0
    lnu = lnu[valid]
    ndot_int = ndot_int[valid]
    ndot_esc = ndot_esc[valid]
    ndot_bpass = ndot_bpass[valid]
    fesc = ndot_esc / ndot_int
    muv = l_nu_to_muv(lnu)
    in_muv = (muv >= MUV_EDGES[0]) & (muv < MUV_EDGES[-1])
    if not np.any(in_muv):
        return 0
    muv = muv[in_muv]
    lnu = lnu[in_muv]
    ndot_int = ndot_int[in_muv]
    ndot_esc = ndot_esc[in_muv]
    ndot_bpass = ndot_bpass[in_muv]
    fesc = fesc[in_muv]
    idx = np.searchsorted(MUV_EDGES, muv, side="right") - 1
    nb = len(MUV_EDGES) - 1
    accum["count"] += np.bincount(idx, minlength=nb)
    accum["sum_fesc"] += np.bincount(idx, weights=fesc, minlength=nb)
    accum["sum_lnu"] += np.bincount(idx, weights=lnu, minlength=nb)
    accum["sum_int"] += np.bincount(idx, weights=ndot_int, minlength=nb)
    accum["sum_esc"] += np.bincount(idx, weights=ndot_esc, minlength=nb)
    accum["sum_bpass"] += np.bincount(idx, weights=ndot_bpass, minlength=nb)
    return int(np.count_nonzero(in_muv))


def accumulate_snapshot(snap: int, chunk: int) -> dict[str, np.ndarray | float | int]:
    cat_file = catalog_path(snap)
    uv_file = muv_path(snap)
    if not cat_file.exists():
        raise FileNotFoundError(cat_file)
    if not uv_file.exists():
        raise FileNotFoundError(uv_file)
    print(f"[read] snap{snap:03d}", flush=True)
    luv_by_gid, ndot_bpass_by_gid, redshift_uv = build_luv_lookup(uv_file)
    volume = box_volume_cMpc3(snap)
    nb = len(MUV_EDGES) - 1
    accum = {
        "count": np.zeros(nb, dtype=np.float64),
        "sum_fesc": np.zeros(nb, dtype=np.float64),
        "sum_lnu": np.zeros(nb, dtype=np.float64),
        "sum_int": np.zeros(nb, dtype=np.float64),
        "sum_esc": np.zeros(nb, dtype=np.float64),
        "sum_bpass": np.zeros(nb, dtype=np.float64),
    }
    top_valid = 0
    outside_valid = 0
    with h5py.File(cat_file, "r") as cat:
        redshift = float(cat.attrs.get("Redshift", redshift_uv))
        n = int(cat["gid"].shape[0])
        has_outside = "Ndot_outside" in cat
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            gid = np.asarray(cat["gid"][start:stop], dtype=np.int64)
            ndot = np.asarray(cat["Ndot_int"][start:stop], dtype=np.float64)
            fesc = np.asarray(cat["f_esc"][start:stop], dtype=np.float64)
            ndot_out = np.asarray(cat["Ndot_outside"][start:stop], dtype=np.float64) if has_outside else 0.0
            ndot_int_corr = ndot + ndot_out
            ndot_esc_corr = F_ESC_CLOUD * (ndot * np.clip(fesc, 0.0, 1.0) + ndot_out)
            top_valid += add_rows_to_bins(gid, ndot_int_corr, ndot_esc_corr, luv_by_gid, ndot_bpass_by_gid, accum)
        if "outside_only" in cat:
            outside = cat["outside_only"]
            nout = int(outside["gid"].shape[0])
            for start in range(0, nout, chunk):
                stop = min(start + chunk, nout)
                outside_valid += add_rows_to_bins(
                    np.asarray(outside["gid"][start:stop], dtype=np.int64),
                    np.asarray(outside["Ndot_int_corr"][start:stop], dtype=np.float64),
                    np.asarray(outside["Ndot_esc_corr"][start:stop], dtype=np.float64),
                    luv_by_gid,
                    ndot_bpass_by_gid,
                    accum,
                )

    with np.errstate(divide="ignore", invalid="ignore"):
        fesc_muv = accum["sum_fesc"] / accum["count"]
        log_xiion = np.log10(accum["sum_int"] / accum["sum_lnu"])
        log_xiion_bpass = np.log10(accum["sum_bpass"] / accum["sum_lnu"])
        log_dndot_esc = np.log10(accum["sum_esc"] / volume / np.diff(MUV_EDGES))
        log_dndot_int = np.log10(accum["sum_int"] / volume / np.diff(MUV_EDGES))
        log_simmonds = simmonds2024_log_xiion(redshift, MUV_CENTERS)
        delta_simmonds = log_xiion - log_simmonds
    result = {
        "snap": np.asarray(snap, dtype=np.int32),
        "redshift": np.asarray(redshift, dtype=np.float64),
        "volume_cMpc3": np.asarray(volume, dtype=np.float64),
        "top_valid_muv_rows": np.asarray(top_valid, dtype=np.int64),
        "outside_valid_muv_rows": np.asarray(outside_valid, dtype=np.int64),
        "muv_edges": MUV_EDGES,
        "muv_centers": MUV_CENTERS,
        "count": accum["count"],
        "sum_fesc": accum["sum_fesc"],
        "sum_lnu": accum["sum_lnu"],
        "sum_int": accum["sum_int"],
        "sum_esc": accum["sum_esc"],
        "sum_bpass": accum["sum_bpass"],
        "fesc_muv": fesc_muv,
        "log_xiion": log_xiion,
        "log_xiion_bpass": log_xiion_bpass,
        "log_dndot_esc": log_dndot_esc,
        "log_dndot_int": log_dndot_int,
        "log_simmonds2024_xiion": log_simmonds,
        "delta_log_xiion_simmonds2024": delta_simmonds,
    }
    return result


def build_cache(snaps: list[int], chunk: int, force: bool) -> dict[str, np.ndarray]:
    path = cache_path()
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as data:
            cached_snaps = tuple(int(x) for x in data["snaps"])
            cached_version = int(data["cache_version"]) if "cache_version" in data else 0
            if cached_snaps == tuple(snaps) and cached_version == CACHE_VERSION:
                return {key: data[key] for key in data.files}
    rows = [accumulate_snapshot(snap, chunk) for snap in snaps]
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(snaps, dtype=np.int32),
        "available_muv_snaps": np.asarray(discover_muv_snaps(), dtype=np.int32),
        "available_lyc_dtm_snaps": np.asarray(discover_lyc_dtm_snaps(), dtype=np.int32),
        "muv_edges": MUV_EDGES,
        "muv_centers": MUV_CENTERS,
        "fesc_cloud": np.asarray(F_ESC_CLOUD, dtype=np.float64),
        "cache_version": np.asarray(CACHE_VERSION, dtype=np.int32),
    }
    keys = [
        "redshift",
        "volume_cMpc3",
        "top_valid_muv_rows",
        "outside_valid_muv_rows",
        "count",
        "sum_fesc",
        "sum_lnu",
        "sum_int",
        "sum_esc",
        "sum_bpass",
        "fesc_muv",
        "log_xiion",
        "log_xiion_bpass",
        "log_dndot_esc",
        "log_dndot_int",
        "log_simmonds2024_xiion",
        "delta_log_xiion_simmonds2024",
    ]
    for key in keys:
        payload[key] = np.asarray([row[key] for row in rows])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    print(f"[write] {path}", flush=True)
    return payload


def finite_for_plot(y: np.ndarray, count: np.ndarray, min_count: int) -> np.ndarray:
    return np.isfinite(y) & (count >= min_count)


def plot(payload: dict[str, np.ndarray], min_count: int) -> None:
    setup_style()
    cmap, norm = redshift_cmap_norm()
    z = np.asarray(payload["redshift"], dtype=np.float64)
    count = np.asarray(payload["count"], dtype=np.float64)
    x = np.asarray(payload["muv_centers"], dtype=np.float64)
    fig = plt.figure(figsize=(3.42, 5.55))
    fig.patch.set_facecolor(FIG_BG)
    panel_left = 0.185
    panel_right = 0.97
    panel_top = 0.90
    gs = fig.add_gridspec(
        3,
        1,
        height_ratios=(0.92, 1.0, 1.0),
        left=panel_left,
        right=panel_right,
        bottom=0.085,
        top=panel_top,
        hspace=0.0,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    for ax in axes:
        style_panel(ax)

    main_lw = 2.0
    sim_lw = 1.35
    marker_size = 4.4
    median_track: list[list[tuple[float, float, float]]] = [[], [], []]
    for i, zi in enumerate(z):
        color = cmap(norm(zi))
        muv50 = budget_median_muv(payload["sum_esc"][i], payload["muv_edges"])

        ok = finite_for_plot(payload["fesc_muv"][i], count[i], min_count)
        y0 = payload["fesc_muv"][i, ok]
        axes[0].plot(x[ok], y0, color=color, lw=main_lw, path_effects=line_outline(main_lw), zorder=3.0)

        ok = finite_for_plot(payload["log_dndot_esc"][i], count[i], min_count)
        y1 = 10.0 ** payload["log_dndot_esc"][i, ok]
        axes[1].plot(x[ok], y1, color=color, lw=main_lw, path_effects=line_outline(main_lw), zorder=3.0)

        ok = finite_for_plot(payload["log_xiion"][i], count[i], min_count)
        y2 = 10.0 ** payload["log_xiion"][i, ok]
        axes[2].plot(x[ok], y2, color=color, lw=main_lw, path_effects=line_outline(main_lw), zorder=3.0)
        sim = payload["log_simmonds2024_xiion"][i]
        sim_ok = ok & np.isfinite(sim)
        if np.any(sim_ok):
            axes[2].plot(x[sim_ok], 10.0 ** sim[sim_ok], color=color, lw=sim_lw, ls="--",
                         alpha=0.75, path_effects=line_outline(sim_lw, extra=0.45), zorder=2.8)

        # Escaped-budget median M_UV (same convention as M_UV^50 in
        # fig:muv_truncation), marked on each curve as a dot so the reader
        # sees at a glance where the population supplying the budget sits.
        if np.isfinite(muv50):
            for panel_idx, (ax, xarr, yarr) in enumerate((
                (axes[0], x[finite_for_plot(payload["fesc_muv"][i], count[i], min_count)], y0),
                (axes[1], x[finite_for_plot(payload["log_dndot_esc"][i], count[i], min_count)], y1),
                (axes[2], x[finite_for_plot(payload["log_xiion"][i], count[i], min_count)], y2),
            )):
                if xarr.size and xarr.min() <= muv50 <= xarr.max():
                    y_at = float(np.interp(muv50, xarr, yarr))
                    ax.plot(muv50, y_at, marker="o", ms=marker_size, color=color,
                            mec="white", mew=0.7, zorder=5.0)
                    median_track[panel_idx].append((zi, muv50, y_at))

    # Thin gray guide connecting the budget-median points across redshift, so
    # the drift of M_UV^50 reads as a trend rather than a scatter of dots.
    # Drawn after (so it sits UNDER the dots via zorder, not under the
    # z-ordered per-redshift curves it would otherwise need re-sorting for).
    for ax, points in zip(axes, median_track):
        if len(points) < 2:
            continue
        points = sorted(points, key=lambda p: p[0])
        muv50_track = [p[1] for p in points]
        y_track = [p[2] for p in points]
        # Dark grey rather than white: this track crosses blank panel
        # background between dots, where a white line needs an outline to
        # be visible at all, and the outline made it read as thicker than
        # intended. Grey is visible on its own, no outline needed.
        track_lw = 1.8
        ax.plot(muv50_track, y_track, color="0.6", lw=track_lw, alpha=0.95, zorder=6.0)

    axes[0].set_ylabel(r"$\langle f_{\rm esc}\rangle$")
    axes[1].set_ylabel(r"${\rm d}\dot n_{\rm esc}/{\rm d}M_{\rm UV}$")
    axes[2].set_ylabel(r"$\xi_{\rm ion}$ [Hz erg$^{-1}$]")
    axes[0].set_ylim(0.085, 0.185)
    axes[1].set_yscale("log")
    axes[2].set_yscale("log")
    axes[1].set_ylim(2.0e46, 3.0e50)
    axes[2].set_ylim(8.0e24, 1.3e27)
    axes[0].yaxis.set_major_locator(mticker.FixedLocator([0.10, 0.125, 0.15, 0.175]))
    axes[0].yaxis.set_minor_locator(mticker.MultipleLocator(0.0125))
    axes[1].yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=6))
    axes[1].yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=80))
    axes[2].yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=4))
    axes[2].yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=40))
    for ax in axes:
        # Faint on the left, bright on the right (reversed M_UV axis).
        ax.set_xlim(-12.0, -23.5)
        ax.xaxis.set_major_locator(mticker.MultipleLocator(2.0))
        ax.xaxis.set_minor_locator(mticker.MultipleLocator(0.5))
    for ax in axes[:-1]:
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(which="both", bottom=False, labelbottom=False)
    for ax in axes[1:]:
        ax.tick_params(which="both", top=False)
    axes[2].set_xlabel(r"$M_{\rm UV}$")
    axes[2].axhline(10.0**25.2, color="0.4", lw=0.9, ls=":", zorder=7.0)
    axes[2].legend(
        handles=[
            Line2D([0], [0], color="0.2", lw=main_lw, label="Lumina"),
            Line2D([0], [0], marker="o", ms=marker_size, mec="black", mew=0.7, markerfacecolor="0.6",
                   color="0.6", lw=1.8,
                   label=r"Budget median $M_{\rm UV}^{50}$"),
            Line2D([0], [0], color="0.2", lw=sim_lw, ls="--", label="Simmonds+24"),
            Line2D([0], [0], color="0.4", lw=0.9, ls=":", label=r"$\log\xi_{\rm ion}=25.2$"),
        ],
        # Upper right: with the reversed M_UV axis the bright end is on the
        # right, where xi_ion is lowest, so that corner is normally the
        # empty one, but with the full auto-discovered snapshot set the
        # Simmonds+24 dashed comparison lines now reach into it -- give the
        # legend its own background so it doesn't get crossed out.
        loc="upper right",
        ncol=2,
        # 2-column layout is wide enough at the panel's own fontsize to spill
        # past the left spine and cover the 1e27 tick label -- shrunk and
        # tightened until the 2-column box fits inside the axes.
        fontsize=9.3,
        columnspacing=0.7,
        handlelength=1.3,
        handletextpad=0.4,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
    )
    cax = fig.add_axes([panel_left, panel_top, panel_right - panel_left, 0.022])
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    cbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    fig.align_ylabels(axes)
    export_bbox = redshift_figure_bbox(fig, cbar)
    # Keep the last colorbar label inside the frame and trim only the right.
    from matplotlib.transforms import Bbox
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    export_bbox = Bbox.from_extents(export_bbox.x0, export_bbox.y0,
                                    tight.x1 + 0.025, export_bbox.y1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = OUT_DIR / f"fig_muv_xiion_observational_axis.{ext}"
        fig.savefig(out, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
        print(f"[write] {out}", flush=True)
    plt.close(fig)


def write_summary(payload: dict[str, np.ndarray], min_count: int) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "fig_muv_xiion_observational_axis_summary.txt"
    x = np.asarray(payload["muv_centers"], dtype=np.float64)
    lines = [
        "M_UV observational-axis LyC diagnostics",
        "source corrected_all: top-level Ndot_int+Ndot_outside plus outside_only rows",
        "M_UV from BPASS FoF-group 1500A luminosity, Gnedin+14 dust-attenuated (zero for z>=8)",
        "fesc_panel arithmetic mean of corrected fesc in each M_UV bin",
        "xi_ion uses catalog corrected intrinsic Ndot divided by BPASS Lnu",
        "Simmonds2024ELG (arXiv:2310.01112) fit: log10 xi_ion = 0.05 z + 0.11 M_UV + 27.33; calibrated at 3.9<=z<=8.9; other redshifts extrapolated",
        f"fesc_cloud {F_ESC_CLOUD:.6f}",
        f"min_count {min_count}",
        "snaps_used " + " ".join(f"{int(s):03d}" for s in np.asarray(payload["snaps"], dtype=np.int32)),
        "available_muv_snaps " + " ".join(f"{int(s):03d}" for s in np.asarray(payload["available_muv_snaps"], dtype=np.int32)),
        "available_lyc_dtm_snaps " + " ".join(f"{int(s):03d}" for s in np.asarray(payload["available_lyc_dtm_snaps"], dtype=np.int32)),
        "missing_muv_for_lyc_snaps "
        + " ".join(
            f"{int(s):03d}"
            for s in sorted(
                set(int(x) for x in np.asarray(payload["available_lyc_dtm_snaps"], dtype=np.int32))
                - set(int(x) for x in np.asarray(payload["available_muv_snaps"], dtype=np.int32))
            )
        ),
        "",
    ]
    for i, snap in enumerate(np.asarray(payload["snaps"], dtype=np.int32)):
        z = float(payload["redshift"][i])
        count = np.asarray(payload["count"][i], dtype=np.float64)
        ok = count >= min_count
        delta = np.asarray(payload["delta_log_xiion_simmonds2024"][i], dtype=np.float64)
        fesc = np.asarray(payload["fesc_muv"][i], dtype=np.float64)
        dnd = np.asarray(payload["log_dndot_esc"][i], dtype=np.float64)
        xi = np.asarray(payload["log_xiion"][i], dtype=np.float64)
        total_esc = float(np.nansum(payload["sum_esc"][i]))
        bright = ok & (x <= -20.0)
        faint = ok & (x > -18.0) & (x <= -16.0)
        lines.append(f"snap {snap:03d} z {z:.6f}")
        lines.append(f"  valid_muv_rows_top {int(payload['top_valid_muv_rows'][i])}")
        lines.append(f"  valid_muv_rows_outside {int(payload['outside_valid_muv_rows'][i])}")
        lines.append(f"  log10_total_esc_in_muv_bins {np.log10(total_esc):.6f}")
        if np.any(ok):
            weights = np.asarray(payload["sum_lnu"][i], dtype=np.float64)
            med_delta = float(np.nanmedian(delta[ok]))
            lum_delta = float(np.nansum(delta[ok] * weights[ok]) / np.nansum(weights[ok]))
            lines.append(f"  median_delta_logxi_vs_simmonds {med_delta:.6f}")
            lines.append(f"  Luv_weighted_delta_logxi_vs_simmonds {lum_delta:.6f}")
        for label, mask in (("bright_MUV_le_-20", bright), ("faint_-18_to_-16", faint)):
            if np.any(mask):
                esc_share = float(np.nansum(payload["sum_esc"][i, mask]) / total_esc) if total_esc > 0.0 else np.nan
                lines.append(
                    f"  {label} bins {int(np.count_nonzero(mask))} "
                    f"fesc_med {np.nanmedian(fesc[mask]):.6f} "
                    f"logxi_med {np.nanmedian(xi[mask]):.6f} "
                    f"logdndotesc_peak {np.nanmax(dnd[mask]):.6f} "
                    f"escaped_share {esc_share:.6f}"
                )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snaps",
        nargs="+",
        default=None,
        help="Snapshot numbers to plot, or 'auto' to use every available muv_*.hdf5 file. Default: auto.",
    )
    parser.add_argument("--chunk", type=int, default=1_000_000)
    parser.add_argument("--min-count", type=int, default=50)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.snaps is None or args.snaps == ["auto"]:
        have_ion = set(discover_lyc_dtm_snaps())
        snaps = [snap for snap in discover_muv_snaps() if snap in have_ion]
        # snap >= 122 (126/136) comes from the below-z=4.75 output tree, run
        # with a uniform UVB + self-shielding instead of UVB_OFF -- the
        # f_esc(M) relation inverts there (U-shape -> monotonic decline), so
        # auto-discovery must not silently fold them into the same
        # redshift-continuum colorbar as snap <= 121. Same exclusion as
        # plot_fig09c_fesc_distribution.py's SNAPS list.
        dropped = sorted(s for s in snaps if s > 121)
        if dropped:
            print(f"[skip] excluding below-z=4.75 UVB-tree snaps: {dropped}", flush=True)
        snaps = [s for s in snaps if s <= 121]
        unreliable = sorted(s for s in snaps if s in TEMP_UNRELIABLE_JOIN_SNAPS)
        if unreliable:
            print(f"[skip] excluding snaps with an unreliable muv/ion gid join "
                  f"(pending pipeline completion): {unreliable}", flush=True)
        snaps = [s for s in snaps if s not in TEMP_UNRELIABLE_JOIN_SNAPS]
    else:
        snaps = [int(snap) for snap in args.snaps]
    if not snaps:
        snaps = list(DEFAULT_SNAPS)
    payload = build_cache(snaps, int(args.chunk), bool(args.force))
    plot(payload, int(args.min_count))
    write_summary(payload, int(args.min_count))


if __name__ == "__main__":
    main()
