#!/usr/bin/env python3
"""Atlas-style LyC distributions versus stellar mass, halo mass, and SFR.

All three properties use one renderer: halo f_esc distributions above and
intrinsic/escaped Ndot distributions below, with one column per redshift.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator

import plot_mstar_ndot_redshift_sequence as base
import smith_plot_style as smith


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"

# 136 (z=4.0) dropped 2026-08-11: shared by fig08c/fig08d/fig08bcd, so this
# also removes it from fig08d and the (unreferenced) combined atlas.
ATLAS_SNAPS = (36, 57, 80, 121)
CHUNK_SIZE = 850_000
PHOTON_NORM = LogNorm(vmin=1.0e-2, vmax=10.0)
FESC_NORM = LogNorm(vmin=0.1, vmax=1000.0)
# 2026-08-20 (Aaron): the bottom decade of the f_esc panels held no data,
# so the floor moves up to use the space. Measured on the current caches,
# below 5e-3 sits 0.014% of the fig08c counts and 0.021% of fig08d's, both
# at z = 4.75 and zero at every other snapshot, and the 16th-percentile
# ridge bottoms out at 3.5e-2, an order of magnitude above the new floor.
FESC_FREQ_FLOOR = 5.0e-3
# 2026-08-22: try linear rather than log for the f_esc panel's y-axis. The
# heatmap and ridge data are unchanged either way, only the axis transform
# and its ticks/limits differ -- see the two branches in _draw_fesc_panel().
FESC_PANEL_LINEAR_YSCALE = True
# base.FESC_EDGES is log-spaced (built for the log axis), so on a linear
# y-axis its bins shrink toward nothing near f_esc = 0 and blow up near
# F_ESC_CLOUD -- cells go from slivers to slabs down a single column.
# Rebinned onto this linear grid instead (see _rebin_hist_to_edges()).
#
# 2026-08-22: step size solved so a cell here is the same physical size on
# the page as one in the Ndot panel below, not just square in isolation. The
# two rows are equal height (both panels of a 2-row subplots() grid), and
# share the same x-axis (0.10 dex columns), so matching cell height reduces
# to matching the fraction of each panel's own y-range one bin covers: the
# Ndot panel is log-scaled at 0.10 dex/bin over its ndot_edges' full dex
# span, so a bin here needs to cover the same fraction of the linear
# [0, F_ESC_CLOUD] range. Comes out to ~86 bins (step ~0.0021), the same
# count as the Ndot panel's own bins -- consistent with two equal-height
# panels needing equal bin counts to get equal bin heights.
_NDOT_DEX_SPAN = float(np.log10(base.NDOT_EDGES[-1] / base.NDOT_EDGES[0]))
LINEAR_FESC_EDGE_STEP = base.F_ESC_CLOUD * 0.10 / _NDOT_DEX_SPAN
LINEAR_FESC_EDGES = np.arange(0.0, base.F_ESC_CLOUD + 1.0e-9, LINEAR_FESC_EDGE_STEP)
# Tick positions and their labels are derived from one list, because they
# were previously written out twice and silently desynced when the floor
# moved: FixedFormatter assigns labels by index, so a four-label list left
# on three ticks relabelled 0.01/0.1/0.18 as 1e-3/1e-2/1e-1.
FESC_Y_TICKS = (1.0e-2, 1.0e-1, 0.18)


def _fesc_y_tick_labels() -> list[str]:
    out = []
    for t in FESC_Y_TICKS:
        if abs(t - base.F_ESC_CLOUD) < 1.0e-9:
            out.append(rf'${t:g}$')
        else:
            out.append(rf'$10^{{{int(round(np.log10(t)))}}}$')
    return out
# 2026-08-20: plotted at the caches' native resolution (0.10 dex in the
# property and in Ndot, 0.05 dex in f_esc). Raising FESC_FREQ_FLOOR
# stretched the same cells over more of the panel and they read as
# blocky. Coarsening only f_esc turns the sparse high-mass cells into
# thin horizontal slabs, so both axes go native together. Counts hold up,
# with a median of ~1060 per populated cell at z = 4.75 against ~2550 at
# the old binning.
ATLAS_X_COARSEN = 1
ATLAS_NDOT_COARSEN = 1
ATLAS_FESC_COARSEN = 1
COMBINED_MSTAR_COARSEN = base.ATLAS_MSTAR_COARSEN
COMBINED_NDOT_COARSEN = ATLAS_NDOT_COARSEN
COMBINED_FESC_COARSEN = ATLAS_FESC_COARSEN
ATLAS_NDOT_LABEL_TICKS = base.ATLAS_NDOT_LABEL_TICKS
DTM_COLOR = "#d62728"  # reverted to red -- 2026-08-11 request


@dataclass(frozen=True)
class PropertySpec:
    key: str
    dataset: str
    kind: str
    log_edges: np.ndarray
    xlabel: str
    out_stem: str
    plot_xmin: float | None = None

    @property
    def edges(self) -> np.ndarray:
        return 10.0**self.log_edges

    @property
    def centers(self) -> np.ndarray:
        return 10.0 ** (0.5 * (self.log_edges[:-1] + self.log_edges[1:]))


PROPERTIES = (
    PropertySpec(
        key="mhalo",
        dataset="M_200",
        kind="mass",
        log_edges=np.arange(9.0, 12.55, 0.10),
        xlabel=r"$M_{\rm halo}\ [{\rm M}_\odot]$",
        out_stem="fig08c_mhalo_ndot_density_atlas",
    ),
    PropertySpec(
        key="sfr",
        dataset="SFR_200",
        kind="positive",
        log_edges=np.arange(-4.0, 2.25, 0.10),
        xlabel=r"${\rm SFR}\ [{\rm M}_\odot\,{\rm yr}^{-1}]$",
        out_stem="fig08d_sfr_ndot_density_atlas",
        plot_xmin=1.0e-3,
    ),
)


def line_outline(lw: float, extra: float = 0.9, foreground: str = "black") -> list[pe.AbstractPathEffect]:
    return [pe.Stroke(linewidth=float(lw) + float(extra), foreground=foreground), pe.Normal()]


def catalog_path(snap: int, variant: str = "dtm") -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def redshift_label(z: float) -> str:
    return rf"$z={z:.2f}$"


def _rebin_hist_to_edges(hist: np.ndarray, old_edges: np.ndarray, new_edges: np.ndarray) -> np.ndarray:
    """Conservative regrid of a per-row histogram onto a different y binning.

    Assumes each old bin's count is spread uniformly across its own width
    (the standard flux-conserving rebin): builds the cumulative count at
    `old_edges` per row, linearly interpolates that cumulative curve at
    `new_edges`, and differences it back into counts. Total count per row is
    preserved up to whatever falls outside `old_edges`' own range.
    """
    old_edges = np.asarray(old_edges, dtype=float)
    new_edges = np.asarray(new_edges, dtype=float)
    cum_old = np.zeros((hist.shape[0], old_edges.size), dtype=np.float64)
    cum_old[:, 1:] = np.cumsum(hist, axis=1)
    cum_new = np.empty((hist.shape[0], new_edges.size), dtype=np.float64)
    for i in range(hist.shape[0]):
        cum_new[i] = np.interp(new_edges, old_edges, cum_old[i])
    return np.clip(np.diff(cum_new, axis=1), 0.0, None)


def percentile_ridge(hist2d: np.ndarray, y_centers: np.ndarray, min_count: float = 30.0) -> np.ndarray:
    out = np.full((hist2d.shape[0], 3), np.nan, dtype=np.float64)
    for i, row in enumerate(hist2d):
        n = float(np.sum(row))
        if n < min_count:
            continue
        cdf = np.cumsum(row) / n
        out[i] = np.interp([0.16, 0.50, 0.84], cdf, np.log10(y_centers))
    return 10.0**out


def property_values(handle: h5py.File, prop: PropertySpec, start: int, stop: int, mass_unit: float) -> np.ndarray:
    raw = np.asarray(handle[prop.dataset][start:stop], dtype=np.float64)
    if prop.kind == "mass":
        return raw * mass_unit
    return raw


def build_stats(prop: PropertySpec, force: bool = False) -> dict[int, dict[str, np.ndarray | float]]:
    cache_path = (
        ROOT
        / "figures"
        / "_intermediate_cache"
        / "modern_astrophysics_series"
        / f"property_density_atlas_{prop.key}_v2.npz"
    )
    stat_keys = ("hist_ndot", "hist_ndot_esc_dustfree", "hist_fesc_dustfree", "hist_ndot_esc_dust", "hist_fesc_dust")
    payload: dict[str, np.ndarray | float] = {}
    if cache_path.exists() and not force:
        with np.load(cache_path) as data:
            payload = {key: data[key] for key in data.files}

    stats: dict[int, dict[str, np.ndarray | float]] = {}
    for snap in ATLAS_SNAPS:
        if f"snap{snap:03d}_z" in payload:
            stats[snap] = {"z": float(payload[f"snap{snap:03d}_z"])}
            stats[snap].update({k: payload[f"snap{snap:03d}_{k}"] for k in stat_keys})
    missing = [snap for snap in ATLAS_SNAPS if snap not in stats]
    if not missing:
        print(f"[cache] {cache_path}", flush=True)
        return stats

    dirty = False
    x_edges = prop.edges
    for snap in missing:
        dust_path = catalog_path(snap, "dtm")
        dustfree_path = catalog_path(snap, "dustfree")
        if not dust_path.exists() or not dustfree_path.exists():
            continue

        hist_ndot = np.zeros((len(prop.centers), len(base.NDOT_CENTERS)), dtype=np.float64)
        hist_ndot_esc_dustfree = np.zeros_like(hist_ndot)
        hist_ndot_esc_dust = np.zeros_like(hist_ndot)
        hist_fesc_dustfree = np.zeros((len(prop.centers), len(base.FESC_CENTERS)), dtype=np.float64)
        hist_fesc_dust = np.zeros_like(hist_fesc_dustfree)
        z = 0.0

        for variant, path in (("dust", dust_path), ("dustfree", dustfree_path)):
            print(f"[read] {prop.key} snap{snap:03d} {variant}: {path}", flush=True)
            with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
                z = float(handle.attrs["Redshift"])
                h = float(handle.attrs["HubbleParam"])
                mass_unit = 1.0e10 / h
                n_total = int(handle["gid"].shape[0])
                for start in range(0, n_total, CHUNK_SIZE):
                    stop = min(start + CHUNK_SIZE, n_total)
                    if start and start % (CHUNK_SIZE * 8) == 0:
                        print(f"  snap{snap:03d} {prop.key} {variant}: {start:,}/{n_total:,}", flush=True)

                    x = property_values(handle, prop, start, stop, mass_unit)
                    ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
                    fesc = base.F_ESC_CLOUD * np.clip(
                        np.asarray(handle["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0
                    )
                    ndot_esc = ndot * fesc

                    valid_x = np.isfinite(x) & (x >= x_edges[0]) & (x < x_edges[-1])
                    active = valid_x & np.isfinite(ndot) & (ndot > 0.0)
                    escaped = active & np.isfinite(ndot_esc) & (ndot_esc > 0.0)
                    valid_fesc = active & np.isfinite(fesc) & (fesc > 0.0)

                    if variant == "dust":
                        if np.any(active):
                            hist_ndot += np.histogram2d(x[active], ndot[active], bins=[x_edges, base.NDOT_EDGES])[0]
                        if np.any(escaped):
                            hist_ndot_esc_dust += np.histogram2d(
                                x[escaped], ndot_esc[escaped], bins=[x_edges, base.NDOT_EDGES]
                            )[0]
                        if np.any(valid_fesc):
                            hist_fesc_dust += np.histogram2d(
                                x[valid_fesc], fesc[valid_fesc], bins=[x_edges, base.FESC_EDGES]
                            )[0]
                    else:
                        if np.any(escaped):
                            hist_ndot_esc_dustfree += np.histogram2d(
                                x[escaped], ndot_esc[escaped], bins=[x_edges, base.NDOT_EDGES]
                            )[0]
                        if np.any(valid_fesc):
                            hist_fesc_dustfree += np.histogram2d(
                                x[valid_fesc], fesc[valid_fesc], bins=[x_edges, base.FESC_EDGES]
                            )[0]

        stats[snap] = {
            "z": z,
            "hist_ndot": hist_ndot,
            "hist_ndot_esc_dustfree": hist_ndot_esc_dustfree,
            "hist_fesc_dustfree": hist_fesc_dustfree,
            "hist_ndot_esc_dust": hist_ndot_esc_dust,
            "hist_fesc_dust": hist_fesc_dust,
        }
        for key, value in stats[snap].items():
            payload[f"snap{snap:03d}_{key}"] = value
        dirty = True

    if not dirty:
        return stats
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f"{cache_path.stem}.tmp{cache_path.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(cache_path)
    print(f"[write] {cache_path}", flush=True)
    return stats


def _plot_atlas(snaps, entry_for_snap, xlabel: str, out_stem: str) -> Path:
    base.setup_style()
    # 2026-08-11: scoped override (not a change to base.setup_style(), which
    # other figures share) so the rendered text matches
    # fig_muv_xiion_observational_axis.pdf (12.39pt effective) once LaTeX
    # scales this PDF to \textwidth, not \columnwidth like that figure -- the
    # target size is the same, just reached via a different natural width.
    plt.rcParams.update(
        {
            "font.size": 12.93,
            "axes.labelsize": 13.54,
            "xtick.labelsize": 11.77,
            "ytick.labelsize": 11.77,
        }
    )
    ncols_fig = len(snaps)
    fig, axes = plt.subplots(2, ncols_fig, figsize=(8.05 * ncols_fig / 4, 3.55), sharex=True)
    int_mesh = None
    esc_mesh = None
    fesc_mesh = None
    ncols = axes.shape[1]

    for icol, snap in enumerate(snaps):
        entry = entry_for_snap(snap)
        axes[0, icol].set_title(redshift_label(float(entry["z"])), fontsize=12.65, pad=2.5)
        fesc_mesh = _draw_fesc_panel(axes[0, icol], entry, icol=icol, ncols=ncols)
        int_mesh, esc_mesh = _draw_ndot_panel(axes[1, icol], entry, icol=icol, ncols=ncols)

    # 2026-08-11: moved to the top-left panel, lower left corner (was
    # bottom-left panel/lower-left, before that lower-right, before that
    # upper-left-of-top-panel) -- the fesc panel's low-f_esc region is
    # mostly empty of heatmap density, so this corner has the most clear
    # space of anywhere tried so far. Swatches match the panels' lw=2.0/1.35
    # and outlined in the opposite color so "Intrinsic" (white) stays
    # legible against the white legend box.
    # Legend swatch keeps its black outline (unlike the panel lines below):
    # it sits on the white legend box itself, where a bare white line would
    # be invisible.
    axes[0, 0].plot([], [], color="white", lw=2.0, label="Intrinsic",
                    path_effects=line_outline(2.0, extra=1.0, foreground="black"))
    axes[0, 0].plot([], [], color="black", lw=2.0, label="Escaped",
                    path_effects=line_outline(2.0, extra=1.0, foreground="white"))
    axes[0, 0].plot([], [], color="0.15", lw=1.35, ls="--", label=r"$\pm\sigma$")
    axes[0, 0].plot([], [], color=DTM_COLOR, lw=2.0, ls=":", label="With dust")
    axes[0, 0].legend(loc="lower left", fontsize=9.42, handlelength=1.8, labelspacing=0.18,
                       frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

    axes[0, 0].set_ylabel(r"$\mathrm{Halo}\ \ f_{\rm esc}$")
    axes[1, 0].set_ylabel(r"$\mathrm{Halo}\ \ \dot{N}\ [{\rm s}^{-1}]$")
    for ax in axes[:, 1:].ravel():
        ax.set_yticklabels([])

    if not FESC_PANEL_LINEAR_YSCALE:
        # Only needed for the log axis: _draw_fesc_panel() already set the
        # right locator/formatter on every column when the axis is linear,
        # and reapplying _fesc_y_tick_labels() here (built for FESC_Y_TICKS)
        # against a different, 5-tick linear locator mismatched ticks to
        # labels by position -- e.g. "0.18" ended up on the 0.10 tick.
        axes[0, 0].yaxis.set_major_formatter(FixedFormatter(_fesc_y_tick_labels()))
    for ax in axes[0, 1:]:
        ax.set_yticklabels([])

    # bottom raised from 0.12 (2026-08-11): more clearance between the tick
    # labels and the shared x-label below them.
    fig.subplots_adjust(left=0.072, right=0.800, bottom=0.155, top=0.945, wspace=0.0, hspace=0.0)
    cb_x = axes[0, -1].get_position().x1
    cb_w = 0.008
    top_bbox = axes[0, -1].get_position()
    bottom_bbox = axes[1, -1].get_position()

    # 2026-08-11: one shared x-label, centered on the four data panels
    # (computed from their own bbox) rather than fig.supxlabel()'s default
    # x=0.5, which centers on the whole canvas -- with the colorbar strip
    # occupying the right ~20% of the figure, that pulled the label visibly
    # right of the panels it actually labels.
    panel_x0 = axes[-1, 0].get_position().x0
    panel_x1 = axes[-1, -1].get_position().x1
    fig.text(
        0.5 * (panel_x0 + panel_x1),
        0.015,
        xlabel,
        ha="center",
        va="bottom",
        fontsize=plt.rcParams["axes.labelsize"],
    )
    if fesc_mesh is not None:
        cax = fig.add_axes([cb_x, top_bbox.y0, cb_w, top_bbox.height])
        cb = fig.colorbar(fesc_mesh, cax=cax)
        cb.set_ticks([1.0, 10.0, 100.0])
        cb.set_ticklabels([r"$1$", r"$10$", r"$10^2$"])
    if int_mesh is not None:
        cax = fig.add_axes([cb_x, bottom_bbox.y0, cb_w, bottom_bbox.height])
        cb = fig.colorbar(int_mesh, cax=cax)
        cb.set_ticks([])
    if esc_mesh is not None:
        cax = fig.add_axes([cb_x + cb_w, bottom_bbox.y0, cb_w, bottom_bbox.height])
        cb = fig.colorbar(esc_mesh, cax=cax)
        cb.set_ticks([0.1, 1.0, 10.0])
        cb.set_ticklabels([r"$10^{-1}$", r"$1$", r"$10$"])
        cb.ax.yaxis.set_ticks_position("right")
        cb.ax.tick_params(labelleft=False, labelright=True)

    # The two rows have different density measures: dfesc and dlog10(Ndot).
    for bbox, label in ((top_bbox, "Frequency" if FESC_PANEL_LINEAR_YSCALE else r"Frequency [dex$^{-1}$]"),
                        (bottom_bbox, r"Frequency [dex$^{-1}$]")):
        fig.text(
            cb_x + 2 * cb_w + 0.065,
            0.5 * (bbox.y0 + bbox.y1),
            label,
            rotation=90,
            va="center",
            ha="center",
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{out_stem}.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def plot_property_atlas(prop: PropertySpec) -> Path:
    stats = build_stats(prop)
    snaps = [snap for snap in ATLAS_SNAPS if snap in stats]
    return _plot_atlas(
        snaps,
        lambda snap: _property_combined_entry(prop, stats, snap),
        prop.xlabel,
        prop.out_stem,
    )


def plot_mstar_atlas() -> Path:
    stats = base.load_stats(force=False)
    snaps = [snap for snap in ATLAS_SNAPS if f"snap{snap:03d}_z" in stats]
    return _plot_atlas(
        snaps,
        lambda snap: _mstar_combined_entry(stats, snap, mstar_coarsen=1),
        r"$M_\star\ [{\rm M}_\odot]$",
        "fig08b_mstar_ndot_density_atlas",
    )


def _mstar_combined_entry(
    stats: dict[str, np.ndarray],
    snap: int,
    mstar_coarsen: int = COMBINED_MSTAR_COARSEN,
) -> dict[str, np.ndarray | float]:
    mstar_groups = base.fixed_width_bin_groups(len(base.MSTAR_EDGES) - 1, mstar_coarsen)
    ndot_groups = base.fixed_width_bin_groups(len(base.NDOT_EDGES) - 1, COMBINED_NDOT_COARSEN)
    fesc_groups = base.fixed_width_bin_groups(len(base.FESC_EDGES) - 1, COMBINED_FESC_COARSEN)
    mstar_edges = base.grouped_edges(base.MSTAR_EDGES, mstar_groups)
    ndot_edges = base.grouped_edges(base.NDOT_EDGES, ndot_groups)
    fesc_edges = base.grouped_edges(base.FESC_EDGES, fesc_groups)
    return {
        "z": float(stats[f"snap{snap:03d}_z"]),
        "x_edges": mstar_edges,
        "x_centers": base.grouped_log_centers(mstar_edges),
        "ndot_edges": ndot_edges,
        "ndot_centers": base.grouped_log_centers(ndot_edges),
        "fesc_edges": fesc_edges,
        "fesc_centers": base.grouped_log_centers(fesc_edges),
        "xlim_min": float(mstar_edges[0]),
        "hist_fesc": base.sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_fesc_dustfree_hist2d"], dtype=float),
            mstar_groups,
            fesc_groups,
        ),
        "hist_fesc_dust": base.sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_fesc_hist2d"], dtype=float),
            mstar_groups,
            fesc_groups,
        ),
        "hist_ndot": base.sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_ndot_hist2d"], dtype=float),
            mstar_groups,
            ndot_groups,
        ),
        "hist_ndot_esc": base.sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_ndot_esc_dustfree_hist2d"], dtype=float),
            mstar_groups,
            ndot_groups,
        ),
        "hist_ndot_esc_dust": base.sum_2d_groups(
            np.asarray(stats[f"snap{snap:03d}_mstar_ndot_esc_hist2d"], dtype=float),
            mstar_groups,
            ndot_groups,
        ),
        "smooth_fesc_display": False,
        "smooth_ndot_display": True,
    }


def _property_combined_entry(
    prop: PropertySpec,
    stats: dict[int, dict[str, np.ndarray | float]],
    snap: int,
) -> dict[str, np.ndarray | float]:
    x_groups = base.fixed_width_bin_groups(len(prop.edges) - 1, ATLAS_X_COARSEN)
    ndot_groups = base.fixed_width_bin_groups(len(base.NDOT_EDGES) - 1, ATLAS_NDOT_COARSEN)
    fesc_groups = base.fixed_width_bin_groups(len(base.FESC_EDGES) - 1, ATLAS_FESC_COARSEN)
    x_edges = base.grouped_edges(prop.edges, x_groups)
    ndot_edges = base.grouped_edges(base.NDOT_EDGES, ndot_groups)
    fesc_edges = base.grouped_edges(base.FESC_EDGES, fesc_groups)
    return {
        "z": float(stats[snap]["z"]),
        "x_edges": x_edges,
        "x_centers": base.grouped_log_centers(x_edges),
        "ndot_edges": ndot_edges,
        "ndot_centers": base.grouped_log_centers(ndot_edges),
        "fesc_edges": fesc_edges,
        "fesc_centers": base.grouped_log_centers(fesc_edges),
        "xlim_min": prop.plot_xmin or float(x_edges[0]),
        "hist_fesc": base.sum_2d_groups(
            np.asarray(stats[snap]["hist_fesc_dustfree"], dtype=float), x_groups, fesc_groups
        ),
        "hist_fesc_dust": base.sum_2d_groups(
            np.asarray(stats[snap]["hist_fesc_dust"], dtype=float), x_groups, fesc_groups
        ),
        "hist_ndot": base.sum_2d_groups(np.asarray(stats[snap]["hist_ndot"], dtype=float), x_groups, ndot_groups),
        "hist_ndot_esc": base.sum_2d_groups(
            np.asarray(stats[snap]["hist_ndot_esc_dustfree"], dtype=float),
            x_groups,
            ndot_groups,
        ),
        "hist_ndot_esc_dust": base.sum_2d_groups(
            np.asarray(stats[snap]["hist_ndot_esc_dust"], dtype=float),
            x_groups,
            ndot_groups,
        ),
        "smooth_fesc_display": False,
        "smooth_ndot_display": False,
    }


def _draw_fesc_panel(
    ax: plt.Axes,
    entry: dict[str, np.ndarray | float],
    *,
    icol: int,
    ncols: int,
) -> plt.collections.QuadMesh:
    x_edges = np.asarray(entry["x_edges"], dtype=float)
    x_centers = np.asarray(entry["x_centers"], dtype=float)
    xlim_min = float(entry.get("xlim_min", x_edges[0]))
    fesc_edges = np.asarray(entry["fesc_edges"], dtype=float)
    fesc_centers = np.asarray(entry["fesc_centers"], dtype=float)
    hist = np.asarray(entry["hist_fesc"], dtype=float)
    orig_fesc_edges = fesc_edges
    if FESC_PANEL_LINEAR_YSCALE:
        hist = _rebin_hist_to_edges(hist, fesc_edges, LINEAR_FESC_EDGES)
        fesc_edges = LINEAR_FESC_EDGES
        fesc_centers = 0.5 * (fesc_edges[:-1] + fesc_edges[1:])
    if bool(entry.get("smooth_fesc_display", False)):
        freq = base.smoothed_row_frequency_from_counts(hist)
    else:
        row_sum = np.sum(hist, axis=1, keepdims=True)
        freq = np.divide(hist, row_sum, out=np.zeros_like(hist), where=row_sum > 0.0)
    widths = np.diff(fesc_edges if FESC_PANEL_LINEAR_YSCALE else np.log10(fesc_edges))
    freq = freq / widths[None, :]
    masked = np.ma.masked_where(freq.T <= 0.0, freq.T)
    mesh = ax.pcolormesh(
        x_edges,
        fesc_edges,
        masked,
        cmap="Blues",
        norm=FESC_NORM,
        shading="auto",
        rasterized=True,
    )
    smooth_display = bool(entry.get("smooth_fesc_display", False))
    if smooth_display:
        ridge = base.smooth_ridge_log(base.percentile_ridge(hist, fesc_centers, min_count=base.ATLAS_RIDGE_MIN_COUNT))
    else:
        ridge = percentile_ridge(hist, fesc_centers)
    ok = np.isfinite(ridge[:, 1]) & (ridge[:, 1] > 0)
    # 2026-08-27: black outline dropped per request -- read as a bulky
    # double-edged band rather than a clean white line. Widths matched to
    # fig_muv_xiion_observational_axis.pdf (main_lw=2.0, sim_lw=1.35).
    ax.plot(x_centers[ok], ridge[ok, 1], color="white", lw=2.0)
    ax.plot(x_centers[ok], ridge[ok, 0], color="white", lw=1.35, ls="--")
    ax.plot(x_centers[ok], ridge[ok, 2], color="white", lw=1.35, ls="--")

    hist_dust = entry.get("hist_fesc_dust")
    if hist_dust is not None:
        hist_dust = np.asarray(hist_dust, dtype=float)
        if FESC_PANEL_LINEAR_YSCALE:
            hist_dust = _rebin_hist_to_edges(hist_dust, orig_fesc_edges, LINEAR_FESC_EDGES)
        if smooth_display:
            ridge_dust = base.smooth_ridge_log(
                base.percentile_ridge(hist_dust, fesc_centers, min_count=base.ATLAS_RIDGE_MIN_COUNT)
            )
        else:
            ridge_dust = percentile_ridge(hist_dust, fesc_centers)
        ok_dust = np.isfinite(ridge_dust[:, 1]) & (ridge_dust[:, 1] > 0)
        # 2026-08-11: widened to fig_muv_xiion's main_lw=2.0/sim_lw=1.35 so
        # the DTM comparison reads clearly; red swapped for gray (DTM_COLOR)
        # per request.
        ax.plot(x_centers[ok_dust], ridge_dust[ok_dust, 1], color=DTM_COLOR, lw=2.0, ls=":")
        ok_dust_lo = np.isfinite(ridge_dust[:, 0]) & (ridge_dust[:, 0] > 0)
        ok_dust_hi = np.isfinite(ridge_dust[:, 2]) & (ridge_dust[:, 2] > 0)
        ax.plot(x_centers[ok_dust_lo], ridge_dust[ok_dust_lo, 0], color=DTM_COLOR, lw=1.35, ls=":")
        ax.plot(x_centers[ok_dust_hi], ridge_dust[ok_dust_hi, 2], color=DTM_COLOR, lw=1.35, ls=":")

    ax.axhline(base.F_ESC_CLOUD, color="0.25", lw=0.55, ls="--", alpha=0.85)
    ax.set_xscale("log")
    ax.set_xlim(xlim_min, x_edges[-1])
    x_ticks = base.decade_ticks(xlim_min, x_edges[-1])
    if FESC_PANEL_LINEAR_YSCALE:
        # Same heatmap and ridge curves as the log branch below, just a
        # linear y-axis instead. No FESC_FREQ_FLOOR needed here: a linear
        # axis already gives the near-zero end little room on its own,
        # rather than the log axis's dead decade that FESC_FREQ_FLOOR was
        # cut in for.
        ax.set_yscale("linear")
        ax.set_ylim(0.0, base.F_ESC_CLOUD)
        base.apply_log_tick_style(
            ax,
            x_major_ticks=x_ticks,
            x_label_ticks=base.sparse_label_ticks(x_ticks),
            hide_first_x=icol > 0,
            hide_last_x=icol < ncols - 1,
            skip_y=True,
        )
        linear_ticks = [0.0, 0.05, 0.10, 0.15, base.F_ESC_CLOUD]
        ax.yaxis.set_major_locator(FixedLocator(linear_ticks))
        ax.yaxis.set_minor_locator(MultipleLocator(0.01))
        ax.yaxis.set_major_formatter(FixedFormatter(
            ["0" if t < 1.0e-9 else f"{t:g}" for t in linear_ticks]
        ))
    else:
        ax.set_yscale("log")
        # Top capped at F_ESC_CLOUD (0.18): fesc_edges[-1] pads past it
        # (~0.224) to hold the last histogram bin, leaving dead space above
        # the physical ceiling.
        ax.set_ylim(max(fesc_edges[0], FESC_FREQ_FLOOR), base.F_ESC_CLOUD)
        base.apply_log_tick_style(
            ax,
            x_major_ticks=x_ticks,
            x_label_ticks=base.sparse_label_ticks(x_ticks),
            y_major_ticks=list(FESC_Y_TICKS),
            hide_first_x=icol > 0,
            hide_last_x=icol < ncols - 1,
        )
    return mesh


def _draw_ndot_panel(
    ax: plt.Axes,
    entry: dict[str, np.ndarray | float],
    *,
    icol: int,
    ncols: int,
) -> tuple[plt.collections.QuadMesh, plt.collections.QuadMesh]:
    x_edges = np.asarray(entry["x_edges"], dtype=float)
    x_centers = np.asarray(entry["x_centers"], dtype=float)
    xlim_min = float(entry.get("xlim_min", x_edges[0]))
    ndot_edges = np.asarray(entry["ndot_edges"], dtype=float)
    ndot_centers = np.asarray(entry["ndot_centers"], dtype=float)
    hist_int = np.asarray(entry["hist_ndot"], dtype=float)
    hist_esc = np.asarray(entry["hist_ndot_esc"], dtype=float)
    if bool(entry.get("smooth_ndot_display", False)):
        int_freq = base.smoothed_row_frequency_from_counts(hist_int)
        esc_freq = base.smoothed_row_frequency_from_counts(hist_esc)
    else:
        int_sum = np.sum(hist_int, axis=1, keepdims=True)
        esc_sum = np.sum(hist_esc, axis=1, keepdims=True)
        int_freq = np.divide(hist_int, int_sum, out=np.zeros_like(hist_int), where=int_sum > 0.0)
        esc_freq = np.divide(hist_esc, esc_sum, out=np.zeros_like(hist_esc), where=esc_sum > 0.0)
    widths = np.diff(np.log10(ndot_edges))[None, :]
    int_mask = int_freq < 1.0e-3
    esc_mask = esc_freq < 1.0e-3
    int_freq = int_freq / widths
    esc_freq = esc_freq / widths
    int_mesh = ax.pcolormesh(
        x_edges,
        ndot_edges,
        np.ma.masked_where(int_mask.T, int_freq.T),
        cmap="YlOrRd",
        norm=PHOTON_NORM,
        shading="auto",
        rasterized=True,
        alpha=0.58,
    )
    esc_mesh = ax.pcolormesh(
        x_edges,
        ndot_edges,
        np.ma.masked_where(esc_mask.T, esc_freq.T),
        cmap="PuBuGn",
        norm=PHOTON_NORM,
        shading="auto",
        rasterized=True,
        alpha=0.58,
    )
    smooth_display = bool(entry.get("smooth_ndot_display", False))
    # 2026-08-11: intrinsic switched black -> white (matches the fesc panel's
    # convention above) and escaped switched blue -> black, outlined in white
    # to stay legible against the YlOrRd/PuBuGn mesh.
    # 2026-08-27: the white intrinsic line's own black outline dropped per
    # request -- read as a bulky double-edged band rather than a clean line.
    for hist, color, outline in ((hist_int, "white", None), (hist_esc, "black", "white")):
        if smooth_display:
            ridge = base.smooth_ridge_log(
                base.percentile_ridge(hist, ndot_centers, min_count=base.ATLAS_RIDGE_MIN_COUNT)
            )
        else:
            ridge = percentile_ridge(hist, ndot_centers)
        ok = np.isfinite(ridge[:, 1]) & (ridge[:, 1] > 0)
        pe_main = line_outline(2.0, extra=1.0, foreground=outline) if outline else None
        pe_sigma = line_outline(1.35, extra=0.7, foreground=outline) if outline else None
        ax.plot(x_centers[ok], ridge[ok, 1], color=color, lw=2.0, path_effects=pe_main)
        ax.plot(x_centers[ok], ridge[ok, 0], color=color, lw=1.35, ls="--", path_effects=pe_sigma)
        ax.plot(x_centers[ok], ridge[ok, 2], color=color, lw=1.35, ls="--", path_effects=pe_sigma)

    hist_esc_dust = entry.get("hist_ndot_esc_dust")
    if hist_esc_dust is not None:
        hist_esc_dust = np.asarray(hist_esc_dust, dtype=float)
        if smooth_display:
            ridge_dust = base.smooth_ridge_log(
                base.percentile_ridge(hist_esc_dust, ndot_centers, min_count=base.ATLAS_RIDGE_MIN_COUNT)
            )
        else:
            ridge_dust = percentile_ridge(hist_esc_dust, ndot_centers)
        ok_dust = np.isfinite(ridge_dust[:, 1]) & (ridge_dust[:, 1] > 0)
        # 2026-08-11: widened to fig_muv_xiion's main_lw=2.0/sim_lw=1.35,
        # matching the fesc panel's DTM line above; red swapped for gray.
        ax.plot(x_centers[ok_dust], ridge_dust[ok_dust, 1], color=DTM_COLOR, lw=2.0, ls=":")
        ok_dust_lo = np.isfinite(ridge_dust[:, 0]) & (ridge_dust[:, 0] > 0)
        ok_dust_hi = np.isfinite(ridge_dust[:, 2]) & (ridge_dust[:, 2] > 0)
        ax.plot(x_centers[ok_dust_lo], ridge_dust[ok_dust_lo, 0], color=DTM_COLOR, lw=1.35, ls=":")
        ax.plot(x_centers[ok_dust_hi], ridge_dust[ok_dust_hi, 2], color=DTM_COLOR, lw=1.35, ls=":")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xlim_min, x_edges[-1])
    ax.set_ylim(ndot_edges[0], ndot_edges[-1])
    x_ticks = base.decade_ticks(xlim_min, x_edges[-1])
    base.apply_log_tick_style(
        ax,
        x_major_ticks=x_ticks,
        x_label_ticks=base.sparse_label_ticks(x_ticks),
        y_major_ticks=base.decade_ticks(ndot_edges[0], ndot_edges[-1]),
        y_formatter=base.edge_suppressed_log_formatter(
            base.decade_ticks(ndot_edges[0], ndot_edges[-1]),
            show_only=ATLAS_NDOT_LABEL_TICKS,
        ),
        hide_first_x=icol > 0,
        hide_last_x=icol < ncols - 1,
    )
    return int_mesh, esc_mesh


def plot_combined_property_ndot_atlas() -> Path:
    base.setup_style()
    mstar_stats = base.load_stats(force=False)
    mhalo_prop, sfr_prop = PROPERTIES
    property_stats = {
        mhalo_prop.key: build_stats(mhalo_prop),
        sfr_prop.key: build_stats(sfr_prop),
    }
    snaps = [snap for snap in ATLAS_SNAPS if f"snap{snap:03d}_z" in mstar_stats]
    ncols = len(snaps)
    rows = (
        ("mstar", r"$M_\star\ [{\rm M}_\odot]$", None),
        ("mhalo", mhalo_prop.xlabel, mhalo_prop),
        ("sfr", sfr_prop.xlabel, sfr_prop),
    )

    fig = plt.figure(figsize=(8.05, 8.35))
    outer = GridSpec(3, 1, figure=fig, hspace=0.155)
    axes = np.empty((6, ncols), dtype=object)
    for block in range(3):
        inner = GridSpecFromSubplotSpec(2, ncols, subplot_spec=outer[block], wspace=0.0, hspace=0.0)
        for row in range(2):
            for col in range(ncols):
                axes[2 * block + row, col] = fig.add_subplot(inner[row, col])
    fesc_mesh = None
    int_mesh = None
    esc_mesh = None

    for col, snap in enumerate(snaps):
        entries: dict[str, dict[str, np.ndarray | float]] = {
            "mstar": _mstar_combined_entry(mstar_stats, snap),
            "mhalo": _property_combined_entry(mhalo_prop, property_stats["mhalo"], snap),
            "sfr": _property_combined_entry(sfr_prop, property_stats["sfr"], snap),
        }
        axes[0, col].set_title(redshift_label(float(entries["mstar"]["z"])), fontsize=8.6, pad=2.2)
        for block, (key, xlabel, _prop) in enumerate(rows):
            fesc_ax = axes[2 * block, col]
            ndot_ax = axes[2 * block + 1, col]
            fesc_mesh = _draw_fesc_panel(fesc_ax, entries[key], icol=col, ncols=ncols)
            int_mesh, esc_mesh = _draw_ndot_panel(ndot_ax, entries[key], icol=col, ncols=ncols)
            fesc_ax.tick_params(labelbottom=False)
            ndot_ax.set_xlabel(xlabel)
            if col > 0:
                fesc_ax.set_yticklabels([])
                ndot_ax.set_yticklabels([])

    for row in (0, 2, 4):
        axes[row, 0].set_ylabel(r"Halo $f_{\mathrm{esc}}$")
        if not FESC_PANEL_LINEAR_YSCALE:
            # See the matching guard in plot_property_atlas(): this
            # formatter is built for FESC_Y_TICKS and only matches the log
            # axis's locator.
            axes[row, 0].yaxis.set_major_formatter(
                FixedFormatter(_fesc_y_tick_labels())
            )
    for row in (1, 3, 5):
        axes[row, 0].set_ylabel(r"Halo $\dot{N}\ [{\rm s}^{-1}]$")

    axes[5, 0].legend(
        handles=[
            Line2D([0], [0], color="black", lw=1.08, label="Intrinsic"),
            Line2D([0], [0], color="#0057ff", lw=1.08, label="Escaped (dust-free)"),
            Line2D([0], [0], color="0.15", lw=0.72, ls="--", label=r"16--84%"),
            Line2D([0], [0], color="#d62728", lw=0.85, ls=":", label="With dust"),
        ],
        loc="lower right",
        fontsize=6.2,
        handlelength=1.7,
        labelspacing=0.16,
    )

    fig.subplots_adjust(left=0.072, right=0.805, bottom=0.065, top=0.965)
    cb_x = axes[0, -1].get_position().x1
    cb_w = 0.006

    if fesc_mesh is not None:
        top = axes[0, -1].get_position().y1
        bottom = axes[4, -1].get_position().y0
        cax = fig.add_axes([cb_x, bottom, cb_w, top - bottom])
        cb = fig.colorbar(fesc_mesh, cax=cax)
        cb.set_ticks([1.0, 10.0, 100.0])
        cb.set_ticklabels([r"$1$", r"$10$", r"$10^2$"])
        cb.set_label("Frequency" if FESC_PANEL_LINEAR_YSCALE else r"Frequency [dex$^{-1}$]")
    if int_mesh is not None:
        top = axes[1, -1].get_position().y1
        bottom = axes[5, -1].get_position().y0
        cax = fig.add_axes([cb_x + cb_w + 0.002, bottom, cb_w, top - bottom])
        cb = fig.colorbar(int_mesh, cax=cax)
        cb.set_ticks([])
    if esc_mesh is not None:
        top = axes[1, -1].get_position().y1
        bottom = axes[5, -1].get_position().y0
        cax = fig.add_axes([cb_x + 2 * cb_w + 0.002, bottom, cb_w, top - bottom])
        cb = fig.colorbar(esc_mesh, cax=cax)
        cb.ax.yaxis.set_ticks_position("right")
        cb.ax.tick_params(labelleft=False, labelright=True)
        cb.set_ticks([0.1, 1.0, 10.0])
        cb.set_label(r"Frequency [dex$^{-1}$]")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig08bcd_property_ndot_density_atlas.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    return out


def main() -> None:
    plot_mstar_atlas()
    for prop in PROPERTIES:
        plot_property_atlas(prop)
    plot_combined_property_ndot_atlas()


if __name__ == "__main__":
    main()
