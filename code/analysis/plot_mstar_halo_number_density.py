#!/usr/bin/env python3
"""Stellar-mass-selected halo number density from merged LyC catalogs."""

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

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, NullLocator

from lyc_plot_style import REDSHIFT_TICKS, redshift_cmap_norm
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox
from lyc_completeness import (
    paper_completeness_colorbar,
    COMPLETENESS_LEVEL,
    alpha_ramp_cmap,
    load_selection_completeness,
)


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

try:
    from config import get_simpath
except Exception:
    get_simpath = None


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "mstar_halo_number_density_parttype4mstar_no086_v1_dustfree_all15.npz"

# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added now that it has been merged and cleared
# the same completeness check (0.85 star-proxy ratio).
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
CHUNK_SIZE = 900_000
FOF_GROUP_READ_SPAN = 2_000_000

REDSHIFT_COLOR_ANCHORS = {
    24: (15.02, "#6a3d9a"),
    36: (11.93, "#3182bd"),
    48: (10.01, "#00a1a7"),
    57: (8.90, "#2f9e44"),
    74: (7.46, "#84af25"),
    80: (6.99, "#d89c27"),
    92: (6.29, "#cf4c2a"),
    97: (5.99, "#c44c24"),
    121: (4.752953726828305, "#111111"),
}
LOGMSTAR_EDGES = np.arange(5.5, 11.35, 0.15)
LOGMSTAR_CENTERS = 0.5 * (LOGMSTAR_EDGES[:-1] + LOGMSTAR_EDGES[1:])
MSTAR_EDGES = 10.0**LOGMSTAR_EDGES
MSTAR_CENTERS = 10.0**LOGMSTAR_CENTERS
LOGMHALO_EDGES = np.arange(7.5, 13.35, 0.15)
LOGMHALO_CENTERS = 0.5 * (LOGMHALO_EDGES[:-1] + LOGMHALO_EDGES[1:])
MHALO_EDGES = 10.0**LOGMHALO_EDGES
MHALO_CENTERS = 10.0**LOGMHALO_CENTERS

FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
TEXT_FG = "black"
OUTSIDE_TEXT = "black"
SPINE_COLOR = "black"
LINE_EDGE = "white"
LINE_FX_EXTRA = 0.75

# Completeness shading.  Same convention as Fig. 5: a white panel shaded
# charcoal where the halo selection is incomplete, so the figure is mostly
# white and darkens towards the low-mass end on the left.  The ramp runs from
# charcoal at C = 0 to the panel colour at C = 1, which leaves the complete
# part of the panel untouched.  The inset colorbar carries the same ramp so
# the direction is unambiguous.
COMPLETENESS_FOG = "#000000"
COMPLETENESS_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "lumina_completeness_charcoal",
    [COMPLETENESS_FOG, PANEL_BG],
)
COMPLETENESS_NORM = mcolors.Normalize(vmin=0.0, vmax=1.0)
COMPLETENESS_ALPHA = 1.0
COMPLETENESS_LINE_COLOR = "#1a1a1a"

# The ramp is split at the COMPLETENESS_LEVEL mass: behind the curves where the
# sample is complete, in front of them where it is not, so the unreliable
# low-mass end sits under the shading.  The front layer fades by opacity rather
# than towards the panel colour, otherwise a constant alpha would dim the
# curves just as hard at C = 0.9 as at C = 0 and leave a step at the split.
COMPLETENESS_ZORDER_BEHIND = 0.05
COMPLETENESS_ZORDER_FRONT = 2.6
COMPLETENESS_CBAR_FG = TEXT_FG
# Floated clear of the axis so the stub does not read as another minor tick.
COMPLETENESS_MARK_SPAN = (0.0, 0.235)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            # 2026-08-11: sized so that the rendered text matches fig06c once
            # LaTeX scales this PDF to \columnwidth. See the note in
            # plot_property_escape_sweep_grid.py's setup_style().
            "font.size": 12.1,
            "axes.labelsize": 13.0,
            "xtick.labelsize": 11.1,
            "ytick.labelsize": 11.1,
            "legend.fontsize": 10.1,
            "axes.linewidth": 1.15,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def line_outline(lw: float, extra: float = LINE_FX_EXTRA) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
        pe.Normal(),
    ]


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def fof_path(snap: int) -> Path | None:
    if get_simpath is None:
        return None
    path = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    return path if path.exists() else None


def box_volume_cmpc3(handle: h5py.File) -> float:
    box = float(handle.attrs.get("BoxSize", 500_000.0))
    h = float(handle.attrs.get("HubbleParam", 1.0))
    side = box / 1000.0 / h
    return float(side**3)


def read_group_mstar_raw(group_mass_type: h5py.Dataset, gids: np.ndarray) -> np.ndarray:
    gids = np.asarray(gids, dtype=np.int64)
    out = np.zeros(gids.size, dtype=np.float64)
    if gids.size == 0:
        return out

    n_group = int(group_mass_type.shape[0])
    valid = (gids >= 0) & (gids < n_group)
    if not np.any(valid):
        return out

    ids = gids[valid]
    order = np.argsort(ids)
    ids_sorted = ids[order]
    vals_sorted = np.zeros(ids_sorted.size, dtype=np.float64)

    pos = 0
    while pos < ids_sorted.size:
        span_start = int(ids_sorted[pos])
        span_stop = min(span_start + FOF_GROUP_READ_SPAN, n_group)
        pos_stop = int(np.searchsorted(ids_sorted, span_stop, side="left"))
        block = np.asarray(group_mass_type[span_start:span_stop, 4], dtype=np.float64)
        vals_sorted[pos:pos_stop] = block[ids_sorted[pos:pos_stop] - span_start]
        pos = pos_stop

    vals = np.empty_like(vals_sorted)
    vals[order] = vals_sorted
    out[valid] = vals
    return out


def build_star_minit_lookup(handle: h5py.File, snap: int) -> tuple[np.ndarray, np.ndarray] | None:
    required = ("stars/gid", "stars/offset", "stars/m_init_star")
    if not all(key in handle for key in required):
        return None

    print(f"[snap {snap:03d}] building stars/m_init fallback lookup", flush=True)
    star_gid = np.asarray(handle["stars/gid"][:], dtype=np.int64)
    offset = np.asarray(handle["stars/offset"][:], dtype=np.int64)
    if star_gid.size == 0 or offset.size != star_gid.size + 1:
        return None

    m_init = np.asarray(handle["stars/m_init_star"][:], dtype=np.float64)
    lengths = np.diff(offset)
    mass = np.zeros(star_gid.size, dtype=np.float64)
    nonempty = lengths > 0
    if np.any(nonempty):
        starts = offset[:-1][nonempty]
        mass[nonempty] = np.add.reduceat(m_init, starts)[: np.count_nonzero(nonempty)]

    order = np.argsort(star_gid)
    return star_gid[order], mass[order]


def read_star_minit_msun(
    lookup: tuple[np.ndarray, np.ndarray] | None,
    gids: np.ndarray,
) -> np.ndarray:
    gids = np.asarray(gids, dtype=np.int64)
    out = np.zeros(gids.size, dtype=np.float64)
    if lookup is None or gids.size == 0:
        return out

    star_gid, star_mass = lookup
    pos = np.searchsorted(star_gid, gids)
    in_range = pos < star_gid.size
    found = np.zeros(gids.size, dtype=bool)
    found[in_range] = star_gid[pos[in_range]] == gids[in_range]
    if np.any(found):
        out[found] = star_mass[pos[found]]
    return out


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logmstar_edges": LOGMSTAR_EDGES,
        "logmstar_centers": LOGMSTAR_CENTERS,
        "mstar_edges": MSTAR_EDGES,
        "mstar_centers": MSTAR_CENTERS,
        "logmhalo_edges": LOGMHALO_EDGES,
        "logmhalo_centers": LOGMHALO_CENTERS,
        "mhalo_edges": MHALO_EDGES,
        "mhalo_centers": MHALO_CENTERS,
    }

    for snap in SNAPS:
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] snap{snap:03d}: missing {path}", flush=True)
            continue

        print(f"[read] snap{snap:03d} {path}", flush=True)
        count_total = np.zeros(len(MSTAR_CENTERS), dtype=np.float64)
        count_halo = np.zeros(len(MHALO_CENTERS), dtype=np.float64)
        n_positive_catalog = 0
        n_positive_halo = 0
        n_repaired_group = 0
        n_repaired_stars = 0
        n_unresolved = 0
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            volume = box_volume_cmpc3(handle)
            n_total = int(handle["M_stars"].shape[0])

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mstar = np.asarray(handle["M_stars"][start:stop], dtype=np.float64) * mass_unit
                mhalo = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * mass_unit
                good_catalog = np.isfinite(mstar) & (mstar > 0.0)
                good_halo = np.isfinite(mhalo) & (mhalo > 0.0)
                n_positive_catalog += int(np.count_nonzero(good_catalog))
                n_positive_halo += int(np.count_nonzero(good_halo))

                valid = np.isfinite(mstar) & (mstar > 0.0)
                n_unresolved += int(np.count_nonzero(~valid))
                valid &= (mstar >= MSTAR_EDGES[0]) & (mstar < MSTAR_EDGES[-1])
                if np.any(valid):
                    count_total += np.histogram(mstar[valid], bins=MSTAR_EDGES)[0]
                halo_valid = good_halo & (mhalo >= MHALO_EDGES[0]) & (mhalo < MHALO_EDGES[-1])
                if np.any(halo_valid):
                    count_halo += np.histogram(mhalo[halo_valid], bins=MHALO_EDGES)[0]

        payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"snap{snap:03d}_volume_cMpc3"] = np.asarray(volume, dtype=np.float64)
        payload[f"snap{snap:03d}_count_total"] = count_total
        payload[f"snap{snap:03d}_count_halo"] = count_halo
        payload[f"snap{snap:03d}_n_catalog_rows"] = np.asarray(n_total, dtype=np.int64)
        payload[f"snap{snap:03d}_n_positive_catalog_mstar"] = np.asarray(n_positive_catalog, dtype=np.int64)
        payload[f"snap{snap:03d}_n_positive_catalog_mhalo"] = np.asarray(n_positive_halo, dtype=np.int64)
        payload[f"snap{snap:03d}_n_repaired_group"] = np.asarray(n_repaired_group, dtype=np.int64)
        payload[f"snap{snap:03d}_n_repaired_stars"] = np.asarray(n_repaired_stars, dtype=np.int64)
        payload[f"snap{snap:03d}_n_unresolved_mstar"] = np.asarray(n_unresolved, dtype=np.int64)
        print(
            f"[snap {snap:03d}] z={z:.2f} rows={n_total:,} "
            f"positive_mstar={n_positive_catalog:,} positive_mhalo={n_positive_halo:,} "
            f"repaired_group={n_repaired_group:,} "
            f"repaired_stars={n_repaired_stars:,} unresolved={n_unresolved:,}",
            flush=True,
        )

    np.savez_compressed(CACHE, **payload)
    print(f"[write] {CACHE}", flush=True)
    return payload


def load_stats(force: bool = False) -> dict[str, np.ndarray]:
    if force or not CACHE.exists():
        return build_cache()
    with np.load(CACHE, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    if tuple(np.asarray(payload.get("snaps", []), dtype=int)) != tuple(SNAPS):
        return build_cache()
    if "mhalo_edges" not in payload or any(f"snap{int(s):03d}_count_halo" not in payload for s in SNAPS):
        return build_cache()
    return payload


def redshift_colormap(stats: dict[str, np.ndarray]):
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS


def decade_ticks(lo: float, hi: float, step: int = 1) -> FixedLocator:
    """Major ticks at every `step`-th power of ten spanning [lo, hi]."""
    first = int(np.floor(np.log10(lo)))
    last = int(np.ceil(np.log10(hi)))
    return FixedLocator(10.0 ** np.arange(first, last + 1, step, dtype=np.float64))


def positive_log_ylim(arrays: list[np.ndarray], pad_dex: float = 0.22) -> tuple[float, float]:
    values = np.concatenate([np.ravel(np.asarray(arr, dtype=np.float64)) for arr in arrays])
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        return 1.0e-8, 1.0
    log_values = np.log10(values)
    return (
        float(10.0 ** (np.nanmin(log_values) - pad_dex)),
        float(10.0 ** (np.nanmax(log_values) + pad_dex)),
    )


def add_completeness_shade(
    ax: plt.Axes,
    background: tuple[np.ndarray, np.ndarray, float] | None,
) -> None:
    """Shade the panel by completeness, in front of the curves where incomplete.

    Same curve as Fig. 5 (median over snapshots of N_selected(>M)/N_FoF(>M)).
    One ramp, drawn in two pieces split at the COMPLETENESS_LEVEL mass that the
    vertical line marks: behind the curves above it, over them below it.
    """
    if background is None:
        return
    edges_log, comp, m_level = background
    x_edges = 10.0**edges_log
    y_edges = np.asarray([ax.get_ylim()], dtype=np.float64).ravel()
    ymin, ymax = float(y_edges[0]), float(y_edges[1])
    shade = np.ma.masked_invalid(comp[np.newaxis, :])

    centers_log = 0.5 * (edges_log[:-1] + edges_log[1:])
    incomplete = centers_log < (np.log10(m_level) if np.isfinite(m_level) else -np.inf)
    layers = (
        (
            np.ma.masked_where(incomplete[np.newaxis, :], shade),
            COMPLETENESS_CMAP,
            COMPLETENESS_ALPHA,
            COMPLETENESS_ZORDER_BEHIND,
        ),
        (
            np.ma.masked_where(~incomplete[np.newaxis, :], shade),
            alpha_ramp_cmap(COMPLETENESS_FOG, COMPLETENESS_ALPHA),
            None,
            COMPLETENESS_ZORDER_FRONT,
        ),
    )
    for data, cmap, alpha, zorder in layers:
        ax.pcolormesh(
            x_edges,
            y_edges,
            data,
            cmap=cmap,
            norm=COMPLETENESS_NORM,
            shading="flat",
            alpha=alpha,
            rasterized=True,
            zorder=zorder,
        )
    ax.set_ylim(ymin, ymax)


def add_completeness_marker(
    ax: plt.Axes,
    background: tuple[np.ndarray, np.ndarray, float] | None,
) -> None:
    """Short tick at the foot of the panel marking the COMPLETENESS_LEVEL mass.

    A full-height rule reads as data on these panels, so the split between the
    two shading layers is called out with a stub instead.
    """
    if background is None or not np.isfinite(background[2]):
        return
    m_level = background[2]
    ax.plot(
        [m_level, m_level],
        list(COMPLETENESS_MARK_SPAN),
        transform=ax.get_xaxis_transform(),
        color=COMPLETENESS_LINE_COLOR,
        lw=1.8,
        alpha=0.92,
        solid_capstyle="butt",
        zorder=3.0,
        path_effects=[pe.Stroke(linewidth=2.0, foreground=PANEL_BG), pe.Normal()],
    )
    # Label goes to the left of the stub, over the incomplete side; light grey
    # keeps it legible against the charcoal shading there without a stroke.
    # STIXGeneral has no weight heavier than "bold", so a same-colour stroke
    # thickens the glyph strokes further (faux extra-bold).
    label = ax.annotate(
        f"{COMPLETENESS_LEVEL:.0%} complete",
        xy=(m_level, COMPLETENESS_MARK_SPAN[1]),
        xycoords=ax.get_xaxis_transform(),
        xytext=(-12.0, 0.0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color="#d8d8d8",
        zorder=3.0,
    )
    label.set_path_effects([pe.Stroke(linewidth=0.6, foreground="#d8d8d8"), pe.Normal()])


def add_completeness_colorbar(fig: plt.Figure, ax: plt.Axes) -> None:
    paper_completeness_colorbar(fig, ax, right=0.98, bottom=0.815)


def plot(force: bool = False) -> Path:
    setup_style()
    stats = load_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int) if f"snap{int(s):03d}_z" in stats]
    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats)

    fig, (ax_phi, ax_cum) = plt.subplots(
        2,
        1,
        # 2026-08-11: taller than the original 4.45in. The phi ylabel carries
        # the full unit string at the enlarged font and needs the extra
        # height to sit comfortably alongside the panel rather than
        # overrunning it.
        figsize=(3.35, 5.2),
        sharex=True,
        gridspec_kw={"hspace": 0.0},
    )
    fig.patch.set_facecolor(FIG_BG)
    fig.patch.set_alpha(1.0)

    x_edges = np.asarray(stats.get("mhalo_edges", MHALO_EDGES), dtype=np.float64)
    x_centers = np.asarray(stats.get("mhalo_centers", MHALO_CENTERS), dtype=np.float64)
    log_edges = np.asarray(stats.get("logmhalo_edges", LOGMHALO_EDGES), dtype=np.float64)
    dex_width = np.diff(log_edges)
    phi_values: list[np.ndarray] = []
    cumulative_values: list[np.ndarray] = []
    for snap in sorted(snaps, key=lambda item: z_by_snap[item], reverse=True):
        color = cmap(norm(z_by_snap[snap]))
        total = np.asarray(stats[f"snap{snap:03d}_count_halo"], dtype=float)
        volume = float(stats[f"snap{snap:03d}_volume_cMpc3"])
        phi = np.divide(
            total,
            volume * dex_width,
            out=np.full_like(total, np.nan, dtype=float),
            where=(volume > 0.0) & (dex_width > 0.0),
        )
        cumulative = np.cumsum(total[::-1])[::-1] / volume
        phi = np.where(phi > 0.0, phi, np.nan)
        cumulative = np.where(cumulative > 0.0, cumulative, np.nan)
        phi_values.append(phi)
        cumulative_values.append(cumulative)

        lw = 3.05  # matches fig01c's solid-line weight (via fig01b)
        ax_phi.plot(
            x_centers,
            phi,
            color=color,
            lw=lw,
            alpha=0.98,
            path_effects=line_outline(lw),
        )
        ax_cum.plot(
            x_centers,
            cumulative,
            color=color,
            lw=lw,
            alpha=0.98,
            path_effects=line_outline(lw),
        )

    for ax in (ax_phi, ax_cum):
        ax.set_facecolor(PANEL_BG)
        ax.set_axisbelow(True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(x_edges[0], x_edges[-1])
        ax.tick_params(
            which="both",
            direction="in",
            top=True,
            right=True,
            color=TEXT_FG,
            labelcolor=OUTSIDE_TEXT,
        )
        ax.tick_params(which="major", length=4.8, width=1.05, zorder=10)
        ax.tick_params(which="minor", length=2.5, width=0.85, zorder=10)
        # tick_params' zorder only reorders ticks within the Axis artist; the
        # Axis artist itself still sits below the data lines unless raised too.
        ax.xaxis.set_zorder(10)
        ax.yaxis.set_zorder(10)
        for spine in ax.spines.values():
            spine.set_color(SPINE_COLOR)
            spine.set_linewidth(1.20)
    ax_phi.set_ylim(*positive_log_ylim(phi_values, pad_dex=0.12))
    ax_cum.set_ylim(*positive_log_ylim(cumulative_values, pad_dex=0.12))

    # 2026-08-11: pin the major-tick decade step explicitly. matplotlib's
    # LogLocator("auto") reduces tick density once axis labels get wide
    # enough to risk overlap, which the enlarged fonts triggered on the
    # (shared) x-axis -- every decade thinned to every other. Fixing the step
    # keeps the tick count matched to the pre-enlargement figure regardless
    # of font size. cum's y-axis spans enough decades that the original
    # (small-font) figure already showed every other decade there; phi and x
    # showed every decade.
    for ax in (ax_phi, ax_cum):
        # Both panels need the same locator: they share x-limits but each
        # keeps its own XAxis, and the top panel's tick MARKS (not labels)
        # are visible along the shared boundary with ax_cum below it.
        ax.xaxis.set_major_locator(decade_ticks(*ax_cum.get_xlim(), step=1))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax_phi.yaxis.set_major_locator(decade_ticks(*ax_phi.get_ylim(), step=1))
    ax_phi.yaxis.set_major_formatter(LogFormatterMathtext())
    ax_cum.yaxis.set_major_locator(decade_ticks(*ax_cum.get_ylim(), step=2))
    ax_cum.yaxis.set_major_formatter(LogFormatterMathtext())

    completeness_background = load_selection_completeness()
    if completeness_background is not None and np.isfinite(completeness_background[2]):
        print(
            f"[completeness] vertical line at C = {COMPLETENESS_LEVEL:.2f}: "
            f"M = 10^{np.log10(completeness_background[2]):.2f} Msun",
            flush=True,
        )
    for ax in (ax_phi, ax_cum):
        add_completeness_shade(ax, completeness_background)
    if completeness_background is not None:
        add_completeness_marker(ax_cum, completeness_background)

    ax_phi.set_ylabel(r"$\phi(M_{\rm halo})\ [\#\,{\rm cMpc}^{-3}\,{\rm dex}^{-1}]$", color=OUTSIDE_TEXT)
    ax_cum.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$", color=OUTSIDE_TEXT)
    ax_cum.set_ylabel(r"$\Phi(>M_{\rm halo})\ [\#\,{\rm cMpc}^{-3}]$", color=OUTSIDE_TEXT)
    # At the enlarged (fig06c-matched) font this label no longer fits
    # centered within its own panel height without its bottom edge crossing
    # into ax_cum's panel below -- nudge it up rather than growing figsize.
    # 2026-08-11: eased back down slightly (was 0.63) per request.
    ax_phi.yaxis.set_label_coords(-0.155, 0.56)

    fig.subplots_adjust(left=0.190, right=0.965, bottom=0.12, top=0.845)
    if completeness_background is not None:
        add_completeness_colorbar(fig, ax_cum)
    cax = fig.add_axes([0.190, 0.845, 0.775, 0.020])
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    export_bbox = redshift_figure_bbox(fig, cbar)

    out = OUT_DIR / "fig08_mstar_halo_number_density.png"
    fig.savefig(
        out,
        facecolor=fig.get_facecolor(),
        transparent=False,
        bbox_inches=export_bbox,
        pad_inches=0,
    )
    fig.savefig(
        out.with_suffix(".pdf"),
        facecolor=fig.get_facecolor(),
        transparent=False,
        bbox_inches=export_bbox,
        pad_inches=0,
    )
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    return out


def copy_to_text_fig(path: Path) -> None:
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for src in (path, path.with_suffix(".pdf")):
        if src.exists():
            dst = TEXT_FIG_DIR / src.name
            dst.write_bytes(src.read_bytes())
            print(f"[copy] {dst}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Rebuild the cached histograms.")
    args = parser.parse_args()
    copy_to_text_fig(plot(force=args.force))


if __name__ == "__main__":
    main()
