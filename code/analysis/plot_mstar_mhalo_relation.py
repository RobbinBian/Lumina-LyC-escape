#!/usr/bin/env python3
"""Stellar-to-halo mass relation across redshift."""

from __future__ import annotations

import sys
import shutil
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import LogNorm
from matplotlib.cm import ScalarMappable

from lyc_plot_style import REDSHIFT_TICKS, REDSHIFT_TICK_LABELS, redshift_cmap_norm
from lyc_completeness import load_selection_completeness
import smith_plot_style as smith


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
# 2026-08-31: stellar mass switched from the FoF group total
# (GroupMassType[:,4], what the ion catalog stores as M_stars) to the stars
# inside R_200 (Group_MassType_Crit200[:,4]), so that both axes of this
# relation share the R_200 aperture, matching Yeh et al. (2023) Fig. 1.
# THIS FIGURE ONLY. Every other figure and the public catalog field still
# use the FoF total, so the caption states the aperture explicitly.
MSTAR_APERTURE = "R200"  # "R200" or "FoF"
CACHE = CACHE_DIR / (
    "mstar_mhalo_relation_no086_v2_dustfree_all15_mstar200.npz"
    if MSTAR_APERTURE == "R200"
    else "mstar_mhalo_relation_no086_v2_dustfree_all15.npz"
)

# 2026-08-19: 102/106 ADDED. They were held out while their catalogs were
# being rebuilt. Both are now promoted in catalogs_newgc (25.83M/27.26M rows)
# and clear both checks: _diag_vintage_crossing.py gives 0.00% of Ndot_int>0
# rows on star-free groups and a bit-identical M_200 against the group
# catalogue, and _diag_gid_gaps.py puts their largest contiguous gid gap at
# 180k/206k, on the same smooth trend as 97 (131k) and 111 (236k), not the
# 15.6M/7.5M an older note claimed. Their 1e8-1e9 Msun share is 8.5%/7.8%,
# likewise on trend between 97 (9.0%) and 111 (6.9%).
# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
# 2026-08-27: 066 (z=8.0) added, now merged and complete.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
TARGET_Z = (12.0, 9.0, 7.0, 4.8)
CHUNK_SIZE = 850_000
M_GAS = 3.6e6

FACET_FIG_BG = "white"
# 2026-08-11: panel switched from dark (plasma, near-black background) to
# light (low count = light, high count = dark, white background), so the
# in-panel overlay colors below are flipped from white-on-dark to
# dark-on-light -- FACET_TEXT and the curve/stroke colors all follow.
FACET_PANEL_BG = "white"
FACET_TEXT = "#111217"
FACET_OUTSIDE_TEXT = "black"


def facet_line_outline(lw: float, extra: float = 1.2, foreground: str = "white") -> list[pe.AbstractPathEffect]:
    # FACET_LINE_FX's fixed 2.2pt stroke was calibrated for the ridge lines'
    # old lw~1.15/0.9; once those widened to 3.05/2.75 (matching fig01c) the
    # fixed stroke became NARROWER than the line it was meant to outline and
    # vanished underneath it. This scales with the line's own width instead.
    return [pe.Stroke(linewidth=float(lw) + float(extra), foreground=foreground), pe.Normal()]

LOGMHALO_EDGES = np.arange(7.5, 13.35, 0.15)
LOGMHALO_CENTERS = 0.5 * (LOGMHALO_EDGES[:-1] + LOGMHALO_EDGES[1:])
LOGMSTAR_EDGES = np.arange(4.0, 11.55, 0.15)
LOGMSTAR_CENTERS = 0.5 * (LOGMSTAR_EDGES[:-1] + LOGMSTAR_EDGES[1:])


def setup_facets_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 12.0,
            "axes.labelsize": 13.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 11.1,
            "ytick.labelsize": 11.1,
            "legend.fontsize": 10.1,
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
        }
    )


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"


def box_volume_cmpc3(handle: h5py.File) -> float:
    box = float(handle.attrs.get("BoxSize", 500_000.0))
    h = float(handle.attrs.get("HubbleParam", 1.0))
    return (box / 1000.0 / h) ** 3


def build_cache() -> dict[str, np.ndarray]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "snaps": np.asarray(SNAPS, dtype=np.int32),
        "logmhalo_edges": LOGMHALO_EDGES,
        "logmhalo_centers": LOGMHALO_CENTERS,
        "logmstar_edges": LOGMSTAR_EDGES,
        "logmstar_centers": LOGMSTAR_CENTERS,
    }

    for snap in SNAPS:
        path = catalog_path(snap)
        if not path.exists():
            print(f"[skip] missing {path}", flush=True)
            continue

        print(f"[read] snap{snap:03d} {path}", flush=True)
        hist2d = np.zeros((len(LOGMHALO_CENTERS), len(LOGMSTAR_CENTERS)), dtype=np.float64)
        with h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            z = float(handle.attrs["Redshift"])
            volume = box_volume_cmpc3(handle)
            h = float(handle.attrs["HubbleParam"])
            mass_unit = 1.0e10 / h
            n_total = int(handle["M_200"].shape[0])

            mstar200 = None
            if MSTAR_APERTURE == "R200":
                mstar200 = load_mstar_within_r200(
                    snap,
                    np.asarray(handle["gid"][:]),
                    np.asarray(handle["M_200"][:], dtype=np.float64),
                )

            for start in range(0, n_total, CHUNK_SIZE):
                stop = min(start + CHUNK_SIZE, n_total)
                if start and start % (CHUNK_SIZE * 8) == 0:
                    print(f"  snap{snap:03d}: {start:,}/{n_total:,}", flush=True)

                mhalo = np.asarray(handle["M_200"][start:stop], dtype=np.float64) * mass_unit
                if MSTAR_APERTURE == "R200":
                    mstar = mstar200[start:stop] * mass_unit
                else:
                    mstar = np.asarray(handle["M_stars"][start:stop], dtype=np.float64) * mass_unit
                valid = np.isfinite(mhalo) & np.isfinite(mstar) & (mhalo > 0.0) & (mstar > 0.0)
                valid &= (mhalo >= 10.0**LOGMHALO_EDGES[0]) & (mhalo < 10.0**LOGMHALO_EDGES[-1])
                valid &= (mstar >= 10.0**LOGMSTAR_EDGES[0]) & (mstar < 10.0**LOGMSTAR_EDGES[-1])
                if np.any(valid):
                    hist2d += np.histogram2d(
                        np.log10(mhalo[valid]),
                        np.log10(mstar[valid]),
                        bins=[LOGMHALO_EDGES, LOGMSTAR_EDGES],
                    )[0]

        payload[f"snap{snap:03d}_z"] = np.asarray(z, dtype=np.float64)
        payload[f"snap{snap:03d}_volume_cMpc3"] = np.asarray(volume, dtype=np.float64)
        payload[f"snap{snap:03d}_hist2d"] = hist2d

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
    return payload


def snap_volume(stats: dict[str, np.ndarray], snap: int) -> float:
    key = f"snap{snap:03d}_volume_cMpc3"
    if key in stats:
        return float(stats[key])
    with h5py.File(catalog_path(snap), "r") as handle:
        return box_volume_cmpc3(handle)


def load_mstar_within_r200(
    snap: int, gid: np.ndarray, m200_cat: np.ndarray
) -> np.ndarray:
    """Stellar mass inside R_200 for each catalog row, joined from the group catalog.

    The ion catalog stores M_stars as the FoF group total (GroupMassType[:,4]).
    The R_200 restricted counterpart is Group_MassType_Crit200[:,4], which is
    what this returns, in the catalog's own row order and code mass units.

    gid indexes the group catalog, so a mismatched FoF+SUBFIND vintage would
    silently pair row N with a different halo. Group_M_Crit200[gid] is compared
    against the catalog's own M_200 copy to rule that out before returning.
    """
    sys.path.insert(0, str(ROOT / "code" / "pipeline"))
    from config import get_groupcat_path  # noqa: E402

    path = get_groupcat_path(int(snap))
    with h5py.File(path, "r") as gf:
        grp = gf["Group"]
        n_groups = int(grp["GroupMass"].shape[0])
        keep = np.zeros(n_groups, dtype=bool)
        keep[gid] = True

        m200_gc = np.empty(gid.size, dtype=np.float64)
        mstar = np.empty(gid.size, dtype=np.float64)
        filled = 0
        step = 8_000_000
        for a in range(0, n_groups, step):
            b = min(a + step, n_groups)
            sub = keep[a:b]
            n_sub = int(sub.sum())
            if not n_sub:
                continue
            m200_gc[filled : filled + n_sub] = np.asarray(
                grp["Group_M_Crit200"][a:b], dtype=np.float64
            )[sub]
            mstar[filled : filled + n_sub] = np.asarray(
                grp["Group_MassType_Crit200"][a:b, :], dtype=np.float64
            )[sub, 4]
            filled += n_sub
    if filled != gid.size:
        raise RuntimeError(f"snap{snap:03d}: gathered {filled} rows for {gid.size} gids")

    # gid is monotonically increasing in these catalogs, so the chunked gather
    # above is already in catalog row order and needs no reordering.
    if not np.all(np.diff(gid) > 0):
        raise RuntimeError(f"snap{snap:03d}: gid is not strictly increasing")

    rel = np.abs(m200_gc - m200_cat) / np.maximum(np.abs(m200_cat), 1e-30)
    bad = int((rel > 1e-6).sum())
    if bad:
        raise RuntimeError(
            f"snap{snap:03d}: group catalog vintage mismatch, {bad:,} of "
            f"{gid.size:,} rows disagree on M_200 (max rel {rel.max():.2e})"
        )
    n_zero = int((mstar <= 0).sum())
    print(
        f"  snap{snap:03d}: R200 stellar mass joined, vintage OK, "
        f"{n_zero:,} of {gid.size:,} rows have no star inside R_200",
        flush=True,
    )
    return mstar


def percentile_ridge(hist2d: np.ndarray, min_count: float = 35.0) -> np.ndarray:
    out = np.full((hist2d.shape[0], 3), np.nan, dtype=np.float64)
    for i, row in enumerate(hist2d):
        n = float(np.sum(row))
        if n < min_count:
            continue
        cdf = np.cumsum(row) / n
        out[i] = np.interp([0.16, 0.50, 0.84], cdf, LOGMSTAR_CENTERS)
    return out


def combined_ridge(stats: dict[str, np.ndarray], snaps: list[int]) -> np.ndarray:
    hist = np.zeros((len(LOGMHALO_CENTERS), len(LOGMSTAR_CENTERS)), dtype=np.float64)
    for snap in snaps:
        hist += np.asarray(stats[f"snap{snap:03d}_hist2d"], dtype=float)
    return percentile_ridge(hist)


def selected_snaps(stats: dict[str, np.ndarray]) -> list[int]:
    available = [int(s) for s in np.asarray(stats["snaps"], dtype=int) if f"snap{int(s):03d}_z" in stats]
    out = []
    for target in TARGET_Z:
        snap = min(available, key=lambda s: abs(float(stats[f"snap{s:03d}_z"]) - target))
        if snap not in out:
            out.append(snap)
    return out


def redshift_colormap(stats: dict[str, np.ndarray]):
    z_by_snap = {
        int(snap): float(stats[f"snap{int(snap):03d}_z"])
        for snap in np.asarray(stats["snaps"], dtype=int)
        if f"snap{int(snap):03d}_z" in stats
    }
    cmap, norm = redshift_cmap_norm()
    return cmap, norm, z_by_snap, REDSHIFT_TICKS


def plot(force: bool = False) -> Path:
    smith.setup_style()
    stats = load_stats(force=force)
    snaps = [int(s) for s in np.asarray(stats["snaps"], dtype=int) if f"snap{int(s):03d}_z" in stats]
    cmap, norm, z_by_snap, z_ticks = redshift_colormap(stats)

    fig, (ax_mstar, ax_ratio) = plt.subplots(
        2,
        1,
        figsize=(3.35, 4.45),
        sharex=True,
        gridspec_kw={"hspace": 0.0},
    )

    for snap in sorted(snaps, key=lambda item: z_by_snap[item], reverse=True):
        color = cmap(norm(z_by_snap[snap]))
        ridge = percentile_ridge(np.asarray(stats[f"snap{snap:03d}_hist2d"], dtype=float))
        ok = np.isfinite(ridge[:, 1])
        if not np.any(ok):
            continue

        mhalo = 10.0**LOGMHALO_CENTERS[ok]
        mstar = 10.0**ridge[ok, 1]
        lo = 10.0**ridge[ok, 0]
        hi = 10.0**ridge[ok, 2]
        ax_mstar.fill_between(mhalo, lo, hi, color=color, alpha=0.08, lw=0.0)
        ax_mstar.plot(mhalo, mstar, color=color, lw=1.25)
        ax_ratio.fill_between(mhalo, lo / mhalo, hi / mhalo, color=color, alpha=0.08, lw=0.0)
        ax_ratio.plot(mhalo, mstar / mhalo, color=color, lw=1.25)

    for ax in (ax_mstar, ax_ratio):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10.0**LOGMHALO_EDGES[0], 10.0**LOGMHALO_EDGES[-1])
        ax.grid(True, which="major", color="0.84", lw=0.45)
        ax.tick_params(which="both", direction="in", top=True, right=True)

    ax_mstar.set_ylim(10.0**4.2, 10.0**11.3)
    ax_ratio.set_ylim(1.0e-5, 0.08)
    ax_mstar.set_ylabel(r"$M_\star\ [{\rm M}_\odot]$")
    ax_ratio.set_ylabel(r"$M_\star/M_{\rm halo}$")
    ax_ratio.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")

    fig.subplots_adjust(left=0.190, right=0.965, bottom=0.12, top=0.845)
    cax = fig.add_axes([0.190, 0.880, 0.775, 0.020])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.set_ticks(z_ticks)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("Redshift", labelpad=2)

    out = OUT_DIR / "fig08c_mstar_mhalo_relation.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    return out


def plot_facets(force: bool = False) -> Path:
    setup_facets_style()
    stats = load_stats(force=force)
    snaps = selected_snaps(stats)
    completeness = load_selection_completeness()
    if completeness is None or not np.isfinite(completeness[2]):
        raise ValueError("No finite 90% halo-selection completeness threshold")
    m90 = completeness[2]
    fig, axes = plt.subplots(
        1,
        len(snaps),
        # 2026-08-11: height raised slightly (was 2.6in) for box_aspect=1
        # (set per-panel below) -- each panel's rendered width is ~1.45in,
        # so not much extra height is actually needed; a much taller canvas
        # here just left a large dead gap above the x-label.
        figsize=(7.05, 3.0),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.0},
    )
    fig.patch.set_facecolor(FACET_FIG_BG)
    if len(snaps) == 1:
        axes = [axes]

    # Aaron: the flat-shaded pcolormesh reads as a distracting grid -- each
    # quad is a separately rasterized patch, and PDF viewers render a hairline
    # seam at shared edges even with edgecolors unset. Switching to gouraud
    # (bilinear-interpolated, i.e. "linear") shading paints one smooth mesh
    # with no cell boundaries, which removes the artifact outright rather than
    # papering over it with edgecolor/antialiasing tweaks. Gouraud requires
    # X/Y the same shape as C, so this uses bin centers instead of edges.
    x_centers = 10.0**LOGMHALO_CENTERS
    y_centers = 10.0**LOGMSTAR_CENTERS
    max_count = 1.0
    for snap in snaps:
        hist = np.asarray(stats[f"snap{snap:03d}_hist2d"], dtype=float)
        if np.any(hist > 0.0):
            max_count = max(max_count, float(np.nanmax(hist)))
    norm = LogNorm(vmin=1.0, vmax=max_count)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(FACET_PANEL_BG)
    mesh = None

    for ax, snap in zip(axes, snaps):
        ax.set_box_aspect(1)  # square panels, independent of the data's own decade span
        ax.set_facecolor(FACET_PANEL_BG)
        hist = np.asarray(stats[f"snap{snap:03d}_hist2d"], dtype=float)
        counts = np.ma.masked_where(~np.isfinite(hist) | (hist <= 0.0), hist)
        mesh = ax.pcolormesh(x_centers, y_centers, counts.T, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)

        ridge = percentile_ridge(hist)
        ok = np.isfinite(ridge[:, 1])
        # 2026-08-11: reverted to the original thin weights (were bumped to
        # 3.05/2.75 to match fig01c) per a pasted reference figure showing
        # plain thin lines, not the heavier fig01c-matched style.
        ax.plot(
            10.0**LOGMHALO_CENTERS[ok],
            10.0**ridge[ok, 1],
            color=FACET_TEXT,
            lw=1.7,
            path_effects=facet_line_outline(1.7, extra=0.7),
        )
        ax.plot(
            10.0**LOGMHALO_CENTERS[ok],
            10.0**ridge[ok, 0],
            color=FACET_TEXT,
            lw=1.3,
            ls="--",
            path_effects=facet_line_outline(1.3, extra=0.6),
        )
        ax.plot(
            10.0**LOGMHALO_CENTERS[ok],
            10.0**ridge[ok, 2],
            color=FACET_TEXT,
            lw=1.3,
            ls="--",
            path_effects=facet_line_outline(1.3, extra=0.6),
        )

        ax.axhline(M_GAS, color="0.40", lw=0.75, ls=":", path_effects=facet_line_outline(0.75, extra=0.5))
        # y=0.68: below the legend's percentile line (which reaches down to
        # about 0.76 in the first panel at the enlarged 9.2pt legend font),
        # but higher than the earlier 0.60. z now in math mode (was plain
        # text) and outlined in white so it stays legible over the heatmap.
        ax.text(
            0.50,
            0.68,
            fr"$z = {float(stats[f'snap{snap:03d}_z']):.2f}$",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color=FACET_TEXT,
            fontsize=10.5,
            path_effects=[pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()],
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(10.0**7.5, 10.0**12.35)
        ax.set_ylim(2.5e5, 3.0e10)
        # Confine the completeness stub below one target gas/star particle.
        # The segment below the visible stellar-mass range is clipped.
        ax.plot([m90, m90], [1.0, M_GAS], color="0.2", lw=1.1,
                solid_capstyle="butt", zorder=5, clip_on=True,
                path_effects=facet_line_outline(1.1, extra=0.6))
        if ax is axes[0]:
            ax.annotate("90% complete", xy=(m90, 5.0e5), xytext=(4, 0),
                        textcoords="offset points", ha="left", va="bottom",
                        fontsize=7.8, color=FACET_TEXT, zorder=6,
                        path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        ax.xaxis.set_major_locator(mticker.FixedLocator([1.0e8, 1.0e9, 1.0e10, 1.0e11, 1.0e12]))
        ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext())
        # Matches the x-axis: same tick count (5), same one-decade spacing.
        ax.yaxis.set_major_locator(mticker.FixedLocator([1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10]))
        ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext())
        ax.tick_params(
            which="both",
            direction="in",
            top=True,
            right=True,
            color=FACET_TEXT,
            labelcolor=FACET_OUTSIDE_TEXT,
            labelsize=10.6,
        )
        for spine in ax.spines.values():
            spine.set_color("0.0")
            spine.set_linewidth(1.05)

    # 2026-08-11: plain thin swatches, no bold, no legend box -- matches the
    # pasted reference figure's minimal look (was bold text in a white box
    # with thick 3.05/2.75 swatches).
    axes[0].plot([], [], color=FACET_TEXT, lw=1.7, label="Median")
    axes[0].plot([], [], color=FACET_TEXT, lw=1.3, ls="--", label="16th\N{EN DASH}84th")
    legend = axes[0].legend(
        loc="upper left",
        fontsize=9.2,
        handlelength=1.6,
        labelspacing=0.25,
        borderpad=0.25,
        frameon=False,
    )
    for text in legend.get_texts():
        text.set_color(FACET_TEXT)
    axes[0].text(
        0.62,
        0.165,
        r"$m_{\rm gas}$",
        color=FACET_TEXT,
        transform=axes[0].transAxes,
        fontsize=9.0,
    )

    axes[0].set_ylabel(r"$M_\star\ [{\rm M}_\odot]$", color=FACET_OUTSIDE_TEXT)
    for ax in axes[1:]:
        plt.setp(ax.get_yticklabels(), visible=False)

    fig.subplots_adjust(left=0.085, right=0.905, bottom=0.23, top=0.92)
    # 2026-08-11: one shared x-label between the 2nd and 3rd panels instead
    # of the same string repeated under all four columns. Positioned off the
    # panels' own (post box_aspect) bottom edge, not a hardcoded figure
    # fraction -- box_aspect can shrink the row to something shorter than
    # the subplots_adjust margins budgeted for, which left a large dead gap
    # above a fixed-position label.
    panel_x0 = axes[1].get_position().x0
    panel_x1 = axes[2].get_position().x1
    panel_y0 = axes[0].get_position().y0
    fig.text(
        0.5 * (panel_x0 + panel_x1),
        panel_y0 - 0.15,
        r"$M_{\rm halo}\ [{\rm M}_\odot]$",
        color=FACET_OUTSIDE_TEXT,
        ha="center",
        va="bottom",
        fontsize=plt.rcParams["axes.labelsize"],
    )
    cb_x = axes[-1].get_position().x1
    bbox = axes[-1].get_position()
    cax = fig.add_axes([cb_x, bbox.y0, 0.011, bbox.height])
    cax.set_facecolor(FACET_FIG_BG)
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r"Halo Count", fontsize=12.0, color=FACET_OUTSIDE_TEXT, labelpad=6)
    cbar.ax.tick_params(labelsize=10.6, direction="in", color=FACET_OUTSIDE_TEXT, labelcolor=FACET_OUTSIDE_TEXT)
    cbar.outline.set_edgecolor("0.0")
    cbar.outline.set_linewidth(1.05)
    out = OUT_DIR / "fig08c_mstar_mhalo_relation_facets.png"
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out.with_suffix(".pdf"), facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    for ext in (".pdf", ".png"):
        shutil.copy2(out.with_suffix(ext), ROOT / "text" / "fig" / out.with_suffix(ext).name)
    print("[sync] Stellar–halo mass facets copied to text/fig", flush=True)
    return out


if __name__ == "__main__":
    plot()
    plot_facets()
