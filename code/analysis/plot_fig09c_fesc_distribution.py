#!/usr/bin/env python3
"""
Cumulative distribution of halo escape fractions across redshift (fig09c).

Solid curves show P(>f_esc) weighted by the intrinsic ionizing photon rate
Ndot_int (the paper's default weighting for budget-related figures, and the
more fundamental of the two per Aaron); dashed curves weight by galaxy
number.

The abscissa is the total escape fraction, resolved f_esc times the birth-cloud
factor, so it is directly comparable to observed escape fractions and to the
global values quoted elsewhere in the paper. Section 2.4 reserves the bare
symbol f_esc for the resolved COLT output, so the caption states that this
figure folds in f_esc^cloud. Vertical guides mark total f_esc = 0.05 and 0.10,
bracketing the direct z~3 LyC measurements.
"""

from __future__ import annotations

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
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lyc_plot_style import redshift_cmap_norm
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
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
# 2026-07-25: added 111/116 (both verified complete) and dropped 126/136. The
# cached 126/136 curves came from the pre-backfill catalogs of 2026-07-18 and
# showed the photon-weighted median f_esc falling 0.31 *below* the
# number-weighted one -- a full inversion of the high-z behaviour that the text
# does not claim and that cannot be told apart from incomplete low-mass
# sampling on the still-provisional z<4.75 branch. Re-add once that backfill
# lands, and then check whether the inversion survives.
CHUNK = 1_500_000
NBIN = 2000
F_ESC_CLOUD = 0.18
CACHE = CACHE_DIR / "fig09c_fesc_distribution_v4_dustfree_all15.npz"

# Style matched to fig5_style_photon_density_catalog.pdf (2026-08-08 request):
# same STIX fonts, frame weight, tick convention, and white-outlined line
# treatment as plot_fig5_fig6_catalog_style.py, so this panel reads as part
# of the same figure family.
FIG_BG = "white"
PANEL_BG = "white"
PANEL_GRID = "#e3e7ee"
FRAME_LW = 1.45
LINE_EDGE = "white"
LINE_EDGE_EXTRA = 1.20


def setup_style() -> None:
    # Match the MUV figure at column width, including its explicit 9.3-pt
    # legend. Shared export bounds scale with each figure's panel width.
    font_scale = 0.80 / (0.97 - 0.185)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 12.63 * font_scale,
            "axes.labelsize": 13.52 * font_scale,
            "xtick.labelsize": 11.62 * font_scale,
            "ytick.labelsize": 11.62 * font_scale,
            "legend.fontsize": 9.3 * font_scale,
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


def line_outline(lw: float, extra: float = LINE_EDGE_EXTRA) -> list[pe.AbstractPathEffect]:
    return [
        pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
        pe.Normal(),
    ]


def accumulate_snapshot(snap: int, edges: np.ndarray) -> dict[str, object] | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        print(f"[skip] {path} missing")
        return None
    counts_num = np.zeros(NBIN, dtype=np.float64)
    counts_ndot = np.zeros(NBIN, dtype=np.float64)
    with h5py.File(path, "r") as handle:
        z = float(handle.attrs["Redshift"])
        n_rows = handle["f_esc"].shape[0]
        for start in range(0, n_rows, CHUNK):
            stop = min(start + CHUNK, n_rows)
            fesc = np.asarray(handle["f_esc"][start:stop], dtype=np.float64)
            ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
            valid = np.isfinite(fesc) & np.isfinite(ndot) & (ndot > 0.0)
            if not np.any(valid):
                continue
            # Total escape fraction: resolved x birth-cloud factor. Section 2.4
            # allows budget/threshold figures to fold in f_esc^cloud provided
            # it is stated, so the caption says so explicitly.
            fesc = F_ESC_CLOUD * np.clip(fesc[valid], 0.0, 1.0)
            ndot = ndot[valid]
            counts_num += np.histogram(fesc, bins=edges)[0]
            counts_ndot += np.histogram(fesc, bins=edges, weights=ndot)[0]
    total_num = counts_num.sum()
    total_ndot = counts_ndot.sum()
    print(f"[snap {snap:03d}] z={z:.3f} n_valid={int(total_num):,}")
    return {
        "z": z,
        "counts_num": counts_num,
        "counts_ndot": counts_ndot,
        "total_num": total_num,
        "total_ndot": total_ndot,
    }


def load_or_build() -> dict[str, object]:
    edges = np.linspace(0.0, F_ESC_CLOUD, NBIN + 1)
    if CACHE.exists():
        data = dict(np.load(CACHE, allow_pickle=False))
        if set(int(s) for s in data["snaps"]) == set(SNAPS):
            print(f"[cache] {CACHE}")
            return data
    rows = {}
    for snap in SNAPS:
        row = accumulate_snapshot(snap, edges)
        if row is not None:
            rows[snap] = row
    data: dict[str, object] = {
        "snaps": np.asarray(sorted(rows), dtype=np.int64),
        "edges": edges,
    }
    for snap, row in rows.items():
        for key, val in row.items():
            data[f"snap{snap:03d}_{key}"] = val
    np.savez_compressed(CACHE, **data)
    print(f"[cache saved] {CACHE}")
    return data


def main() -> None:
    setup_style()
    data = load_or_build()
    snaps = [int(s) for s in np.asarray(data["snaps"])]
    edges = np.asarray(data["edges"])
    centers_right = edges[1:]
    cmap, norm = redshift_cmap_norm()

    # Slim top gridspec row for a horizontal colorbar, same layout as
    # plot_fig5_fig6_catalog_style.py's plot_fig5(), rather than the vertical
    # right-side bar used here previously.
    fig = plt.figure(figsize=(3.42, 3.15))
    fig.patch.set_facecolor(FIG_BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.060, 1.0], hspace=0.0)
    cax = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])

    main_lw = 2.25
    dashed_lw = 2.05
    for snap in snaps:
        z = float(data[f"snap{snap:03d}_z"])
        color = cmap(norm(z))
        for key, ls, lw, alpha in (
            ("counts_num", "--", dashed_lw, 0.96),
            ("counts_ndot", "-", main_lw, 1.0),
        ):
            counts = np.asarray(data[f"snap{snap:03d}_{key}"], dtype=np.float64)
            total = counts.sum()
            if total <= 0:
                continue
            ccdf = 1.0 - np.cumsum(counts) / total
            ax.plot(
                centers_right,
                ccdf,
                ls=ls,
                lw=lw,
                color=color,
                alpha=alpha,
                path_effects=line_outline(lw, extra=1.10 if ls == "-" else 1.05),
                zorder=3.0,
            )

    for x in (0.05, 0.10):
        ax.axvline(x, color="0.55", lw=0.9, ls=":", zorder=0)

    ax.set_facecolor(PANEL_BG)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.55, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False, color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)

    legend_lw = 2.45
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color="#2b2b2b",
                lw=legend_lw,
                label=r"$\dot{N}_{\rm int}$ weighted",
                path_effects=line_outline(legend_lw, extra=1.10),
            ),
            Line2D(
                [0],
                [0],
                color="#2b2b2b",
                lw=legend_lw,
                ls="--",
                label=r"Number weighted",
                path_effects=line_outline(legend_lw, extra=1.05),
            ),
        ],
        loc="lower left",
        handlelength=1.9,
        borderpad=0.30,
        labelspacing=0.28,
    )

    ax.set_xlim(0.0, F_ESC_CLOUD)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel(r"$f_{\rm esc}$")
    ax.set_ylabel(r"$P(>f_{\rm esc})$")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.135, top=0.905)
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    cbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    export_bbox = redshift_figure_bbox(fig, cbar)
    from lyc_plot_style import compact_figure_bbox
    export_bbox = compact_figure_bbox(fig, top=export_bbox.y1)

    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig09c_fesc_distribution.{ext}"
        fig.savefig(out, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
        print(f"[saved] {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
