#!/usr/bin/env python3
"""
Impact of dust on the escaped LyC photon budget vs halo mass (fig14).

For gid-matched halos in the DTM and dust-free catalogs, compare the escaped
emissivity per halo-mass bin. Panels (top to bottom):
  1. binned escaped-photon ratio      Ndot_esc / Ndot_esc^no dust
  2. cumulative version of the same   Ndot_esc(>M) / Ndot_esc^no dust(>M)

2026-08-22 (Aaron): panel 2 was F_lost(>M_halo), the share of the total dust
loss contributed above a threshold. That normalisation forces the curve to 1
at the low-mass end regardless of how much dust actually removes, which reads
as a statement about dust when it is only a statement about normalisation.
The cumulative ratio tends to the global suppression there instead.

2026-08-10: dropped the two upper panels of the earlier version (absolute
ndot_esc with dtm/dust-free overplotted, and the absolute loss
Delta ndot_esc). The first spanned five decades with the two curves lying on
top of each other, so it could not show the difference it existed to show,
and the second was never referenced in the text and is noise-dominated at the
low-mass end. Both statements they carried are made by the ratio panel, and
the absolute ndot_esc(M) shape is already in the fig08 atlases.

2026-08-10: binned in M_200 rather than M_stars. M_200 is populated for every
row of every catalog, whereas M_stars is <= 0 for ~44% of rows in every
snapshot, so the stellar-mass version silently dropped nearly half the
budget from the histogram.

Escaped rates follow the corrected budget convention used in the global
emissivity figures: Ndot_esc = f_cloud * (Ndot_int * f_esc + Ndot_outside).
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
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lyc_plot_style import REDSHIFT_TICKS, redshift_cmap_norm, paper_inset_colorbar

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 2026-08-10: was (36, 57, 80, 92, 97, 121, 136), i.e. 7 of the 16 snapshots
# that have matched dtm + dustfree catalogs. The docstring justified the cuts
# as "unreliable catalog M_stars (74, 102, 106, 111), matching
# plot_property_escape_sweep_grid.py", but that script retired the rule on
# 2026-07-23 (the ~44% M_stars <= 0 rate is universal, not a defect of those
# snapshots) and now plots 102 and 106; 24/48/86/116 were dropped with no
# stated reason at all. Aligned with that script's PLOT_SNAPS instead.
# 074/111 stay out for the reasons recorded there, and 126/136 stay out
# because below z = 4.75 the run switches to an imposed uniform UV background,
# so f_esc there is not driven by a predicted radiation field.
# Three of that script's PLOT_SNAPS cannot be used here:
#   086 is the one snapshot whose catalogs carry no Ndot_outside dataset
#     (verified, missing in both the dtm and dustfree files), and this
#     figure's budget convention needs it. Substituting zero would make that
#     one epoch inconsistent with the rest.
#   102 and 106 have structurally incomplete catalogs: their largest
#     contiguous gid gap is 15.6M and 7.5M halos, against 0.13-0.95M for
#     every healthy snapshot, and the missing block sits at high gid, i.e.
#     low mass. Their 1e8-1e9 Msun halos are 2.1-2.5% of the population
#     against 4.4-11.8% at neighbouring epochs, and they hold about half the
#     halos their neighbours do. Binned medians tolerate that; a budget
#     total does not, since the missing halos are absent from the
#     denominator while contributing almost nothing to the dust loss, which
#     inflates the quoted loss fraction. Re-add once the patch campaign
#     backfills them.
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
F_ESC_CLOUD = 0.18
LOG_MHALO_EDGES = np.arange(7.5, 13.51, 0.25)
CACHE = CACHE_DIR / "fig14_dust_comparison_summary_v3_mhalo_all15.npz"
# Minimum net dust loss, as a fraction of the dust-free budget, for the
# cumulative-loss curve to be drawn. The noise floor between the matched runs
# is ~5e-5 (measured at z >= 10, where the net loss is even negative in
# places), so anything at that level normalises noise by noise.
MIN_LOSS_FRACTION = 5.0e-4
# Minimum share of the dust-free budget a mass bin must carry to be drawn.
# Below M_halo ~ 1e8.5 a bin holds under 0.01% of the budget and the dtm/
# dust-free difference there is pure Monte Carlo scatter, which showed up as
# ratios above unity (dust "adding" escaped photons, up to 1.075 at z = 5.0).
# Applying this cut leaves every snapshot's minimum ratio unchanged and pulls
# every maximum back to <= 1.001, i.e. it removes noise and no signal.
MIN_BIN_SHARE = 1.0e-4
# Plotted x range (2026-08-22, Aaron). Narrower than LOG_MHALO_EDGES, which
# still bins down to 1e7.5 so the cumulative curves are summed over the whole
# population; this only sets what the axis shows.
XLIM = (5.0e9, 2.0e13)
# Shared by both panels; see the note where it is applied.
RATIO_YLIM = (0.54, 1.0)


# House style, shared with fig5/fig6 and the restyled fig09c/fig19/fig20/fig21c.
FRAME_LW = 1.45
LINE_LW = 3.05  # matches fig01b's solid-line weight
LINE_EDGE = "white"
PANEL_GRID = "#e3e7ee"


def line_outline(lw: float, extra: float = 1.25) -> list[pe.AbstractPathEffect]:
    return [pe.Stroke(linewidth=float(lw) + float(extra), foreground=LINE_EDGE),
            pe.Normal()]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            # 2026-08-12: axis and tick type matched to
            # fig21f_bh_activity_fesc_violin_massgrid.pdf, which renders at
            # 12.97pt / 11.35pt once LaTeX scales it to \textwidth. Raw
            # values here are that target scaled by this figure's own
            # natural PDF width against \columnwidth.
            "axes.labelsize": 13.07,
            "xtick.labelsize": 11.44,
            "ytick.labelsize": 11.44,
            "legend.fontsize": 8.4,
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


def read_columns(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        print(f"[skip] {path} missing")
        return None
    with h5py.File(path, "r") as handle:
        missing = [k for k in ("gid", "f_esc", "Ndot_int", "Ndot_outside", "M_200")
                   if k not in handle]
        if missing:
            # Fail loudly with the field name rather than a bare h5py KeyError,
            # so a snapshot added to SNAPS without the required columns is
            # obvious instead of looking like a corrupt file.
            print(f"[skip] {path.name} missing {missing}")
            return None
        h = float(handle.attrs.get("HubbleParam", 1.0))
        mass_unit = 1.0e10 / h
        box_cmpc = float(handle.attrs["BoxSize"]) / 1.0e3 / h
        gid = np.asarray(handle["gid"][:], dtype=np.int64)
        fesc = np.asarray(handle["f_esc"][:], dtype=np.float64)
        ndot = np.asarray(handle["Ndot_int"][:], dtype=np.float64)
        ndot_out = np.asarray(handle["Ndot_outside"][:], dtype=np.float64)
        mhalo = np.asarray(handle["M_200"][:], dtype=np.float64) * mass_unit
        z = float(handle.attrs["Redshift"])
    ndot_out = np.where(np.isfinite(ndot_out), ndot_out, 0.0)
    ndot_total = ndot + ndot_out
    valid = np.isfinite(ndot_total) & (ndot_total > 0.0) & np.isfinite(fesc)
    ndot_esc = F_ESC_CLOUD * (ndot * np.clip(fesc, 0.0, 1.0) + ndot_out)
    return {
        "z": z,
        "volume": box_cmpc**3,
        "gid": gid[valid],
        "mhalo": mhalo[valid],
        "ndot_esc": ndot_esc[valid],
    }


def build_snapshot(snap: int) -> dict[str, object] | None:
    dtm = read_columns(CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5")
    dfree = read_columns(CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5")
    if dtm is None or dfree is None:
        return None
    common, idx_a, idx_b = np.intersect1d(dtm["gid"], dfree["gid"], return_indices=True)
    mhalo = dtm["mhalo"][idx_a]
    esc_dtm = dtm["ndot_esc"][idx_a]
    esc_df = dfree["ndot_esc"][idx_b]
    mass_ok = np.isfinite(mhalo) & (mhalo > 0.0)
    logm = np.log10(mhalo[mass_ok])
    esc_dtm_binned = np.histogram(logm, bins=LOG_MHALO_EDGES, weights=esc_dtm[mass_ok])[0]
    esc_df_binned = np.histogram(logm, bins=LOG_MHALO_EDGES, weights=esc_df[mass_ok])[0]
    print(
        f"[snap {snap:03d}] z={dtm['z']:.3f} matched={common.size:,} "
        f"(dtm {dtm['gid'].size:,} / dustfree {dfree['gid'].size:,}) "
        f"mass_ok={int(mass_ok.sum()):,}"
    )
    return {
        "z": dtm["z"],
        "volume": dtm["volume"],
        "n_matched": common.size,
        "esc_dtm": esc_dtm_binned,
        "esc_dustfree": esc_df_binned,
    }


def load_or_build() -> dict[str, object]:
    if CACHE.exists():
        data = dict(np.load(CACHE, allow_pickle=False))
        if set(int(s) for s in data["snaps"]) == set(SNAPS):
            print(f"[cache] {CACHE}")
            return data
    rows = {}
    for snap in SNAPS:
        row = build_snapshot(snap)
        if row is not None:
            rows[snap] = row
    data: dict[str, object] = {
        "snaps": np.asarray(sorted(rows), dtype=np.int64),
        "log_mhalo_edges": LOG_MHALO_EDGES,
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
    edges = np.asarray(data["log_mhalo_edges"])
    centers = 0.5 * (edges[:-1] + edges[1:])
    dlog = edges[1] - edges[0]
    cmap, norm = redshift_cmap_norm()

    fig, axes = plt.subplots(2, 1, figsize=(3.42, 4.55), sharex=True,
                             gridspec_kw={"hspace": 0.0})
    ax_ratio, ax_cum = axes
    fig.subplots_adjust(left=0.205, right=0.975, bottom=0.105, top=0.985)

    def binned(snap: int):
        vol = float(data[f"snap{snap:03d}_volume"])
        esc_dtm = np.asarray(data[f"snap{snap:03d}_esc_dtm"]) / vol / dlog
        esc_df = np.asarray(data[f"snap{snap:03d}_esc_dustfree"]) / vol / dlog
        # Bins holding a negligible slice of the budget carry no measurable
        # dust signal, only run-to-run scatter. Drop them from both panels.
        share = esc_df / esc_df.sum() if esc_df.sum() > 0 else np.zeros_like(esc_df)
        drawable = (esc_df > 0) & (share >= MIN_BIN_SHARE)
        loss = np.where(drawable, esc_df - esc_dtm, 0.0)
        frac = loss.sum() / esc_df.sum() if esc_df.sum() > 0 else float("nan")
        return esc_dtm, esc_df, drawable, loss, frac

    # One criterion governs both panels and the colour scale: an epoch is
    # plotted only if dust removes a measurable share of its escaped budget.
    # At z >= 10 the net loss is under 1e-4 of the budget and even comes out
    # negative, i.e. the two runs agree to within their own Monte Carlo
    # scatter. Those epochs used to be drawn in the ratio panel anyway, where
    # they were flat lines at unity hidden underneath the later-drawn
    # low-redshift curves, so the colorbar advertised a purple-to-blue range
    # that appeared nowhere in the figure.
    plot_snaps = []
    for snap in snaps:
        frac = binned(snap)[4]
        if frac > MIN_LOSS_FRACTION:
            plot_snaps.append(snap)
        else:
            print(f"[skip] z={float(data[f'snap{snap:03d}_z']):.2f}: net dust loss "
                  f"{frac:+.4%} of the escaped budget, consistent with zero")

    for snap in plot_snaps:
        z = float(data[f"snap{snap:03d}_z"])
        color = cmap(norm(z))
        esc_dtm, esc_df, drawable, loss, _ = binned(snap)

        ratio = np.divide(esc_dtm, esc_df, out=np.full_like(esc_dtm, np.nan),
                          where=drawable)
        # Thinner outline than the cumulative panel below: the binned curves
        # bunch together through the 1e11 turnover, where a wide white edge
        # eats into its neighbours instead of just separating them.
        ax_ratio.plot(10.0**centers, ratio, "-", lw=LINE_LW, color=color,
                      path_effects=line_outline(LINE_LW, extra=0.65), zorder=3.0)

        # 2026-08-22 (Aaron): was F_lost(>M_halo), the cumulative share of the
        # dust loss above a threshold, which by construction ran to 1 at the
        # low-mass end and so said nothing there. Replaced by the cumulative
        # form of the panel above it: the same ratio, but of budgets summed
        # above the threshold rather than within a bin. It tends to the global
        # dust suppression as the threshold falls, not to 1.
        cum_dtm = np.cumsum(np.where(drawable, esc_dtm, 0.0)[::-1])[::-1]
        cum_df = np.cumsum(np.where(drawable, esc_df, 0.0)[::-1])[::-1]
        cum_ratio = np.divide(cum_dtm, cum_df,
                              out=np.full_like(cum_dtm, np.nan), where=cum_df > 0)
        ax_cum.plot(10.0**centers, cum_ratio, "-", lw=LINE_LW, color=color,
                    path_effects=line_outline(LINE_LW, extra=1.45), zorder=3.0)

    # Top trimmed to the physical ceiling (was 1.035; curves run 0.574 at
    # z=4.75 up to 1.001, a hair above 1 from binning noise on a ratio that
    # cannot exceed it). The old axhline(1.0) reference is dropped: with the
    # ylim ending exactly there it would sit on the top spine and not show.
    # Both panels now carry the same kind of ratio, one binned and one
    # cumulative, so they share a y-range and can be read against each other.
    # The lower bound clears the deepest point of either (0.574 binned,
    # 0.579 cumulative, both at z = 4.75).
    ax_ratio.set_ylim(*RATIO_YLIM)
    ax_ratio.set_ylabel(r"$\dot{N}_{\rm esc}\,/\,\dot{N}_{\rm esc}^{\rm no\ dust}$")

    ax_cum.set_ylim(*RATIO_YLIM)
    ax_cum.set_ylabel(
        r"$\dot{N}_{\rm esc}(>M_{\rm halo})\,/\,\dot{N}_{\rm esc}^{\rm no\ dust}(>M_{\rm halo})$"
    )
    ax_cum.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")

    for ax in axes:
        ax.set_xscale("log")
        # 2026-08-22 (Aaron): pinned to the range the data actually occupies.
        # LOG_MHALO_EDGES starts at 1e7.5, but dust does nothing below
        # ~1e11, so the first two decades were a flat line at unity eating a
        # third of the axis.
        ax.set_xlim(*XLIM)
        # Pinned to every decade: LogLocator's automatic thinning drops to
        # every other decade once the tick type is enlarged, which silently
        # removed half the labels when this figure was matched to fig21f.
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=100))
        ax.xaxis.set_minor_locator(
            mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
        ax.tick_params(which="both", direction="in", top=False, right=False,
                       color="black", labelcolor="black")
        ax.tick_params(which="major", length=5.0, width=1.10)
        ax.tick_params(which="minor", length=2.7, width=0.78)
        for spine in ax.spines.values():
            spine.set_color("black")
            spine.set_linewidth(FRAME_LW)
    # hspace=0 puts the two panels edge to edge, so the lower panel's topmost
    # tick label lands on the upper panel's bottom spine. Both axes now carry
    # the same kind of ratio over nearly the same range, so the lower one
    # drops its 1.0 label rather than overprinting there.
    ax_ratio.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_ratio.yaxis.set_minor_locator(mticker.MultipleLocator(0.025))
    ax_cum.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax_cum.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _p: "" if v > 0.999 else f"{v:g}"))
    ax_cum.yaxis.set_minor_locator(mticker.MultipleLocator(0.025))

    # Inset in the ratio panel's lower-left, which is empty at every epoch
    # (dust does nothing below ~1e11 Msun, so every curve sits on the y = 1
    # line over the left two thirds of the axis). Cropped to the redshift
    # range actually plotted, so no part of the bar is unused.
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = paper_inset_colorbar(
        fig, ax_ratio, sm, anchor=(0.045, 0.14), orientation="horizontal")
    zs = [float(data[f"snap{s:03d}_z"]) for s in plot_snaps]
    # Clamp to the shared scale's own range, otherwise the bar renders a blank
    # strip where the requested limit falls outside the colormap.
    zlo = max(norm.vmin, min(zs))
    zhi = min(norm.vmax, max(zs))
    cbar.ax.set_xlim(zlo, zhi)
    # The shared REDSHIFT_TICKS are spaced for the full 4--15 scale, so after
    # cropping to the epochs actually plotted only two of them survive. Step
    # by one in z instead, and fall back to the shared list if that is ever
    # too dense.
    ticks = np.arange(np.ceil(zlo), np.floor(zhi) + 0.5, 1.0)
    if ticks.size < 2 or ticks.size > 9:
        ticks = np.array([t for t in REDSHIFT_TICKS if zlo <= t <= zhi], dtype=float)
    cbar.set_ticks(list(ticks))
    cbar.set_ticklabels([f"{t:g}" for t in ticks])

    # Crop horizontal whitespace only; retain the existing vertical layout.
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    export_bbox = Bbox.from_extents(tight.x0 - 0.025, 0.0,
                                    tight.x1 + 0.025, fig.get_figheight())
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"fig14_dust_comparison_summary.{ext}"
        fig.savefig(out, bbox_inches=export_bbox, pad_inches=0)
        print(f"[saved] {out}")
    plt.close(fig)

    # This script had no copy step, so text/fig kept whatever render was
    # placed there by hand.
    import shutil

    text_fig = ROOT / "text" / "fig" / "fig14_dust_comparison_summary.pdf"
    shutil.copy2(OUT_DIR / "fig14_dust_comparison_summary.pdf", text_fig)
    shutil.copy2(OUT_DIR / "fig14_dust_comparison_summary.png", text_fig.with_suffix(".png"))
    print(f"[sync] {text_fig}", flush=True)


if __name__ == "__main__":
    main()
