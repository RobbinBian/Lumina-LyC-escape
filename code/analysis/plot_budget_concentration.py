#!/usr/bin/env python3
"""Concentration of the LyC photon budget across the halo population.

Cumulative share of the global escaped (solid) and intrinsic (dashed)
photon rates contributed by the brightest fraction of sources, one Lorenz
curve per snapshot, colored by redshift. Gini coefficients and
top-percentile shares are still exported to the summary text file (quoted
directly in the paper text) but are no longer plotted as a separate panel.

Source definition matches the corrected global emissivity: top-level catalog
rows plus outside_only rows. Reconstruct main-row rates from the raw fields
so the ISM factor multiplies internal and external escape exactly once.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, MultipleLocator
from matplotlib.transforms import Bbox

from lyc_plot_style import redshift_cmap_norm
from lyc_plot_style import paper_redshift_colorbar, redshift_figure_bbox

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "budget_concentration_v2_dustfree_all15.npz"
F_ESC_ISM = 0.18
CHUNK = 1_000_000

# 2026-08-19: extended to every usable snapshot. All 14 clear
# _diag_vintage_crossing.py at 0.00% and _diag_gid_gaps.py finds no
# structural gap. 126/136 are deliberately absent, they come from the
# continuation run with an imposed uniform UVB plus self-shielding, so
# they are not a continuation of this redshift sequence.
SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
# Brightest-fraction grid for the stored cumulative-share curves.
FRAC_GRID = np.logspace(-6.0, 0.0, 241)
TOP_FRACTIONS = (1.0e-3, 1.0e-2, 1.0e-1)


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
            # 2026-08-11: sized so that the rendered text matches fig06c once
            # LaTeX scales this PDF to \columnwidth.
            "font.size": 12.24,
            "axes.labelsize": 13.10,
            "xtick.labelsize": 11.26,
            "ytick.labelsize": 11.26,
            "legend.fontsize": 10.53,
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


def style_panel(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.55, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False, color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    # tick_params(zorder=...) sets each Tick sub-artist's own zorder, but
    # Axes.draw() paints the whole XAxis/YAxis container as one unit at the
    # container's zorder, so that per-tick value never affects paint order
    # against the data lines. The container zorder is what actually needs
    # raising above the lines (zorder=3.0/0 for the Lorenz curves).
    ax.xaxis.set_zorder(10)
    ax.yaxis.set_zorder(10)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)


class MainTickOverlay(Artist):
    """Redraw main tick marks above child axes without raising the grid."""

    def draw(self, renderer) -> None:
        if not self.get_visible():
            return
        for axis in (self.axes.xaxis, self.axes.yaxis):
            for tick in axis._update_ticks():
                if tick.get_visible():
                    tick.tick1line.draw(renderer)
                    tick.tick2line.draw(renderer)
        self.stale = False


def read_source_rates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return intrinsic and escaped rates with the global-budget selection."""
    parts_int, parts_esc = [], []
    with h5py.File(path, "r") as handle:
        for start in range(0, len(handle["Ndot_int"]), CHUNK):
            sl = slice(start, start + CHUNK)
            intrinsic = np.asarray(handle["Ndot_int"][sl], dtype=np.float64)
            transmission = np.asarray(handle["f_esc"][sl], dtype=np.float64)
            outside = (np.asarray(handle["Ndot_outside"][sl], dtype=np.float64)
                       if "Ndot_outside" in handle else np.zeros_like(intrinsic))
            outside = np.where(np.isfinite(outside) & (outside > 0.0), outside, 0.0)
            total = intrinsic + outside
            valid = np.isfinite(total) & (total > 0.0) & np.isfinite(transmission)
            parts_int.append(total[valid])
            parts_esc.append(F_ESC_ISM * (
                intrinsic[valid] * np.clip(transmission[valid], 0.0, 1.0) + outside[valid]
            ))
        if "outside_only" in handle:
            group = handle["outside_only"]
            for start in range(0, len(group["Ndot_int_corr"]), CHUNK):
                sl = slice(start, start + CHUNK)
                intrinsic = np.asarray(group["Ndot_int_corr"][sl], dtype=np.float64)
                escaped = np.asarray(group["Ndot_esc_corr"][sl], dtype=np.float64)
                valid = np.isfinite(intrinsic) & (intrinsic > 0.0) & np.isfinite(escaped)
                parts_int.append(intrinsic[valid])
                parts_esc.append(escaped[valid])
    return np.concatenate(parts_int), np.concatenate(parts_esc)


def concentration_stats(values: np.ndarray) -> dict[str, np.ndarray | float]:
    """Cumulative brightest-fraction shares, Gini, and top-percentile shares."""
    vals = values[np.isfinite(values) & (values > 0.0)]
    n = vals.size
    vals = np.sort(vals)[::-1]  # brightest first
    total = float(np.sum(vals))
    cum = np.cumsum(vals) / total
    src_frac = np.arange(1, n + 1, dtype=np.float64) / n
    share_curve = np.interp(FRAC_GRID, src_frac, cum, left=np.nan)
    top_shares = np.interp(TOP_FRACTIONS, src_frac, cum)
    # Gini from the ascending Lorenz curve.
    asc = vals[::-1]
    lorenz = np.cumsum(asc) / total
    gini = 1.0 - 2.0 * float(np.trapz(lorenz, dx=1.0 / n))
    total_squared = float(np.sum(vals * vals))
    neff = total * total / total_squared if total > 0 else np.nan
    return {"share_curve": share_curve, "top_shares": top_shares, "gini": gini,
            "n": n, "neff": neff, "total": total, "total_squared": total_squared}


def build_cache(force: bool = False) -> dict[str, np.ndarray]:
    snaps = [snap for snap in SNAPS if (CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5").exists()]
    signatures = np.asarray([
        (path.stat().st_size, path.stat().st_mtime_ns)
        for snap in snaps
        for path in [CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"]
    ], dtype=np.int64)
    if CACHE.exists() and not force:
        with np.load(CACHE) as data:
            if (np.array_equal(data["source_snaps"], snaps)
                    and np.array_equal(data["catalog_signatures"], signatures)
                    and float(data["fesc_ism"]) == F_ESC_ISM):
                return dict(data)
    payload: dict[str, np.ndarray] = {
        "frac_grid": FRAC_GRID, "top_fractions": np.asarray(TOP_FRACTIONS),
        "source_snaps": np.asarray(snaps), "catalog_signatures": signatures,
        "fesc_ism": np.asarray(F_ESC_ISM),
    }
    for snap in snaps:
        path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
        print(f"[read] {path}", flush=True)
        with h5py.File(path, "r") as f:
            z = float(f.attrs["Redshift"])
        intr, esc = read_source_rates(path)
        for label, vals in (("esc", esc), ("int", intr)):
            stats = concentration_stats(vals)
            payload[f"snap{snap:03d}_{label}_share_curve"] = stats["share_curve"]
            payload[f"snap{snap:03d}_{label}_top_shares"] = stats["top_shares"]
            payload[f"snap{snap:03d}_{label}_gini"] = np.asarray(stats["gini"])
            payload[f"snap{snap:03d}_{label}_neff"] = np.asarray(stats["neff"])
            payload[f"snap{snap:03d}_{label}_n"] = np.asarray(stats["n"])
            payload[f"snap{snap:03d}_{label}_total"] = np.asarray(stats["total"])
            payload[f"snap{snap:03d}_{label}_total_squared"] = np.asarray(stats["total_squared"])
        payload[f"snap{snap:03d}_z"] = np.asarray(z)
        print(f"[stats] z={z:.4f}, N_eff,esc={payload[f'snap{snap:03d}_esc_neff']:.6f}", flush=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_name(f"{CACHE.stem}.tmp{CACHE.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(CACHE)
    print(f"[write] {CACHE}", flush=True)
    return payload


def plot(payload: dict[str, np.ndarray]) -> None:
    setup_style()
    snaps = [s for s in SNAPS if f"snap{s:03d}_z" in payload]
    zs = {s: float(payload[f"snap{s:03d}_z"]) for s in snaps}
    cmap, norm = redshift_cmap_norm()

    # Slim top gridspec row for a horizontal colorbar, same layout
    # convention as plot_fig5_fig6_catalog_style.py's plot_fig5() and the
    # redesigned fig09c.
    fig = plt.figure(figsize=(3.42, 3.15))
    fig.patch.set_facecolor(FIG_BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.060, 1.0], hspace=0.0)
    cax = fig.add_subplot(gs[0])
    ax_c = fig.add_subplot(gs[1])
    # N_eff rides inside the Lorenz panel rather than in a panel of its own:
    # it is the same statement as the curves, read as an absolute count
    # instead of a shape, and a separate panel doubled the figure height to
    # say it. It sits on the left, where every curve is still near zero,
    # instead of the lower right, where it covered the high-redshift tails.
    # Its own y axis is mirrored to the right (below), so nothing protrudes
    # from its left edge and the panel can start hard against the main
    # spine, which buys the extra width.
    ax_n = ax_c.inset_axes([0.0, 0.690, 0.430, 0.310])
    style_panel(ax_c)
    tick_overlay = MainTickOverlay()
    tick_overlay.set_zorder(30)
    ax_c.add_artist(tick_overlay)

    # --- Lorenz curves of the escaped/intrinsic photon budget --------------
    main_lw, dashed_lw = 2.0, 1.7
    for s in sorted(snaps, key=lambda s: zs[s]):
        color = cmap(norm(zs[s]))
        for label, ls, lw in (("esc", "-", main_lw), ("int", "--", dashed_lw)):
            curve = np.asarray(payload[f"snap{s:03d}_{label}_share_curve"], dtype=np.float64)
            ax_c.plot(
                FRAC_GRID, curve, ls=ls, lw=lw, color=color,
                alpha=0.96 if ls == "--" else 1.0,
                path_effects=line_outline(lw, extra=1.05 if ls == "--" else 1.15),
                zorder=3.0,
            )

    ax_c.axvline(1.0e-2, color="0.55", lw=0.9, ls=":", zorder=0)
    ax_c.set_xscale("log")
    ax_c.set_xlim(8.0e-6, 1.0)
    ax_c.set_ylim(0.0, 1.0)
    ax_c.set_xlabel(r"$\mathrm{Brightest\ Fraction\ of\ Sources}$")
    ax_c.set_ylabel(r"$\mathrm{Cumulative\ Photon\ Share}$")
    # Pinned explicitly: LogLocator("auto") thins the major decade step (and
    # drops minors along with it) once the visible range crosses a threshold
    # decade count, which the xlim change above triggered silently.
    ax_c.xaxis.set_major_locator(LogLocator(base=10.0, numticks=100))
    ax_c.xaxis.set_major_formatter(LogFormatterMathtext())
    ax_c.xaxis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    ax_c.yaxis.set_major_locator(MultipleLocator(0.2))
    ax_c.yaxis.set_minor_locator(MultipleLocator(0.05))
    # Kept as an artist: a second ax_c.legend() call further down would
    # otherwise replace this one rather than sit beside it.
    leg1 = ax_c.legend(
        handles=[
            Line2D([0], [0], color="0.15", lw=1.8, ls="-", label="Escaped",
                   path_effects=line_outline(1.8, extra=1.15)),
            Line2D([0], [0], color="0.15", lw=1.6, ls="--", label="Intrinsic",
                   path_effects=line_outline(1.6, extra=1.05)),
        ],
        loc="lower right", handlelength=1.9, borderpad=0.30, labelspacing=0.28,
    )
    ax_c.add_artist(leg1)

    # The inset complements the fractional concentration with an effective count.
    z_arr = np.array([zs[s] for s in snaps])
    order = np.argsort(z_arr)
    z_arr = z_arr[order]
    snaps_z = [snaps[i] for i in order]
    from plot_global_emissivity_overview import cosmic_time_gyr, read_plot_cosmology
    omega_m, omega_l, h = read_plot_cosmology(121)

    def x_from_z(z):
        return -cosmic_time_gyr(z, omega_m=omega_m, omega_l=omega_l, h=h)

    x_arr = x_from_z(z_arr)
    n_tot = np.array([float(payload[f"snap{s:03d}_esc_n"]) for s in snaps_z])
    for label, colour, ls in (("esc", "#1f4e79", "-"), ("int", "#8c8c8c", "--")):
        key = f"_{label}_neff"
        if f"snap{snaps_z[0]:03d}{key}" not in payload:
            continue
        neff = np.array([float(payload[f"snap{s:03d}{key}"]) for s in snaps_z])
        ax_n.plot(x_arr, neff, color=colour, lw=1.6, ls=ls, zorder=3,
                  label=r"$\dot{N}_{\rm esc}$" if label == "esc"
                  else r"$\dot{N}_{\rm int}$")
    ax_n.plot(x_arr, n_tot, color="0.72", lw=1.1, ls=":", zorder=2,
              label=r"$N_{\rm halo}$")
    ax_n.set_yscale("log")
    # Opaque: the Lorenz curves run straight under the inset and show through
    # a translucent panel, which makes the small numbers hard to read.
    ax_n.set_facecolor(FIG_BG)
    ax_n.patch.set_alpha(1.0)
    ax_n.set_zorder(20)
    # Match the other redshift plots: linear in cosmic time, with low z
    # on the left. Transform the limits and every curve with the same map.
    ax_n.set_xlim(x_from_z(z_arr.min() - 0.3), x_from_z(z_arr.max() + 0.3))
    ax_n.set_xlabel(r"Redshift", fontsize=9.9, labelpad=1.0)
    # The definition on the axis rather than a coined symbol: "N_eff" means
    # nothing to a reader who has not met it, while the participation ratio
    # explains itself.
    ax_n.set_ylabel(r"$\frac{(\sum\dot{N})^2}{\sum\dot{N}^2}$",
                    fontsize=9.0, labelpad=1.0, rotation=0,
                    ha="left", va="center")
    # Ticks and label on the right: the left edge then carries nothing, so the
    # inset can sit flush against the main panel's spine and take the width.
    ax_n.yaxis.tick_right()
    ax_n.yaxis.set_label_position("right")
    ax_n.yaxis.label.set_y(0.8)
    ax_n.tick_params(which="both", direction="in", top=True, right=True,
                     labelsize=9.3, length=2.6, width=0.7, pad=1.5)
    ax_n.tick_params(which="minor", length=1.4)
    # Label the intermediate epochs on the same time-based redshift axis.
    ax_n.set_xticks(x_from_z(np.array([5., 6., 7., 8., 10., 12., 15.])), labels=["5", "6", "7", "8", "10", "12", "15"])
    ax_n.xaxis.set_minor_locator(FixedLocator([]))
    for spine in ax_n.spines.values():
        spine.set_linewidth(0.8)
    # The inset's key sits directly beneath the inset, in two rows, so it reads
    # as part of that panel rather than competing with the Lorenz key, and it
    # no longer occupies the main panel's upper-left corner.
    from matplotlib.lines import Line2D as _L2D
    inset_handles = [
        _L2D([], [], color="#1f4e79", lw=1.6, ls="-"),
        _L2D([], [], color="#8c8c8c", lw=1.6, ls="--"),
        _L2D([], [], color="0.72", lw=1.1, ls=":"),
    ]
    inset_labels = [r"$\dot{N}_{\rm esc}$", r"$\dot{N}_{\rm int}$",
                    r"$N_{\rm halo}$"]
    # Keep the legend transparent; white text outlines ensure legibility.
    leg2 = ax_n.legend(
        # Legend entries fill columns: escaped/intrinsic first, halo below.
        [inset_handles[i] for i in (0, 2, 1)],
        [inset_labels[i] for i in (0, 2, 1)], ncol=2,
        loc="upper left", bbox_to_anchor=(0.0, -0.43),
        fontsize=9.3, handlelength=1.0, columnspacing=0.55,
        borderpad=0.20, handletextpad=0.30, borderaxespad=0.0,
        frameon=False,
    )
    leg2.set_zorder(25)

    # White stroke on the inset text so it stays legible where the Lorenz
    # curves pass close behind the panel edge.
    _stroke = [pe.Stroke(linewidth=1.6, foreground=FIG_BG), pe.Normal()]
    for _t in (list(ax_n.get_xticklabels()) + list(ax_n.get_yticklabels())
               + [ax_n.xaxis.label, ax_n.yaxis.label]
               + list(leg2.get_texts())):
        _t.set_path_effects(_stroke)

    fig.subplots_adjust(left=0.175, right=0.975, bottom=0.135, top=0.905)
    cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
    cax.set_zorder(ax_c.get_zorder() + 1)
    export_bbox = redshift_figure_bbox(fig, cbar)
    # Match fig01c's tight left padding without moving the panels or inset.
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    export_bbox = Bbox.from_extents(tight.x0 - 0.025, export_bbox.y0,
                                    export_bbox.x1, export_bbox.y1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig19_budget_concentration.png"
    fig.savefig(out, bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
    fig.savefig(out.with_suffix(".pdf"), bbox_inches=export_bbox, pad_inches=0, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    import shutil

    text_fig = ROOT / "text" / "fig" / "fig19_budget_concentration.pdf"
    shutil.copy2(out.with_suffix(".pdf"), text_fig)
    shutil.copy2(out, text_fig.with_suffix(".png"))
    print(f"[sync] {text_fig}", flush=True)

    summary = OUT_DIR / "fig19_budget_concentration_summary.txt"
    with open(summary, "w") as fh:
        fh.write("snap z n_esc gini_esc gini_int top0.1%_esc top1%_esc top10%_esc neff_esc neff_int\n")
        for s in snaps:
            t = payload[f"snap{s:03d}_esc_top_shares"]
            fh.write(
                f"{s:03d} {zs[s]:.4f} {int(payload[f'snap{s:03d}_esc_n'])} "
                f"{float(payload[f'snap{s:03d}_esc_gini']):.4f} "
                f"{float(payload[f'snap{s:03d}_int_gini']):.4f} "
                f"{t[0]:.4f} {t[1]:.4f} {t[2]:.4f} "
                f"{float(payload[f'snap{s:03d}_esc_neff']):.6f} "
                f"{float(payload[f'snap{s:03d}_int_neff']):.6f}\n"
            )
    print(f"[write] {summary}", flush=True)


def main() -> None:
    plot(build_cache(force=False))


if __name__ == "__main__":
    main()
