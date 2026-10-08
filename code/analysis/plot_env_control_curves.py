#!/usr/bin/env python3
"""What absorbs the environmental f_esc effect: timing or the local field?

fig22 shows that at fixed halo mass the densest tertile is more transparent
than the sparsest, peaking near a ratio of 1.45 at z ~ 6.3, and the paper
stops short of naming a mechanism because the obvious tests did not carry it.

This is that test, resolved in halo mass and with both candidates measured on
the same halos in one pass:

  solid   uncontrolled              the fig22 ratio
  dashed  at fixed z_reion          WHEN the halo's patch was ionized
  dotted  at fixed u_ion            HOW STRONGLY it is irradiated now

Timing barely moves the curve. The local ionizing energy density collapses it
onto the reference band, which identifies the mechanism the paper left open.

Reads the caches written by _env_uion.py (SLURM job env_uion.slurm).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import CACHE_DIR, OUT_DIR  # noqa: E402
from plot_env_ratio_curves import (  # noqa: E402
    FRAME_LW,
    LINE_LW,
    MASS_LIMITS,
    PANEL_GRID,
    REF_BAND,
    line_outline,
    setup_style,
)
from lyc_plot_style import REDSHIFT_TICKS, redshift_cmap_norm  # noqa: E402

# Every epoch _env_uion.py could map to a ren_320 output, i.e. all of
# fig22's snapshots except 024 (no matching ren redshift).
SNAPS = (36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
MIN_COUNT_MARGINAL = 2000
MIN_COUNT_PER_BIN = 200


def cache_path(snap: int, variant: str) -> Path:
    return CACHE_DIR / f"env_uion_snap{snap:03d}_r10_grid256_{variant}.npz"


def median_from_hist(counts: np.ndarray, edges: np.ndarray, min_count: float) -> float:
    total = float(counts.sum())
    if total < min_count:
        return float("nan")
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(np.interp(0.5, np.cumsum(counts) / total, centers))


def curves_for(snap: int, variant: str):
    """(z, log-mass centers, uncontrolled, fixed-z_reion, fixed-u_ion) ratios.

    Each controlled ratio is a matched estimator: the high/low tertile ratio
    is formed inside each control bin, where both tertiles share the same
    value of the control, then averaged over bins weighted by the smaller of
    the two tertile counts so a bin one tertile barely occupies cannot
    dominate.
    """
    with np.load(cache_path(snap, variant), allow_pickle=False) as d:
        z = float(np.asarray(d["z"]))
        fesc_edges = np.asarray(d["fesc_edges"], dtype=np.float64)
        mass_edges = np.asarray(d["mass_edges"], dtype=np.float64)
        hists = {k: np.asarray(d[f"hist_{k}"], dtype=np.float64)
                 for k in ("zreion", "uion")}

    n_mass = hists["uion"].shape[1]
    out = {"uncontrolled": np.full(n_mass, np.nan),
           "zreion": np.full(n_mass, np.nan),
           "uion": np.full(n_mass, np.nan)}

    for j in range(n_mass):
        # The marginal is the same whichever control the histogram was
        # sliced by, so it comes from one of them.
        lo = median_from_hist(hists["uion"][0, j].sum(axis=0), fesc_edges,
                              MIN_COUNT_MARGINAL)
        hi = median_from_hist(hists["uion"][2, j].sum(axis=0), fesc_edges,
                              MIN_COUNT_MARGINAL)
        if np.isfinite(lo) and np.isfinite(hi) and lo > 0.0:
            out["uncontrolled"][j] = hi / lo

        for key, hist in hists.items():
            ratios, weights = [], []
            for k in range(hist.shape[2]):
                lo_k = median_from_hist(hist[0, j, k], fesc_edges, MIN_COUNT_PER_BIN)
                hi_k = median_from_hist(hist[2, j, k], fesc_edges, MIN_COUNT_PER_BIN)
                if np.isfinite(lo_k) and np.isfinite(hi_k) and lo_k > 0.0:
                    ratios.append(hi_k / lo_k)
                    weights.append(min(hist[0, j, k].sum(), hist[2, j, k].sum()))
            if ratios:
                out[key][j] = float(np.average(ratios, weights=weights))

    centers = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    return z, centers, out["uncontrolled"], out["zreion"], out["uion"]


# The mass bin the printed table quotes: the text's own location for the
# transient ("the ratio at log10 Mhalo ~ 9.4"), which is also each epoch's
# peak bin.
SUMMARY_LOGM = 9.4


def style_panel(ax, show_ylabel: bool) -> None:
    ax.axhspan(1.0 - REF_BAND, 1.0 + REF_BAND, color="0.88", alpha=0.55,
               zorder=1, lw=0)
    ax.axhline(1.0, color="0.45", lw=0.9, ls=":", zorder=2)
    # Top matches fig22 (1.47) so peak amplitudes compare across figures;
    # the floor sits below fig22's 0.90 because the fixed-u_ion curves reach
    # 0.901 and would otherwise ride the frame.
    ax.set_ylim(0.88, 1.47)
    if show_ylabel:
        ax.set_ylabel(r"$f_{\rm esc}^{\,\Delta_{10}\,\rm hi}\,/\,"
                      r"f_{\rm esc}^{\,\Delta_{10}\,\rm lo}$")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, which="major", color=PANEL_GRID, lw=0.50, alpha=0.92)
    ax.tick_params(which="both", direction="in", top=False, right=False,
                   color="black", labelcolor="black")
    ax.tick_params(which="major", length=5.0, width=1.10)
    ax.tick_params(which="minor", length=2.7, width=0.78)
    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(FRAME_LW)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()
    setup_style()
    # This figure renders at \textwidth from an ~8.6 in natural width, a
    # slightly gentler shrink than fig22's columnwidth path, so the shared
    # rcParams land within ~4% of fig22's rendered type size. Left as is.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmap, norm = redshift_cmap_norm()

    rows = []
    for snap in SNAPS:
        path = cache_path(snap, args.variant)
        if not path.exists():
            print(f"[skip] snap{snap:03d}: {path.name} missing")
            continue
        z, centers, unc, zr, ui = curves_for(snap, args.variant)
        rows.append((snap, z, centers, unc, zr, ui))
        print(f"[cache] snap{snap:03d}  z={z:.2f}")

    # 2026-08-22, third layout. One panel with 39 curves drowned the answer;
    # the two-panel summary answered but threw away twelve epochs of mass
    # structure. Small multiples keep everything: three panels, one per
    # conditioning, each drawn exactly like fig22 (all epochs, full mass
    # resolution, redshift colours), sharing the y axis so the comparison is
    # purely spatial. The result is read as a shape: the middle panel still
    # looks like the left one, the right panel is flat.
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.30), sharey=True)
    panel_left, panel_right, panel_top = 0.085, 0.972, 0.845
    fig.subplots_adjust(left=panel_left, right=panel_right, bottom=0.150,
                        top=panel_top, wspace=0.0)

    panels = (("All halos", 3), (r"Fixed $z_{\rm reion}$", 4),
              (r"Fixed $u_{\rm ion}$", 5))
    zs = [r[1] for r in rows]
    for ipan, (ax, (title, col)) in enumerate(zip(axes, panels)):
        style_panel(ax, show_ylabel=(ipan == 0))
        for row in sorted(rows, key=lambda r: -r[1]):
            _snap, z, centers, unc, zr, ui = row
            vals = row[col]
            ok = (np.isfinite(vals) & (centers >= MASS_LIMITS[0])
                  & (centers <= MASS_LIMITS[1]))
            if not np.any(ok):
                continue
            ax.plot(10.0 ** centers[ok], vals[ok], color=cmap(norm(z)),
                    lw=LINE_LW, path_effects=line_outline(LINE_LW, extra=1.0),
                    zorder=3.5)
        ax.set_xscale("log")
        ax.set_xlim(10.0 ** MASS_LIMITS[0], 10.0 ** MASS_LIMITS[1])
        # Every decade gets a major tick; the label at each shared panel
        # boundary is dropped on one side so 10^12 and 10^8 do not collide.
        import matplotlib.ticker as mticker
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=100))
        ax.xaxis.set_minor_locator(
            mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1,
                               numticks=100))
        hide_last = ipan < 2
        hide_first = ipan > 0
        def fmt(v, _pos, hide_first=hide_first, hide_last=hide_last):
            e = int(round(np.log10(v)))
            if abs(v - 10.0 ** e) / 10.0 ** e > 1e-6:
                return ""
            if (hide_last and e >= 12) or (hide_first and e <= 8):
                return ""
            return rf"$10^{{{e}}}$"
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(fmt))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.annotate(title, (0.05, 0.955), xycoords="axes fraction",
                    ha="left", va="top", fontsize=12.2, color="0.12",
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="white",
                              edgecolor="none", alpha=0.80))
    axes[1].set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")

    # Redshift colorbar spanning all three panels, fig22's construction.
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([panel_left, panel_top, panel_right - panel_left, 0.030])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    z_lo, z_hi = min(zs), max(zs)
    cb.ax.set_xlim(z_lo, z_hi)
    zt = np.arange(np.ceil(z_lo), np.floor(z_hi) + 0.5, 1.0)
    if zt.size < 2:
        zt = np.asarray([t for t in REDSHIFT_TICKS if z_lo <= t <= z_hi],
                        dtype=float)
    cb.set_ticks(list(zt))
    cb.set_ticklabels([f"{t:g}" for t in zt])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Redshift", labelpad=4)
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(FRAME_LW)
    cb.ax.tick_params(which="major", direction="in", color="black",
                      labelcolor="black", length=5.0, width=1.05)

    out = OUT_DIR / f"fig23_env_control_curves_{args.variant}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    if args.variant == env.VARIANT:
        import shutil

        root = Path(__file__).resolve().parents[2]
        text_fig = root / "text" / "fig" / "fig23_env_control_curves.pdf"
        text_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        print(f"[sync] {text_fig}", flush=True)

    print(f"\nratio at log10 M ~ {SUMMARY_LOGM:g}:")
    print("   z     uncontrolled   fixed z_reion   fixed u_ion")
    for _snap, z, centers, unc, zr, ui in sorted(rows, key=lambda r: -r[1]):
        j = int(np.argmin(np.abs(centers - SUMMARY_LOGM)))
        if not np.isfinite(unc[j]):
            continue
        print(f" {z:5.2f}      {unc[j]:.3f}          {zr[j]:.3f}         {ui[j]:.3f}")


if __name__ == "__main__":
    main()
