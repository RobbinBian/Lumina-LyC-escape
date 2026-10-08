#!/usr/bin/env python3
"""Is the environmental f_esc excess just reionization timing? (fig23)

fig22 shows that at fixed halo mass the densest tertile of the volume is more
transparent than the sparsest, peaking at a ratio of ~1.45 near z ~ 6.3. The
surviving explanation after _env_bubble_membership.py falsified instantaneous
ionization was TIMING: overdense regions reionize earlier, so their gas has
had longer to be photoheated and photoevaporated.

This figure is the control. Solid curves repeat fig22's ratio for the five
epochs where the z_reion sampling was run; dashed curves are the same ratio
measured at FIXED z_reion, by taking the high/low ratio inside each bin of the
precomputed ReionizationRedshift field and averaging over those bins. If
timing were the mechanism the dashed curves would collapse onto unity. They
do not: at the peak epochs the control removes under 13 per cent of the
excess.

Reads the caches written by _env_zreion.py (SLURM job env_zreion.slurm).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe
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

# The epochs _env_zreion.py sampled.
SNAPS = (57, 74, 92, 97, 111)
# Minimum halos in a (tertile, mass) cell before its median is used. Matches
# the spirit of fig22's MIN_COUNT but applies per z_reion bin too, where the
# same halos are split ~16 ways, so it has to be far smaller.
MIN_COUNT_MARGINAL = 2000
MIN_COUNT_PER_ZBIN = 200


def cache_path(snap: int, variant: str) -> Path:
    return CACHE_DIR / f"env_zreion_snap{snap:03d}_r10_grid256_{variant}.npz"


def median_from_hist(counts: np.ndarray, edges: np.ndarray, min_count: float) -> float:
    total = float(counts.sum())
    if total < min_count:
        return float("nan")
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(np.interp(0.5, np.cumsum(counts) / total, centers))


def ratios_for(snap: int, variant: str):
    """Return (z, log-mass centers, uncontrolled ratio, z_reion-controlled ratio).

    The controlled ratio is a matched estimator: the high/low ratio is formed
    inside each z_reion bin, where both tertiles are by construction at the
    same reionization epoch, then averaged over bins weighted by the smaller
    of the two tertile counts. Weighting by the minimum keeps bins where one
    tertile is barely represented from dominating.
    """
    with np.load(cache_path(snap, variant), allow_pickle=False) as d:
        z = float(np.asarray(d["z"]))
        hist = np.asarray(d["hist"], dtype=np.float64)  # (env, mass, zreion, fesc)
        fesc_edges = np.asarray(d["fesc_edges"], dtype=np.float64)
        mass_edges = np.asarray(d["mass_edges"], dtype=np.float64)

    n_mass, n_zr = hist.shape[1], hist.shape[2]
    uncontrolled = np.full(n_mass, np.nan)
    controlled = np.full(n_mass, np.nan)

    for j in range(n_mass):
        lo = median_from_hist(hist[0, j].sum(axis=0), fesc_edges, MIN_COUNT_MARGINAL)
        hi = median_from_hist(hist[2, j].sum(axis=0), fesc_edges, MIN_COUNT_MARGINAL)
        if np.isfinite(lo) and np.isfinite(hi) and lo > 0.0:
            uncontrolled[j] = hi / lo

        per_bin, weights = [], []
        for k in range(n_zr):
            lo_k = median_from_hist(hist[0, j, k], fesc_edges, MIN_COUNT_PER_ZBIN)
            hi_k = median_from_hist(hist[2, j, k], fesc_edges, MIN_COUNT_PER_ZBIN)
            if np.isfinite(lo_k) and np.isfinite(hi_k) and lo_k > 0.0:
                per_bin.append(hi_k / lo_k)
                weights.append(min(hist[0, j, k].sum(), hist[2, j, k].sum()))
        if per_bin:
            controlled[j] = float(np.average(per_bin, weights=weights))

    centers = 0.5 * (mass_edges[:-1] + mass_edges[1:])
    return z, centers, uncontrolled, controlled


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmap, norm = redshift_cmap_norm()

    # Same geometry as fig22 so the two read as a pair.
    panel_left, panel_right, panel_top = 0.205, 0.935, 0.835
    fig, ax = plt.subplots(figsize=(3.9, 3.35))
    fig.subplots_adjust(left=panel_left, right=panel_right, bottom=0.175, top=panel_top)

    ax.axhspan(1.0 - REF_BAND, 1.0 + REF_BAND, color="0.88", alpha=0.55, zorder=1, lw=0)
    ax.axhline(1.0, color="0.45", lw=0.9, ls=":", zorder=2)

    zs, rows = [], []
    for snap in SNAPS:
        path = cache_path(snap, args.variant)
        if not path.exists():
            print(f"[skip] snap{snap:03d}: {path.name} missing")
            continue
        z, centers, unc, ctrl = ratios_for(snap, args.variant)
        ok = np.isfinite(unc) & np.isfinite(ctrl)
        inside = ok & (centers >= MASS_LIMITS[0]) & (centers <= MASS_LIMITS[1])
        if not np.any(inside):
            continue
        zs.append(z)
        rows.append((z, 10.0 ** centers[inside], unc[inside], ctrl[inside]))
        print(f"[cache] snap{snap:03d}: {path.name}  z={z:.2f}  {int(inside.sum())} bins")

    # High z first so the large-amplitude late curves sit on top, as in fig22.
    for z, x, unc, ctrl in sorted(rows, key=lambda r: -r[0]):
        color = cmap(norm(z))
        ax.plot(x, unc, color=color, lw=LINE_LW,
                path_effects=line_outline(LINE_LW, extra=1.0), zorder=3.5)
        ax.plot(x, ctrl, color=color, lw=LINE_LW * 0.62, ls="--",
                path_effects=line_outline(LINE_LW * 0.62, extra=0.8), zorder=3.6)

    ax.set_xscale("log")
    ax.set_xlim(10.0 ** MASS_LIMITS[0], 10.0 ** MASS_LIMITS[1])
    ax.set_ylim(0.90, 1.47)  # identical to fig22, so the peaks compare by eye
    ax.set_xlabel(r"$M_{\rm halo}\ [{\rm M}_\odot]$")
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

    ax.legend(
        handles=[
            Line2D([], [], color="0.2", lw=LINE_LW, label="All halos"),
            Line2D([], [], color="0.2", lw=LINE_LW * 0.62, ls="--",
                   label=r"Fixed $z_{\rm reion}$"),
        ],
        # Upper right: every curve has fallen back to ~1 by 1e11, so the
        # top-right corner is empty at all five epochs, whereas upper left
        # sits on the z ~ 6 peak.
        loc="upper right", handlelength=1.7, borderpad=0.32, labelspacing=0.24,
        frameon=True, facecolor="white", edgecolor="none", framealpha=0.78,
    )

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([panel_left, panel_top, panel_right - panel_left, 0.028])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    z_lo, z_hi = min(zs), max(zs)
    cb.ax.set_xlim(z_lo, z_hi)
    # The shared REDSHIFT_TICKS step by 2 over the full 4-15 scale, so
    # cropping to these five epochs (5.2-8.9) leaves a single tick. Step by
    # one instead, as fig14's colorbar does for the same reason.
    zt = np.arange(np.ceil(z_lo), np.floor(z_hi) + 0.5, 1.0)
    if zt.size < 2:
        zt = np.asarray([t for t in REDSHIFT_TICKS if z_lo <= t <= z_hi], dtype=float)
    cb.set_ticks(list(zt))
    cb.set_ticklabels([f"{t:g}" for t in zt])
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.set_label("Redshift", labelpad=4)
    cb.outline.set_edgecolor("black")
    cb.outline.set_linewidth(FRAME_LW)
    cb.ax.tick_params(which="major", direction="in", color="black",
                      labelcolor="black", length=5.0, width=1.05)

    out = OUT_DIR / f"fig23_env_zreion_control_{args.variant}.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    if args.variant == env.VARIANT:
        import shutil

        root = Path(__file__).resolve().parents[2]
        text_fig = root / "text" / "fig" / "fig23_env_zreion_control.pdf"
        text_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        print(f"[sync] {text_fig}", flush=True)

    print("\nexcess removed by controlling for z_reion, at each epoch's peak bin:")
    for z, _x, unc, ctrl in sorted(rows, reverse=True):
        j = int(np.nanargmax(unc))
        removed = 1.0 - (ctrl[j] - 1.0) / (unc[j] - 1.0)
        print(f"  z={z:5.2f}  {unc[j]:.3f} -> {ctrl[j]:.3f}   {100 * removed:5.1f}%")


if __name__ == "__main__":
    main()
