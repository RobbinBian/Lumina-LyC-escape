#!/usr/bin/env python3
"""LyC escape and the escaped photon budget on the (M_200, Delta_R) plane.

Two rows, one argument each:

  Top -- median total escape fraction.  The colour scale is LINEAR and zoomed
  to the range the data actually occupies (0.05-0.18).  On a wide log scale
  every cell saturates into one shade and any environmental structure is
  invisible; zoomed, the iso-colour contours become readable, and the claim
  "f_esc is a function of halo mass alone" is exactly the statement that they
  run VERTICALLY.  Departures from vertical are the environmental effect, and
  can be judged by eye rather than inferred from a ratio.

  Bottom -- share of the escaped ionizing photon budget per cell.  This is
  where the large, robust environmental signal lives: the budget peak marches
  from ~10^9 to ~10^11.5 Msun as reionization proceeds and sits systematically
  above Delta_R = 1, because overdense regions build massive halos first.  The
  clustering of reionization's sources is inherited through the mass function,
  not through f_esc.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    F_ESC_CLOUD,
    OUT_DIR,
    hist_quantile_from_edges,
    resolve_catalog_dir,
    setup_style,
)

# Columns are chosen to do two jobs at once: the outer ones give the long
# lever arm the bottom row needs to show the budget marching up in mass, and
# the inner quartet (6.29 / 5.99 / 5.73 / 5.23) brackets the environmental
# spike so that its confinement to a SINGLE snapshot is visible rather than
# asserted. 102 (z=5.73) added 2026-08-11, the revival check for the z=5.99
# (097) anomaly now that its catalog is complete.
SNAPS = (36, 57, 92, 97, 102, 111, 121)
Z_REION_END = 5.99   # snapshot coinciding with the end of reionization here
MIN_COUNT = 100
SPREAD_MIN_COUNT = 2000  # per cell, for the quoted across-Delta spread
FESC_LIMITS = (0.05, F_ESC_CLOUD)
SHARE_LIMITS = (1.0e-6, 1.0e-1)
MASS_LIMITS = (7.5, 13.0)
DELTA_LIMITS = (-1.2, 1.5)
CMAP_FESC = "magma"       # sequential, monotonic lightness -- not a rainbow
CMAP_SHARE = "viridis"


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cum = np.cumsum(w)
    return float(np.interp(q * cum[-1], cum, v))


def across_delta_spread(med: np.ndarray, cnt: np.ndarray) -> tuple[float, float]:
    """Count-weighted 16-84% spread of median f_esc along Delta, at fixed mass.

    Deliberately NOT max-minus-min: that statistic is set by whichever sparse
    cell sits at the edge of the sampled Delta range, and it reported a
    spurious 46% environmental effect at z=5.00 where the tertile ratio is
    1.004.  Returns (median spread over mass bins, the f_esc level it sits on).
    """
    spreads, levels = [], []
    for i in range(med.shape[0]):
        m = np.isfinite(med[i]) & (cnt[i] >= SPREAD_MIN_COUNT)
        if m.sum() < 5 or cnt[i][m].sum() < 20000:
            continue
        v, w = med[i][m], cnt[i][m]
        spreads.append(_weighted_quantile(v, w, 0.84) - _weighted_quantile(v, w, 0.16))
        levels.append(_weighted_quantile(v, w, 0.5))
    if not spreads:
        return float("nan"), float("nan")
    return float(np.median(spreads)), float(np.median(levels))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()

    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for snap in SNAPS:
        _, tag = resolve_catalog_dir(snap, variant=args.variant)
        p = CACHE_DIR / f"env_plane_snap{snap:03d}_r10_grid256_{args.variant}{tag}.npz"
        if not p.exists():
            print(f"  [missing] {p.name}", flush=True)
            continue
        with np.load(p, allow_pickle=False) as d:
            rows.append({k: d[k] for k in d.files})
    if not rows:
        raise SystemExit("no (M,Delta) plane caches found -- run _env_plane.py first")
    rows.sort(key=lambda r: float(np.asarray(r["z"])), reverse=True)

    n = len(rows)
    fig, axes = plt.subplots(
        # Natural width == \textwidth of the two-column class, so the
        # \includegraphics does no scaling and the type renders at the
        # size setup_style() asks for.
        2, n, figsize=(9.2, 4.2), sharex=True, sharey=True,
        gridspec_kw={"wspace": 0.0, "hspace": 0.0},
    )
    axes = np.atleast_2d(axes)

    fesc_norm = Normalize(*FESC_LIMITS)
    share_norm = LogNorm(*SHARE_LIMITS)
    cmap_f = plt.get_cmap(CMAP_FESC).copy()
    cmap_s = plt.get_cmap(CMAP_SHARE).copy()
    for cm in (cmap_f, cmap_s):
        cm.set_bad("white")

    for col, row in enumerate(rows):
        z = float(np.asarray(row["z"]))
        me = np.asarray(row["mass_edges"], dtype=np.float64)
        de = np.asarray(row["delta_edges"], dtype=np.float64)
        fe = np.asarray(row["fesc_edges"], dtype=np.float64)
        cnt = np.asarray(row["count"], dtype=np.float64)
        ndot_esc = np.asarray(row["ndot_esc"], dtype=np.float64)
        hist = np.asarray(row["fesc_hist"], dtype=np.float64)

        med = hist_quantile_from_edges(fe, hist, 0.5, min_count=MIN_COUNT)
        med = np.where(cnt >= MIN_COUNT, med, np.nan)
        share = ndot_esc / max(float(ndot_esc.sum()), 1.0)
        share = np.where(share > 0, share, np.nan)

        axes[0, col].pcolormesh(me, de, np.ma.masked_invalid(med).T,
                                cmap=cmap_f, norm=fesc_norm, shading="flat", rasterized=True)
        axes[1, col].pcolormesh(me, de, np.ma.masked_invalid(share).T,
                                cmap=cmap_s, norm=share_norm, shading="flat", rasterized=True)
        # Quote the across-Delta spread in-panel: the reader should not have to
        # judge "are these stripes vertical?" by eye alone.
        spread, level = across_delta_spread(med, cnt)
        if np.isfinite(spread):
            axes[0, col].text(
                0.04, 0.03, rf"$\delta_\Delta={100*spread/level:.1f}\%$",
                transform=axes[0, col].transAxes, ha="left", va="bottom",
                fontsize=6.6, color="0.15",
            )
        # No emphasis on any single column: the delta_Delta numbers are the
        # quantification, and one of them being an outlier is for the reader
        # to see, not for the figure to argue.
        axes[0, col].set_title(rf"$z={z:.2f}$")
        for r in (0, 1):
            axes[r, col].axhline(0.0, color="0.55", lw=0.6, ls=":")
            axes[r, col].set_xlim(*MASS_LIMITS)
            axes[r, col].set_ylim(*DELTA_LIMITS)
            axes[r, col].set_xticks([8, 10, 12])

    axes[0, 0].set_ylabel(r"$\log_{10}\Delta_{10}$")
    axes[1, 0].set_ylabel(r"$\log_{10}\Delta_{10}$")
    # one shared x label rather than the same string under every column
    fig.supxlabel(r"$\log_{10}(M_{200}/M_\odot)$", fontsize=8.8, y=0.015)

    cb_f = fig.colorbar(
        plt.cm.ScalarMappable(norm=fesc_norm, cmap=cmap_f),
        ax=axes[0, :].tolist(), pad=0.012, aspect=15, shrink=0.86,
    )
    cb_f.set_label(r"median $f_{\rm esc}$")
    cb_s = fig.colorbar(
        plt.cm.ScalarMappable(norm=share_norm, cmap=cmap_s),
        ax=axes[1, :].tolist(), pad=0.012, aspect=15, shrink=0.86,
    )
    cb_s.set_label(r"escaped photon share")

    out = OUT_DIR / f"fig_env_plane_{args.variant}.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)

    print("\nacross-Delta spread of median f_esc at fixed mass (robust):")
    for row in rows:
        z = float(np.asarray(row["z"]))
        fe = np.asarray(row["fesc_edges"])
        cnt = np.asarray(row["count"], dtype=np.float64)
        hist = np.asarray(row["fesc_hist"], dtype=np.float64)
        med = np.where(cnt >= MIN_COUNT, hist_quantile_from_edges(fe, hist, 0.5, MIN_COUNT), np.nan)
        spread, level = across_delta_spread(med, cnt)
        if np.isfinite(spread):
            print(f"  z={z:6.3f}: {spread:.4f} = {100*spread/level:5.1f}% of f_esc")


if __name__ == "__main__":
    main()
