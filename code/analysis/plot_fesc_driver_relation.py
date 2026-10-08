#!/usr/bin/env python3
"""f_esc as a function of its independent physical drivers.

Replaces the single-epoch residual driver maps (fig10_..._z7). Those binned
halos by f_esc and reported the mean driver value per cell, which made two of
the four panels uninformative:

  * l_abs is a radiative-transfer output, not an independent property -- at
    fixed M* it correlates with f_esc at Pearson r = 0.82, so that panel was
    close to a restatement of the axis it was plotted against;
  * the f_esc < 0.3 group holds 0.4% of the population at z = 8.9 but a large
    fraction by z = 4.75, so the "low-escape" curve did not track a fixed kind
    of object across the redshift range.

Here the axes are the other way round: bin by the driver, plot the resulting
median f_esc with its 16-84 range. Both drivers (gas fraction, sSFR) are
measured independently of the radiative transfer, so the relation is a
statement about escape, not about the estimator.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.cm import ScalarMappable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lyc_plot_style import (  # noqa: E402
    redshift_cmap_norm, REDSHIFT_TICKS, REDSHIFT_TICK_LABELS,
)

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
CACHE = CACHE_DIR / "fesc_driver_relation_v2_dustfree.npz"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG = ROOT / "text" / "fig"

MIN_PER_BIN = 200


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8.4,
            "axes.linewidth": 0.9,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 7.0,
            "savefig.dpi": 320,
        }
    )


def _percentiles_from_hist(hist_row: np.ndarray, fesc_c: np.ndarray, qs=(16, 50, 84)):
    """Percentiles of f_esc within one driver bin, from its f_esc histogram."""
    total = hist_row.sum()
    if total < MIN_PER_BIN:
        return np.full(len(qs), np.nan)
    cdf = np.cumsum(hist_row) / total
    return np.array([fesc_c[np.searchsorted(cdf, q / 100.0)] for q in qs])


def plot() -> None:
    if not CACHE.exists():
        raise SystemExit(f"cache missing: {CACHE} (run fesc_driver_relation.slurm)")
    with np.load(CACHE) as d:
        payload = dict(d)

    setup_style()
    cmap, norm = redshift_cmap_norm()
    snaps = [int(s) for s in payload["snaps"]]
    snaps = [s for s in snaps if f"snap{s:03d}_fgas_hist" in payload]

    fesc_edges = payload["fesc_edges"]
    fesc_c = 0.5 * (fesc_edges[1:] + fesc_edges[:-1])
    band = payload["mstar_band"]

    fig, (ax_g, ax_s) = plt.subplots(1, 2, figsize=(7.05, 2.85),
                                     gridspec_kw={"wspace": 0.26})

    for ax, key, edges_key, xlabel in (
        (ax_g, "fgas", "fgas_edges", r"$M_{\rm gas}/M_{200}$"),
        (ax_s, "ssfr", "ssfr_edges", r"${\rm sSFR}_{200}\ [{\rm Gyr}^{-1}]$"),
    ):
        edges = payload[edges_key]
        centers = np.sqrt(edges[1:] * edges[:-1])
        for snap in snaps:
            z = float(payload[f"snap{snap:03d}_z"])
            hist = payload[f"snap{snap:03d}_{key}_hist"]
            pcts = np.array([_percentiles_from_hist(row, fesc_c) for row in hist])
            ok = np.isfinite(pcts[:, 1])
            if np.count_nonzero(ok) < 3:
                continue
            color = cmap(norm(z))
            ax.plot(centers[ok], pcts[ok, 1], "-", lw=1.5, color=color)
        ax.set_xscale("log")
        ax.set_xlim(edges[0], edges[-1])
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(xlabel)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.yaxis.set_minor_locator(mticker.MultipleLocator(0.05))

    ax_g.set_ylabel(r"median $f_{\rm esc}$ (resolved)")
    ax_s.tick_params(labelleft=False)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.165, top=0.845)
    pos = ax_s.get_position()
    cax = fig.add_axes([pos.x0, pos.y1, pos.width, 0.018])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                        orientation="horizontal")
    cbar.set_ticks(REDSHIFT_TICKS)
    cbar.set_ticklabels(REDSHIFT_TICK_LABELS)
    cbar.ax.xaxis.set_ticks_position("top")
    cbar.ax.xaxis.set_label_position("top")
    cbar.ax.tick_params(labelsize=6.6)
    cbar.set_label("Redshift", labelpad=2, fontsize=7.5)

    pos_g = ax_g.get_position()
    lo_e = int(np.log10(band[0]))
    hi_e = int(np.log10(band[1]))
    fig.text(pos_g.x0, pos_g.y1 + 0.035,
             rf"$M_\star = 10^{{{lo_e}}}$-$10^{{{hi_e}}}\,M_\odot$",
             ha="left", va="bottom", fontsize=7.5)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig10_fesc_driver_relation.png"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[write] {out}", flush=True)
    if TEXT_FIG.exists():
        import shutil
        shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG / out.with_suffix(".pdf").name)
        print(f"[sync] {TEXT_FIG / out.with_suffix('.pdf').name}", flush=True)


if __name__ == "__main__":
    plot()
