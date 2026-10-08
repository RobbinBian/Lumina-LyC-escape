#!/usr/bin/env python3
"""Environmental independence of LyC escape, in the space it actually needs.

The claim of this section is one statement -- at fixed halo mass the escape
fraction does not depend on large-scale environment -- and it is supported two
ways, which is what the two panels are:

  (a) One redshift of the (M_200, Delta_10) plane.  If f_esc were a function of
      halo mass alone the iso-colour contours would run vertically, and they
      do.  This is the part a summary statistic cannot do: it shows the null
      holds everywhere in the plane, not merely between tertile medians, so a
      reader can see there is no hidden structure at some particular mass or
      overdensity.

  (b) The quantification, for every redshift and for the tail as well as the
      centre: delta_Delta, the count-weighted 16-84% spread of a given
      percentile of f_esc along Delta at fixed mass, as a fraction of that
      percentile.  The high-escape tail matters for reionization -- a few
      leakers can carry the budget -- and it turns out to be even less
      environment-sensitive than the median.

Deliberately NOT a six-column grid: the argument is one bit of information and
padding it out across twelve panels of a full-width figure misrepresents how
much is being shown.  The escaped-budget clustering (which is halo bias, and
whose mass migration is already Figure 6) is stated in the text instead.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_global_emissivity_overview import cosmic_time_gyr  # noqa: E402
import plot_miralda_environment_density as env  # noqa: E402
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    F_ESC_CLOUD,
    OUT_DIR,
    hist_quantile_from_edges,
    setup_style,
)

SNAPS = (24, 36, 57, 74, 92, 97, 111, 116, 121, 126)
PLANE_SNAP = 74            # z = 7.46, mid-reionization, well populated
PERCENTILES = ((0.5, "median", "#2c7fb8", "o", "-"),
               (0.97, r"$97$th percentile", "#d95f0e", "s", "--"))
CELL_MIN = 2000
FESC_LIMITS = (0.05, F_ESC_CLOUD)
MASS_LIMITS = (7.6, 12.2)
DELTA_LIMITS = (-1.15, 1.35)
Z_TICKS = (4.5, 5, 6, 7, 8, 10, 12, 15)


def _wq(v: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(np.interp(q * c[-1], c, v[o]))


def percentile_grid(cache: dict, q: float) -> tuple[np.ndarray, np.ndarray]:
    fe = np.asarray(cache["fesc_edges"], float)
    cnt = np.asarray(cache["count"], float)
    hist = np.asarray(cache["fesc_hist"], float)
    grid = np.full(cnt.shape, np.nan)
    for i in range(hist.shape[0]):
        for j in range(hist.shape[1]):
            if cnt[i, j] >= CELL_MIN:
                grid[i, j] = hist_quantile_from_edges(fe, hist[i, j][None, :], q, CELL_MIN)[0]
    return grid, cnt


def delta_spread(grid: np.ndarray, cnt: np.ndarray) -> float:
    sp, lv = [], []
    for i in range(grid.shape[0]):
        m = np.isfinite(grid[i]) & (cnt[i] >= CELL_MIN)
        if m.sum() < 5 or cnt[i][m].sum() < 20000:
            continue
        v, w = grid[i][m], cnt[i][m]
        sp.append(_wq(v, w, 0.84) - _wq(v, w, 0.16))
        lv.append(_wq(v, w, 0.5))
    if not sp:
        return float("nan")
    return float(np.median(sp)) / float(np.median(lv))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default=env.VARIANT, choices=("dustfree", "dtm"))
    args = ap.parse_args()
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    def load(snap: int):
        p = CACHE_DIR / f"env_plane_snap{snap:03d}_r10_grid256_{args.variant}.npz"
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    fig, (ax_p, ax_s) = plt.subplots(
        2, 1, figsize=(3.4, 4.5),
        gridspec_kw={"height_ratios": (1.0, 0.85), "hspace": 0.52},
    )

    # (a) the plane at one redshift
    c = load(PLANE_SNAP)
    if c is None:
        raise SystemExit(f"missing plane cache for snap {PLANE_SNAP}")
    med, cnt = percentile_grid(c, 0.5)
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("white")
    mesh = ax_p.pcolormesh(
        np.asarray(c["mass_edges"], float), np.asarray(c["delta_edges"], float),
        np.ma.masked_invalid(np.where(cnt >= 100, med, np.nan)).T,
        cmap=cmap, norm=Normalize(*FESC_LIMITS), shading="flat", rasterized=True,
    )
    ax_p.set_xlim(*MASS_LIMITS)
    ax_p.set_ylim(*DELTA_LIMITS)
    ax_p.axhline(0.0, color="0.6", lw=0.6, ls=":")
    ax_p.set_xlabel(r"$\log_{10}(M_{200}/M_\odot)$")
    ax_p.set_ylabel(r"$\log_{10}\Delta_{10}$")
    ax_p.set_title(rf"$z={float(np.asarray(c['z'])):.2f}$", pad=3)
    cb = fig.colorbar(mesh, ax=ax_p, pad=0.02, aspect=13)
    cb.set_label(r"median $f_{\rm esc}$")

    # (b) the quantification, all redshifts, centre and tail
    ax_s.axhline(0.0, color="0.6", lw=0.8, ls="--")
    for q, label, color, marker, ls in PERCENTILES:
        zs, vals = [], []
        for snap in SNAPS:
            cc = load(snap)
            if cc is None:
                continue
            g, n = percentile_grid(cc, q)
            s = delta_spread(g, n)
            if np.isfinite(s):
                zs.append(float(np.asarray(cc["z"])))
                vals.append(100.0 * s)
        order = np.argsort(zs)[::-1]
        zs = np.asarray(zs)[order]
        vals = np.asarray(vals)[order]
        ax_s.plot(-cosmic_time_gyr(zs), vals, color=color, lw=1.6, ls=ls,
                  marker=marker, ms=3.4, label=label)
        print(f"{label}: " + "  ".join(f"z={a:.2f}:{b:.1f}%" for a, b in zip(zs, vals)))
    ax_s.set_yscale("log")
    ax_s.set_ylim(0.05, 40)
    ax_s.set_xticks(-cosmic_time_gyr(np.asarray(Z_TICKS, float)))
    ax_s.set_xticklabels([f"{t:g}" for t in Z_TICKS])
    ax_s.set_xlabel("Redshift")
    ax_s.set_ylabel(r"$\delta_\Delta$ [per cent of $f_{\rm esc}$]")
    ax_s.legend(loc="upper left", handlelength=2.0)

    out = OUT_DIR / f"fig_env_null_{args.variant}.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[write] {out}", flush=True)


if __name__ == "__main__":
    main()
