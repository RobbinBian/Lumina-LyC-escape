#!/usr/bin/env python3
"""Do source properties predict f_esc, asked separately in each mass window.

Two facts force the layout. First, f_esc depends so strongly on halo mass
(median 0.50 at logM 9, 0.95 at logM 11 at z = 7) that any property tracking
mass would inherit an effect it does not own, so the question has to be asked
inside narrow mass windows rather than corrected for mass afterwards. Second,
the windows where the question is even answerable are few: below logM 10 the
median halo holds one or two stars, and n_eff is then identically 1 while
fN310 collapses to a two-valued flag, whereas above logM 11 the dust-free
f_esc has run into its ceiling (16-84 spread 0.11 against 0.36 lower down).

So the three columns are chosen to show that squeeze rather than hide it:
10.0-10.5 where only 28 per cent of haloes carry ten stars, 10.5-11.0 where
99 per cent do and the spread is still wide, and 11.0-11.6 kept as a control
where the lines are flat because f_esc has nowhere to go, not because the
physics changed.

Every halo shown has at least MIN_STARS stars. This is the full catalog, not
the massive-map subsample the earlier leaker figures used: that subsample
covers only logM > 11 and sits at 0.956/0.979/0.990, which is why nothing
looked predictive there.

Usage:
  python plot_source_property_mass_panels.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lyc_plot_style import redshift_cmap_norm

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
MIN_STARS = 10
MIN_PER_BIN = 40
N_XBIN = 9

MASS_WINDOWS = ((10.0, 10.5), (10.5, 11.0), (11.0, 11.6))
PROPS = (
    ("fN310", r"$f_{\dot N}(3\!-\!10\,{\rm Myr})$", (0.0, 0.8)),
    ("neff", r"$\log_{10} n_{\rm eff,src}$", (0.0, 2.4)),
)


def load_all():
    out = {}
    for p in sorted(CACHE_DIR.glob(f"full_source_props_snap*_{VARIANT}_v1.npz")):
        snap = int(p.name.split("snap")[1][:3])
        d = np.load(p)
        out[snap] = {
            "z": float(d["z"]),
            "logm": np.log10(np.clip(d["M_200"], 1.0, None)),
            "fesc": d["f_esc"],
            "fN310": d["fN310"],
            "neff": np.log10(np.clip(d["neff"], 1.0, None)),
            "n_star": d["n_star"],
        }
    return out


def binned(x, y, edges):
    idx = np.digitize(x, edges) - 1
    med = np.full(len(edges) - 1, np.nan)
    lo = np.full_like(med, np.nan)
    hi = np.full_like(med, np.nan)
    for i in range(len(edges) - 1):
        m = idx == i
        if np.count_nonzero(m) < MIN_PER_BIN:
            continue
        med[i] = np.median(y[m])
        lo[i], hi[i] = np.percentile(y[m], [16.0, 84.0])
    return med, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-stars", type=int, default=MIN_STARS)
    a = ap.parse_args()

    data = load_all()
    if not data:
        raise SystemExit(f"no caches under {CACHE_DIR}")
    snaps = sorted(data, key=lambda s: data[s]["z"])
    print(f"[data] {len(snaps)} snapshots: {snaps}")

    cmap, norm = redshift_cmap_norm()
    fig, axes = plt.subplots(len(PROPS), len(MASS_WINDOWS),
                             figsize=(6.9, 4.3), sharey="row", sharex="row",
                             gridspec_kw={"hspace": 0.30, "wspace": 0.06})

    summary = []
    for row, (key, xlabel, xlim) in enumerate(PROPS):
        edges = np.linspace(xlim[0], xlim[1], N_XBIN + 1)
        cen = 0.5 * (edges[:-1] + edges[1:])
        for col, (m_lo, m_hi) in enumerate(MASS_WINDOWS):
            ax = axes[row, col]
            for snap in snaps:
                d = data[snap]
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= a.min_stars)
                       & np.isfinite(d["fesc"]) & np.isfinite(d[key]))
                if np.count_nonzero(sel) < 4 * MIN_PER_BIN:
                    continue
                c = cmap(norm(d["z"]))
                med, blo, bhi = binned(d[key][sel], d["fesc"][sel], edges)
                if snap in (snaps[0], snaps[-1]):
                    ax.fill_between(cen, blo, bhi, color=c, alpha=0.12, lw=0, zorder=1)
                ax.plot(cen, med, color=c, lw=1.4, zorder=3,
                        label=rf"$z={d['z']:.1f}$" if (row == 0 and col == 0) else None)
                q = d[key][sel]
                f = d["fesc"][sel]
                q_lo = q <= np.percentile(q, 25)
                q_hi = q >= np.percentile(q, 75)
                summary.append((key, m_lo, m_hi, d["z"], int(sel.sum()),
                                float(np.median(f[q_lo])), float(np.median(f[q_hi]))))
            ax.set_xlim(*xlim)
            ax.set_ylim(0.0, 1.02)
            ax.tick_params(which="both", direction="in", labelsize=7.2,
                           top=True, right=True)
            # drop the last tick so neighbouring panels do not print "0.8"
            # and "0.0" on top of each other at the shared edge
            ax.xaxis.set_major_locator(
                matplotlib.ticker.MaxNLocator(nbins=4, prune="upper"))
            if row == 0:
                ax.set_title(rf"${m_lo:.1f}\!\leq\!\log_{{10}}M_{{200}}\!<\!{m_hi:.1f}$",
                             fontsize=8.0, pad=4.0)
            if col == 0:
                ax.set_ylabel(r"$f_{\rm esc}$", fontsize=9.0)
            ax.set_xlabel(xlabel, fontsize=8.6)

    # No "saturated" tag on the high-mass column: saturation there is a
    # high-redshift condition, not a property of the window. The 16-84 spread
    # of f_esc in 11.0-11.6 runs 0.076 at z = 8.9 and 0.108 at z = 7.0, but
    # 0.492 by z = 4.75, wider than either lower-mass window. The two
    # low-mass windows stay near 0.33 throughout.
    axes[0, 0].legend(loc="lower right", fontsize=5.6, handlelength=1.1,
                      labelspacing=0.16, borderpad=0.28, ncol=2,
                      columnspacing=0.7, framealpha=0.85)
    fig.suptitle(rf"$N_\star \geq {a.min_stars}$, full catalog, {VARIANT}",
                 fontsize=8.0, y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_source_property_mass_panels"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print(f"\nmedian f_esc, bottom vs top quartile of each property "
          f"(N_star >= {a.min_stars})")
    for key, _lab, _xl in PROPS:
        print(f"  {key}:")
        for m_lo, m_hi in MASS_WINDOWS:
            rows = [r for r in summary if r[0] == key and r[1] == m_lo]
            if not rows:
                print(f"    logM {m_lo}-{m_hi}: no window with enough haloes")
                continue
            print(f"    logM {m_lo}-{m_hi}:")
            for _k, _a, _b, z, n, f_lo, f_hi in rows:
                print(f"      z={z:.2f}  n={n:>8,}  low {f_lo:.4f}  high {f_hi:.4f}"
                      f"  ratio {f_hi / max(f_lo, 1e-12):.3f}")


if __name__ == "__main__":
    main()
