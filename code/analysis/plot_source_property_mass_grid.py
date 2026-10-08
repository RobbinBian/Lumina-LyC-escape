#!/usr/bin/env python3
"""Which source properties track f_esc, asked mass window by mass window.

Three things about this sample dictate the layout, and each one invalidates a
simpler version of the figure.

f_esc depends steeply on halo mass (median 0.50 at logM 9, 0.95 at logM 11 at
z = 7), so any property correlated with mass inherits an effect it does not
own. The question is therefore asked inside narrow mass windows rather than
regressed against mass afterwards, following how FIRE (Ma et al. 2020,
arXiv:2003.05945) and SPHINX (Choustikov et al. 2024, arXiv:2304.08526)
present the same kind of comparison.

Most of the variation in f_esc lives below logM 11, and there the median halo
holds one or two stars. n_eff is then identically 1 and fN310 collapses to a
flag, so both are shown only in the windows above logM 10 where the median
halo has enough stars for them to mean anything. r_src and the Ndot-weighted
age are defined for a single star and carry the low-mass end.

Saturation is a high-redshift condition, not a high-mass one. The 16-84
spread of f_esc in 11.0-11.6 is 0.076 at z = 8.9 and 0.108 at z = 7.0 but
0.492 by z = 4.75, wider than either lower-mass window, so no column is
labelled saturated and the reader is left to see where the lines compress.

This runs on the full catalog. The massive-map subsample the earlier leaker
figures used covers only logM > 11 and sits at 0.956/0.979/0.990 there, about
a fifth of the spread of the full catalog in the same window, which is why
nothing looked predictive in it.

Usage:
  python plot_source_property_mass_grid.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from lyc_plot_style import redshift_cmap_norm

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
MIN_PER_BIN = 60
N_XBIN = 9

MASS_WINDOWS = ((9.0, 9.5), (10.0, 10.5), (10.5, 11.0), (11.0, 11.6))
# (key, label, xlim, min stars for the property to mean anything)
#
# The two age windows are set by our own data rather than carried over. A scan
# of every [t_lo, t_hi] against f_esc, with halo mass AND Ndot_int both held
# fixed, finds the window that matters migrating with halo mass: [0,2] Myr
# wins at logM 10.0-10.5 (top-vs-bottom quartile ratio 1.20, same sign at all
# twelve redshifts) while [20,50] Myr wins at logM 11.0-11.6 (1.05-1.16, six
# redshifts running). Both rows are drawn so the migration is visible as the
# slope moving from one row to the other across the columns.
#
# SPHINX's [3,10] Myr window is deliberately not shown: in our BPASS table
# (bin-imf_chab100) LyC output peaks at 2 Myr, is half spent by 3.2 Myr and
# down to 3.7 per cent by 10 Myr, and our SNII_MinMass of 8 Msun spreads
# supernovae from ~3 to ~40 Myr instead of switching them on at 3.5 Myr. That
# window lands between our two and is a weak negative effect in four of our
# five mass bins.
# Independent source properties (indep=True) versus quantities that restate
# the escape-fraction cut itself and are shown only for reference. f_HI is a
# main-table column measuring how much of the ionizing output the neutral gas
# absorbed -- it is close to 1-f_esc by construction, not a source property,
# so it is separated below a divider the way A_50/f_HI were in the retired
# massive-map slopegraph. Unlike A_50 (needs the resolved map, so only exists
# for the massive subsample), f_HI needs nothing but the main catalog, so it
# is shown here on the same full-catalog, mass-matched footing as every row
# above it rather than on the old saturated subsample.
PROPS = (
    ("r_src", r"$r_{\rm src}/R_{200}$", (0.0, 0.5), 1, True),
    ("age_ndot", r"$\langle {\rm age}\rangle_{\dot N}$ [Myr]", (0.0, 400.0), 1, True),
    ("fN_lt2", r"$f_{\dot N}(<2\,{\rm Myr})$", (0.0, 0.8), 10, True),
    ("fN2050", r"$f_{\dot N}(20\!-\!50\,{\rm Myr})$", (0.0, 0.5), 10, True),
    ("neff", r"$\log_{10} n_{\rm eff,src}$", (0.0, 2.4), 10, True),
    ("f_HI", r"$f_{\rm HI}$", (0.0, 1.0), 1, False),
)


def load_all():
    out = {}
    for p in sorted(CACHE_DIR.glob(f"full_source_props_snap*_{VARIANT}_v1.npz")):
        snap = int(p.name.split("snap")[1][:3])
        r = CACHE_DIR / f"full_rsrc_snap{snap:03d}_{VARIANT}_v1.npz"
        if not r.exists():
            print(f"  [skip] snap{snap:03d}: no r_src cache", flush=True)
            continue
        d = np.load(p)
        e = np.load(r)
        if not np.array_equal(d["gid"], e["gid"]):
            print(f"  [skip] snap{snap:03d}: gid mismatch between caches", flush=True)
            continue
        out[snap] = {
            "z": float(d["z"]),
            "logm": np.log10(np.clip(d["M_200"], 1.0, None)),
            "fesc": d["f_esc"],
            "n_star": d["n_star"],
            "fN310": d["fN310"],
            "fN_lt2": d["fN_lt2"] if "fN_lt2" in d.files else np.full_like(d["fN310"], np.nan),
            "fN2050": d["fN2050"] if "fN2050" in d.files else np.full_like(d["fN310"], np.nan),
            "neff": np.log10(np.clip(d["neff"], 1.0, None)),
            "r_src": e["r_src"],
            "age_ndot": e["age_ndot"],
            "f_HI": d["f_HI"] if "f_HI" in d.files else np.full_like(d["fN310"], np.nan),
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
    ap.parse_args()

    data = load_all()
    if not data:
        raise SystemExit(f"no paired caches under {CACHE_DIR}")
    snaps = sorted(data, key=lambda s: data[s]["z"])
    print(f"[data] {len(snaps)} snapshots: "
          f"{[round(data[s]['z'], 2) for s in snaps]}")

    cmap, norm = redshift_cmap_norm()
    nr, nc = len(PROPS), len(MASS_WINDOWS)
    fig, axes = plt.subplots(nr, nc, figsize=(7.1, 10.6), sharey=True,
                             gridspec_kw={"hspace": 0.38, "wspace": 0.07})

    summary = []
    for row, (key, xlabel, xlim, min_star, indep) in enumerate(PROPS):
        edges = np.linspace(xlim[0], xlim[1], N_XBIN + 1)
        cen = 0.5 * (edges[:-1] + edges[1:])
        for col, (m_lo, m_hi) in enumerate(MASS_WINDOWS):
            ax = axes[row, col]
            drew = False
            for snap in snaps:
                d = data[snap]
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= min_star)
                       & np.isfinite(d["fesc"]) & np.isfinite(d[key]))
                if np.count_nonzero(sel) < 4 * MIN_PER_BIN:
                    continue
                # a property with no spread here carries no information
                q, fe = d[key][sel], d["fesc"][sel]
                if np.percentile(q, 84) - np.percentile(q, 16) < 1e-6:
                    continue
                drew = True
                c = cmap(norm(d["z"]))
                med, blo, bhi = binned(q, fe, edges)
                if snap in (snaps[0], snaps[-1]):
                    ax.fill_between(cen, blo, bhi, color=c, alpha=0.11, lw=0, zorder=1)
                ax.plot(cen, med, color=c, lw=1.3, zorder=3,
                        label=rf"$z={d['z']:.1f}$" if (row == 0 and col == 0) else None)
                q_lo = q <= np.percentile(q, 25)
                q_hi = q >= np.percentile(q, 75)
                summary.append((key, m_lo, m_hi, d["z"], int(sel.sum()),
                                float(np.median(fe[q_lo])), float(np.median(fe[q_hi])),
                                float(np.median(d["n_star"][sel]))))
            ax.set_xlim(*xlim)
            ax.set_ylim(0.0, 1.02)
            ax.tick_params(which="both", direction="in", labelsize=7.0,
                           top=True, right=True)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune="upper"))
            if not drew:
                ax.text(0.5, 0.5, "degenerate\nat this mass", ha="center",
                        va="center", transform=ax.transAxes, fontsize=6.8,
                        color="0.5")
                ax.set_xticks([])
            if row == 0:
                ax.set_title(
                    rf"${m_lo:.1f}\!\leq\!\log_{{10}}M_{{200}}\!<\!{m_hi:.1f}$",
                    fontsize=7.8, pad=4.0)
            if col == 0:
                ax.set_ylabel(r"$f_{\rm esc}$", fontsize=8.8)
            ax.set_xlabel(xlabel, fontsize=8.0)
            if not indep and col == nc - 1:
                ax.text(0.96, 0.12, "restates the cut", transform=ax.transAxes,
                        fontsize=6.2, color="0.4", ha="right", va="bottom")

    axes[0, 0].legend(loc="lower right", fontsize=5.2, handlelength=1.0,
                      labelspacing=0.14, borderpad=0.25, ncol=2,
                      columnspacing=0.6, framealpha=0.85)
    fig.suptitle(f"full catalog, {VARIANT}", fontsize=8.2, y=0.985)
    # tight_layout mis-measures this figure (six rows, some axes carrying only
    # a centered "degenerate at this mass" text with default limits) and
    # leaves a large blank band at the top; explicit margins avoid it.
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.035, top=0.955,
                        hspace=0.62, wspace=0.07)
    # Divider between independent source properties and the quantity that
    # restates the f_esc cut, drawn after tight_layout so it uses final axes
    # positions.
    n_indep = sum(1 for *_r, indep in PROPS if indep)
    if n_indep < len(PROPS):
        y_top = axes[n_indep - 1, 0].get_position().y0
        y_bot = axes[n_indep, 0].get_position().y1
        y_div = 0.5 * (y_top + y_bot)
        line = plt.Line2D([0.02, 0.98], [y_div, y_div], transform=fig.transFigure,
                          color="0.7", lw=0.7)
        fig.add_artist(line)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_source_property_mass_grid"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print("\nmedian f_esc, bottom vs top quartile of each property")
    for key, _lab, _xl, min_star, _indep in PROPS:
        print(f"  {key} (N_star >= {min_star}):")
        for m_lo, m_hi in MASS_WINDOWS:
            rows = [r for r in summary if r[0] == key and r[1] == m_lo]
            if not rows:
                print(f"    logM {m_lo}-{m_hi}: degenerate or too few haloes")
                continue
            print(f"    logM {m_lo}-{m_hi}  (median N_star {rows[0][7]:.0f})")
            for _k, _a, _b, z, n, f_lo, f_hi, _ns in rows:
                print(f"      z={z:.2f}  n={n:>9,}  low {f_lo:.4f}  high {f_hi:.4f}"
                      f"  ratio {f_hi / max(f_lo, 1e-12):.3f}")


if __name__ == "__main__":
    main()
