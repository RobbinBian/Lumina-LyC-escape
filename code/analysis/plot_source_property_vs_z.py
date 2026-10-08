#!/usr/bin/env python3
"""Does a source property predict f_esc, at fixed halo mass, across cosmic time.

The previous version of this figure encoded redshift as two discrete
line styles (solid/dashed for z=4.75/8.9), an ad hoc convention neither
FIRE (Ma et al. 2020, arXiv:2003.05945) nor SPHINX (Choustikov et al. 2024,
arXiv:2304.08526) uses, and it could not show whether an effect crosses zero
smoothly or jumps, since only two points on the redshift axis were plotted.

Here redshift is a real axis. For each property, at each of the halo's own
snapshots, haloes in a fixed mass window are split into the top and bottom
quartile of that property; the y value is the ratio of their median f_esc.
A ratio above 1 means more of that property helps escape; below 1, it hurts;
the property matters only where the curve sits away from 1. Two mass
windows are shown per panel: the low-mass regime where haloes are individual
stars (9.0-9.5) and the high-mass regime used elsewhere in this section
(11.0-11.6). n_eff and the two age-window shares are undefined for
single-star haloes, so their low-mass line is omitted rather than shown as
a placeholder.

Usage:
  python plot_source_property_vs_z.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
# Five 0.5-dex windows spanning the range where haloes hold stars, rather
# than only the two endpoints: the sign reversal in r_src and <age> happens
# in the middle of this range, so showing only the extremes hides where it
# turns over. min_star is the star count below which a property stops being
# defined (n_eff is identically 1 for a one-star halo, and the age-window
# shares collapse to a flag), so those windows are simply not drawn for
# those properties.
MASS_WINDOWS = (
    ("9.0-9.5",   9.0,  9.5,  1, "#8c2d04"),
    ("9.5-10.0",  9.5, 10.0,  1, "#cc4c02"),
    ("10.0-10.5",10.0, 10.5, 10, "#ec7014"),
    ("10.5-11.0",10.5, 11.0, 10, "#3690c0"),
    ("11.0-11.6",11.0, 11.6, 10, "#045a8d"),
)
MIN_HALOES = 4000

# The two age-window shares, f_Ndot(<2 Myr) and f_Ndot(20-50 Myr), are not
# shown. Both are strongly zero-inflated -- 80 per cent of haloes at logM
# 10.5-11.0 have exactly zero photons from stars under 2 Myr -- so their
# quartile edges are tied and the split carries no information over most of
# the mass range. The Ndot-weighted mean age below covers the same physical
# axis without that pathology (zero ties in every window tested).
PROPS = (
    ("r_src", r"$r_{\rm src}/R_{200}$"),
    ("age_ndot", r"$\langle {\rm age}\rangle_{\dot N}$"),
    ("neff", r"$n_{\rm eff,src}$"),
)


def load_all():
    out = {}
    for p in sorted(CACHE_DIR.glob(f"full_source_props_snap*_{VARIANT}_v1.npz")):
        snap = int(p.name.split("snap")[1][:3])
        r = CACHE_DIR / f"full_rsrc_snap{snap:03d}_{VARIANT}_v1.npz"
        if not r.exists():
            continue
        d, e = np.load(p), np.load(r)
        if not np.array_equal(d["gid"], e["gid"]):
            continue
        z = float(d["z"])
        out[z] = {
            "logm": np.log10(np.clip(d["M_200"], 1.0, None)),
            "fesc": d["f_esc"],
            "n_star": d["n_star"],
            "fN_lt2": d["fN_lt2"],
            "fN2050": d["fN2050"],
            "neff": d["neff"],
            "r_src": e["r_src"],
            "age_ndot": e["age_ndot"],
        }
    return out


def quartile_ratio(q, fesc):
    """Median f_esc of the top quartile of q divided by that of the bottom.

    Quartile splitting silently assumes a continuous distribution. Two of
    these properties are strongly zero-inflated -- f_Ndot(<2 Myr) is exactly
    zero for 80 per cent of haloes at logM 10.5-11.0, where the 25th and 75th
    percentiles are therefore both 0 and the two "quartiles" are an arbitrary
    partition of the same tied value. That produced a spurious step in an
    otherwise smooth redshift trend. Where a quartile edge is tied, the split
    is refused rather than reported.
    """
    good = np.isfinite(q) & np.isfinite(fesc)
    if np.count_nonzero(good) < MIN_HALOES:
        return np.nan
    q, fesc = q[good], fesc[good]
    p25, p75 = np.percentile(q, [25.0, 75.0])
    if p75 - p25 < 1e-9:
        return np.nan
    lo = q <= p25
    hi = q >= p75
    # a tied edge means the group is not "the lowest/highest quarter" but an
    # arbitrary subset of haloes sharing one value
    if np.mean(q == p25) > 0.05 or np.mean(q == p75) > 0.05:
        return np.nan
    if np.count_nonzero(lo) < MIN_HALOES // 4 or np.count_nonzero(hi) < MIN_HALOES // 4:
        return np.nan
    f_lo, f_hi = np.median(fesc[lo]), np.median(fesc[hi])
    if f_lo <= 0:
        return np.nan
    return f_hi / f_lo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()

    data = load_all()
    if not data:
        raise SystemExit(f"no paired caches under {CACHE_DIR}")
    zs_all = sorted(data)
    print(f"[data] {len(zs_all)} snapshots: {[round(z, 2) for z in zs_all]}")

    fig, axes = plt.subplots(1, len(PROPS), figsize=(7.1, 2.75), sharey=True)

    for col, (key, label) in enumerate(PROPS):
        ax = axes[col]
        ax.axhline(1.0, color="0.6", lw=0.9, ls=":", zorder=1)
        for mlabel, m_lo, m_hi, min_star, color in MASS_WINDOWS:
            zs, ratios = [], []
            for z in zs_all:
                d = data[z]
                q = d[key]
                if key == "neff":
                    q = np.log10(np.clip(q, 1.0, None))
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= min_star) & np.isfinite(d["fesc"]))
                r = quartile_ratio(q[sel], d["fesc"][sel])
                if np.isfinite(r):
                    zs.append(z)
                    ratios.append(r)
            if len(zs) < 3:
                continue
            zs, ratios = np.asarray(zs), np.asarray(ratios)
            o = np.argsort(zs)
            ax.plot(zs[o], ratios[o], color=color, lw=1.6, marker="o", ms=2.6,
                    zorder=3,
                    label=mlabel if col == 0 else None)
        ax.set_xlim(9.3, 4.4)
        ax.set_ylim(0.4, 2.0)
        ax.tick_params(which="both", direction="in", labelsize=7.2,
                       top=True, right=True)
        ax.set_xlabel("Redshift", fontsize=8.2)
        ax.set_title(label, fontsize=8.4, pad=4.0)
        if col == 0:
            ax.set_ylabel(r"$f_{\rm esc}$ ratio, top/bottom quartile",
                          fontsize=7.4)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
              bbox_to_anchor=(0.5, 1.02), fontsize=6.8, handlelength=1.6,
              labelspacing=0.25, borderpad=0.3, ncol=5, columnspacing=1.1,
              framealpha=0.9, frameon=True,
              title=r"$\log_{10}(M_{200}/M_\odot)$", title_fontsize=6.8)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.22, top=0.78, wspace=0.1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_source_property_vs_z"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print("\nratio, top vs bottom quartile of each property, by redshift")
    for key, _lab in PROPS:
        print(f"  {key}:")
        for mlabel, m_lo, m_hi, min_star, _c in MASS_WINDOWS:
            row = f"    {mlabel:5s} ({m_lo}-{m_hi}): "
            for z in zs_all:
                d = data[z]
                q = d[key]
                if key == "neff":
                    q = np.log10(np.clip(q, 1.0, None))
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= min_star) & np.isfinite(d["fesc"]))
                r = quartile_ratio(q[sel], d["fesc"][sel])
                row += f"{z:.1f}:{r:.2f} " if np.isfinite(r) else f"{z:.1f}:-- "
            print(row)


if __name__ == "__main__":
    main()
