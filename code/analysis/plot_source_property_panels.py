#!/usr/bin/env python3
"""Which source properties track f_esc -- FIRE/SPHINX-style compact panels.

Replaces a 6-row x 4-column grid (30+ lines per panel, a full row spent on a
tautological check) with one small panel per property, following how this
comparison is actually drawn in the literature: FIRE (Ma et al. 2020,
arXiv:2003.05945) Figure 9 shows <f_esc> against stellar age in a single
panel with one line per stellar-mass bin (four lines, no third dimension);
SPHINX (Choustikov et al. 2024, arXiv:2304.08526) Figure 5 is six scatter
panels, one per property, all at once rather than faceted into many
mass-and-redshift sub-panels.

Our physical situation forces one deviation from both: f_esc depends so
steeply on halo mass here (median 0.3 to 0.95 across the range) that a
single pooled panel like SPHINX's would have any property's trend
overwhelmed by its correlation with mass. So each panel keeps two mass
windows as separate lines -- the low-mass regime where sources are
individual stars (9.0-9.5) and the high-mass regime where the massive-map
diagnostics operate (11.0-11.6) -- rather than pooling or faceting into
columns. Two epochs (z=4.75, 8.9) are shown per mass window as solid/dashed,
which is enough to show whether an effect strengthens, fades, or reverses
with cosmic time, without the twelve-line clutter of showing every
snapshot. That gives four lines per panel, in FIRE's range.

f_HI is dropped from the figure entirely: it is close to 1-f_esc by
construction, not an independent source property under test, and a full
row of panels to show that was disproportionate to what it says.
n_eff and the two age-window shares are undefined for single-star haloes,
so their low-mass line is simply omitted rather than replaced with a
placeholder box.

Usage:
  python plot_source_property_panels.py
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

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
TEXT_FIG_DIR = ROOT / "text" / "fig"

VARIANT = "dustfree"
MIN_PER_BIN = 60
N_XBIN = 9

MASS_WINDOWS = (("low", 9.0, 9.5, 1), ("high", 11.0, 11.6, 10))
EPOCHS = ((4.75, "-"), (8.90, "--"))
COLORS = {"low": "#c1622d", "high": "#1f6f8b"}

PROPS = (
    ("r_src", r"$r_{\rm src}/R_{200}$", (0.0, 0.5)),
    ("age_ndot", r"$\langle {\rm age}\rangle_{\dot N}$ [Myr]", (0.0, 400.0)),
    ("fN_lt2", r"$f_{\dot N}(<2\,{\rm Myr})$", (0.0, 0.8)),
    ("fN2050", r"$f_{\dot N}(20\!-\!50\,{\rm Myr})$", (0.0, 0.5)),
    ("neff", r"$\log_{10} n_{\rm eff,src}$", (0.0, 2.4)),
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
            "neff": np.log10(np.clip(d["neff"], 1.0, None)),
            "r_src": e["r_src"],
            "age_ndot": e["age_ndot"],
        }
    return out


def binned(x, y, edges):
    idx = np.digitize(x, edges) - 1
    med = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        m = idx == i
        if np.count_nonzero(m) >= MIN_PER_BIN:
            med[i] = np.median(y[m])
    return med


def nearest_epoch(data, target, tol=0.15):
    zs = np.array(list(data.keys()))
    i = int(np.argmin(np.abs(zs - target)))
    return zs[i] if abs(zs[i] - target) < tol else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()

    data = load_all()
    if not data:
        raise SystemExit(f"no paired caches under {CACHE_DIR}")

    fig, axes = plt.subplots(1, len(PROPS), figsize=(7.1, 2.65))

    for col, (key, xlabel, xlim) in enumerate(PROPS):
        ax = axes[col]
        edges = np.linspace(xlim[0], xlim[1], N_XBIN + 1)
        cen = 0.5 * (edges[:-1] + edges[1:])
        for label, m_lo, m_hi, min_star in MASS_WINDOWS:
            for z_target, ls in EPOCHS:
                z = nearest_epoch(data, z_target)
                if z is None:
                    continue
                d = data[z]
                sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                       & (d["n_star"] >= min_star) & np.isfinite(d["fesc"])
                       & np.isfinite(d[key]))
                if np.count_nonzero(sel) < 4 * MIN_PER_BIN:
                    continue
                q, fe = d[key][sel], d["fesc"][sel]
                if np.percentile(q, 84) - np.percentile(q, 16) < 1e-6:
                    continue
                med = binned(q, fe, edges)
                ax.plot(cen, med, color=COLORS[label], ls=ls, lw=1.5, zorder=3,
                        label=(rf"${m_lo:.1f}\!\leq\!\log M_{{200}}\!<\!{m_hi:.1f}$"
                               rf", $z={z:.1f}$") if col == 0 else None)
        ax.set_xlim(*xlim)
        ax.set_ylim(0.0, 1.02)
        ax.tick_params(which="both", direction="in", labelsize=7.4,
                       top=True, right=True)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune="upper"))
        if col > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"$f_{\rm esc}$", fontsize=9.2)
        ax.set_xlabel(xlabel, fontsize=8.4)

    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
              bbox_to_anchor=(0.5, 1.0), fontsize=7.0, handlelength=1.8,
              labelspacing=0.25, borderpad=0.3, ncol=4, columnspacing=1.2,
              framealpha=0.9, frameon=True)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.24, top=0.78, wspace=0.08)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_source_property_panels"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")


if __name__ == "__main__":
    main()
