#!/usr/bin/env python3
"""Median total f_esc against source offset in representative mass bins.

The main-text figure shows the escape fraction itself rather than a fitted
slope.  Four mass bins retain the sign change with halo mass, and three
representative snapshots retain the redshift evolution without obscuring it
behind the full family of output curves.

The offset is the magnitude of the photon-weighted displacement vector,
not the photon-weighted mean stellar radius. The plotted relations are
cross-sectional associations within the displayed mass intervals.

Full catalog, all halos with at least one star. Medians in log-spaced bins
of r_src/R200 with at least MIN_PER_BIN halos. The 16-84 percentile band is
drawn for the lowest redshift only.

Usage:
  python plot_rsrc_fesc_profiles.py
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
F_ESC_ISM = 0.18
TARGET_REDSHIFTS = (8.0, 5.99, 4.75)
X_RANGE = (-2.5, 0.0)           # log10 r_src / R200
N_XBIN = 16
MIN_PER_BIN = 200
MASS_WINDOWS = ((9.0, 9.5), (10.0, 10.5), (11.0, 11.5), (11.5, np.inf))


def load_all():
    out = {}
    paths = sorted(CACHE_DIR.glob(f"full_source_props_snap*_{VARIANT}_v1.npz"))
    redshifts = []
    for p in paths:
        with np.load(p) as d:
            redshifts.append(float(d["z"]))
    selected = {int(np.argmin(np.abs(np.asarray(redshifts) - target)))
                for target in TARGET_REDSHIFTS}
    for i in sorted(selected):
        p = paths[i]
        snap = int(p.name.split("snap")[1][:3])
        r = CACHE_DIR / f"full_rsrc_snap{snap:03d}_{VARIANT}_v1.npz"
        if not r.exists():
            continue
        d, e = np.load(p), np.load(r)
        if not np.array_equal(d["gid"], e["gid"]):
            continue
        out[float(d["z"])] = dict(logm=np.log10(np.clip(d["M_200"], 1.0, None)),
                                  fesc=F_ESC_ISM * d["f_esc"], r_src=e["r_src"])
    return out


def profile(x, y, edges):
    idx = np.digitize(x, edges) - 1
    med = np.full(len(edges) - 1, np.nan); lo = med.copy(); hi = med.copy()
    for i in range(len(edges) - 1):
        m = idx == i
        if np.count_nonzero(m) >= MIN_PER_BIN:
            lo[i], med[i], hi[i] = np.percentile(y[m], [16, 50, 84])
    return med, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    data = load_all()
    zs = np.array(sorted(data))
    selected_zs = np.array(sorted({float(zs[np.argmin(np.abs(zs - target))])
                                   for target in TARGET_REDSHIFTS}))
    cmap, norm = redshift_cmap_norm()
    edges = np.linspace(X_RANGE[0], X_RANGE[1], N_XBIN + 1)
    cen = 0.5 * (edges[:-1] + edges[1:])

    fig, axes = plt.subplots(1, len(MASS_WINDOWS), figsize=(7.1, 2.35),
                             sharey=True, gridspec_kw={"wspace": 0.06})
    summary = []
    for ax, (m_lo, m_hi) in zip(axes, MASS_WINDOWS):
        for z in selected_zs[::-1]:             # high z first, low z on top
            d = data[z]
            sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
                   & np.isfinite(d["r_src"]) & (d["r_src"] > 0)
                   & np.isfinite(d["fesc"]) & (d["fesc"] >= 0))
            if np.count_nonzero(sel) < 4 * MIN_PER_BIN:
                continue
            x = np.log10(d["r_src"][sel]); y = d["fesc"][sel]
            med, lo, hi = profile(x, y, edges)
            ok = np.isfinite(med)
            if ok.sum() < 3:
                continue
            c = cmap(norm(z))
            if z == selected_zs.min():
                ax.fill_between(cen, lo, hi, color=c, alpha=0.12,
                                lw=0, zorder=1)
            ax.plot(cen, med, color=c, lw=1.6, zorder=3,
                    label=rf"$z={z:.2f}$")
            summary.append((z, m_lo, m_hi, int(sel.sum()), med[ok][0], med[ok][-1]))
        title = (rf"$\geq {m_lo:.1f}$" if m_hi > 13
                 else f"{m_lo:.1f}–{m_hi:.1f}")
        ax.set_title(title, fontsize=8.4, pad=3.5)
        ax.set_xlim(*X_RANGE)
        ax.set_ylim(0.0, F_ESC_ISM)
        ax.set_xticks([-2, -1, 0])
        ax.set_xticklabels([r"$0.01$", r"$0.1$", r"$1$"])
        ax.xaxis.set_minor_locator(mticker.FixedLocator(
            np.log10(np.concatenate([np.arange(2, 10) * 1e-3,
                                     np.arange(2, 10) * 1e-2,
                                     np.arange(2, 10) * 1e-1]))))
        ax.tick_params(which="both", direction="in", labelsize=7.4,
                       top=True, right=True)
        ax.set_xlabel(r"$r_{\rm src}\,/\,R_{200}$", fontsize=8.4)
    axes[0].set_ylabel(r"Median total $f_{\rm esc}$", fontsize=9.0)
    axes[0].set_yticks([0.0, 0.05, 0.10, 0.15, 0.18])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(selected_zs),
               frameon=False, fontsize=8.0, handlelength=2.4,
               bbox_to_anchor=(0.55, 1.01))
    fig.text(0.065, 0.865, r"$\log_{10}(M_{200}\,/\,M_\odot)$", fontsize=8.0,
             ha="left", va="center", color="0.2")
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.20, top=0.79)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_rsrc_fesc_profiles"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print("\nmedian f_esc, innermost -> outermost bin")
    for z, m_lo, m_hi, n, f0, f1 in summary:
        print(f"  z={z:.2f} logM {m_lo}-{m_hi}  n={n:>10,}  {f0:.4f} -> {f1:.4f}")


if __name__ == "__main__":
    main()
