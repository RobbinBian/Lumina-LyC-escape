#!/usr/bin/env python3
"""Which stellar ages track f_esc, across the whole age axis and every mass.

Picking two winning windows and drawing only those hides what the rest of the
age axis does, and stellar age is a continuous variable, so it belongs on a
continuous axis rather than split into a couple of separate rows.

Each panel is one halo-mass window. The x axis walks the age bins that a
halo's ionizing photons can come from; y is how much a halo's share of
photons in that bin separates high from low f_esc, as the ratio of median
f_esc between the top and bottom quartiles of that share. Halo mass AND
Ndot_int are both held fixed inside every measurement (the ratio is computed
within narrow Ndot bins and pooled), so a bin cannot score merely by tracking
luminosity. Above 1 means more photons from that age helps escape; below 1
means it hurts.

The windows are ours, not SPHINX's. Our BPASS table (bin-imf_chab100) peaks
in LyC output at 2 Myr, is half spent by 3.2 Myr and down to 3.7 per cent by
10 Myr, and SNII_MinMass = 8 Msun spreads supernovae from roughly 3 to 40 Myr
rather than switching them on at 3.5 Myr, so there is no reason to expect
SPHINX's 3.5-10 Myr to transfer. It is marked on each panel to be read
against what the data prefers, not assumed.

Usage:
  python plot_age_window_spectrum.py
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
EDGES = (0.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0)
SPHINX_WINDOW = (3.0, 10.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()

    files = sorted(CACHE_DIR.glob(f"age_window_scan_snap*_{VARIANT}_v1.npz"))
    if not files:
        raise SystemExit(f"no scans under {CACHE_DIR}")
    scans = []
    for p in files:
        d = np.load(p)
        scans.append((float(d["z"]), d))
    scans.sort(key=lambda t: t[0])
    print(f"[data] {len(scans)} snapshots, z = {[round(z, 2) for z, _ in scans]}")

    mass_windows = sorted({(float(a), float(b)) for _z, d in scans
                           for a, b in zip(d["m_lo"], d["m_hi"])})
    bins = [(EDGES[i], EDGES[i + 1]) for i in range(len(EDGES) - 1)]
    centres = np.array([0.5 * (a + b) for a, b in bins])

    cmap, norm = redshift_cmap_norm()
    n = len(mass_windows)
    fig, axes = plt.subplots(1, n, figsize=(2.05 * n, 3.05), sharey=True,
                             gridspec_kw={"wspace": 0.07})

    for col, (m_lo, m_hi) in enumerate(mass_windows):
        ax = axes[col]
        ax.axhline(1.0, color="0.55", lw=0.9, ls="--", zorder=1)
        ax.axvspan(*SPHINX_WINDOW, color="0.85", alpha=0.55, lw=0, zorder=0)
        drew = 0
        for z, d in scans:
            m = (d["m_lo"] == m_lo) & (d["m_hi"] == m_hi)
            if not np.any(m):
                continue
            tl, th, r = d["t_lo"][m], d["t_hi"][m], d["ratio"][m]
            y = np.full(len(bins), np.nan)
            for k, (a, b) in enumerate(bins):
                hit = (tl == a) & (th == b)
                if np.any(hit):
                    y[k] = r[hit][0]
            if not np.any(np.isfinite(y)):
                continue
            drew += 1
            ax.plot(centres, y, color=cmap(norm(z)), lw=1.15, zorder=3,
                    label=rf"$z={z:.1f}$" if col == 0 else None)
        ax.set_xscale("log")
        ax.set_xlim(0.9, 45.0)
        ax.set_ylim(0.55, 1.55)
        ax.tick_params(which="both", direction="in", labelsize=7.0,
                       top=True, right=True)
        ax.set_title(rf"${m_lo:.1f}\!\leq\!\log_{{10}}M_{{200}}\!<\!{m_hi:.1f}$",
                     fontsize=7.4, pad=3.5)
        ax.set_xlabel("stellar age [Myr]", fontsize=8.0)
        if col == 0:
            ax.set_ylabel(r"$f_{\rm esc}$ ratio, top vs bottom quartile",
                          fontsize=7.8)
        if drew == 0:
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center",
                    va="center", fontsize=7, color="0.5")

    axes[0].legend(loc="upper right", fontsize=4.8, handlelength=1.0,
                   labelspacing=0.14, borderpad=0.25, ncol=2,
                   columnspacing=0.6, framealpha=0.85)
    axes[-1].text(0.5 * (SPHINX_WINDOW[0] + SPHINX_WINDOW[1]), 0.60,
                  "SPHINX\nwindow", fontsize=5.6, color="0.45",
                  ha="center", va="bottom")
    fig.suptitle(r"mass and $\dot{N}_{\rm int}$ both held fixed",
                 fontsize=8.0, y=0.985)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "fig_age_window_spectrum"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300)
    shutil.copy2(out.with_suffix(".pdf"), TEXT_FIG_DIR / out.with_suffix(".pdf").name)
    print(f"[write] {out}")

    print("\nmedian ratio over redshift, per age bin")
    hdr = "  " + "".join(f"{f'{a:.0f}-{b:.0f}':>9}" for a, b in bins)
    print(f"{'logM':>12}" + hdr)
    for m_lo, m_hi in mass_windows:
        vals = []
        for a, b in bins:
            rr = []
            for _z, d in scans:
                m = ((d["m_lo"] == m_lo) & (d["m_hi"] == m_hi)
                     & (d["t_lo"] == a) & (d["t_hi"] == b))
                if np.any(m):
                    rr.append(float(d["ratio"][m][0]))
            vals.append(np.median(rr) if rr else np.nan)
        print(f"  {m_lo:.1f}-{m_hi:.1f}  " + "".join(f"{v:>9.3f}" for v in vals))


if __name__ == "__main__":
    main()
