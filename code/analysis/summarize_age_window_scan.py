#!/usr/bin/env python3
"""Is the age window that tracks f_esc stable across redshift and mass?

scan_age_window.py measures, for every [t_lo, t_hi], how much a halo's share
of ionizing photons from stars in that window separates high from low f_esc
once halo mass and Ndot_int are both held fixed. This collects those scans and
asks whether one window wins everywhere, which is what would justify replacing
SPHINX's 3.5-10 Myr with a window of our own.

Prints, per mass window: the strongest [t_lo, t_hi] at each redshift, and how
often each candidate window comes out on top.

Usage:
  python summarize_age_window_scan.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

CACHE_DIR = (Path(__file__).resolve().parents[2] / "figures" /
             "_intermediate_cache" / "modern_astrophysics_series")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", default="dustfree")
    a = ap.parse_args()

    files = sorted(CACHE_DIR.glob(f"age_window_scan_snap*_{a.variant}_v1.npz"))
    if not files:
        raise SystemExit(f"no scans under {CACHE_DIR}")
    scans = []
    for p in files:
        d = np.load(p)
        scans.append((float(d["z"]), d))
    scans.sort(key=lambda t: t[0])
    print(f"[data] {len(scans)} snapshots, z = "
          f"{[round(z, 2) for z, _ in scans]}\n")

    mass_windows = sorted({(float(lo), float(hi))
                           for _z, d in scans
                           for lo, hi in zip(d["m_lo"], d["m_hi"])})

    for m_lo, m_hi in mass_windows:
        print(f"=== logM {m_lo:.1f}-{m_hi:.1f}")
        winners = Counter()
        rows = []
        for z, d in scans:
            m = (d["m_lo"] == m_lo) & (d["m_hi"] == m_hi)
            if not np.any(m):
                continue
            r = d["ratio"][m]
            tl, th = d["t_lo"][m], d["t_hi"][m]
            k = int(np.argmax(np.abs(r - 1.0)))
            winners[(float(tl[k]), float(th[k]))] += 1
            # the 0-2 window's own value, for direct comparison
            sel02 = (tl == 0.0) & (th == 2.0)
            r02 = float(r[sel02][0]) if np.any(sel02) else np.nan
            sel_sphinx = (tl == 3.0) & (th == 10.0)
            rsp = float(r[sel_sphinx][0]) if np.any(sel_sphinx) else np.nan
            rows.append((z, tl[k], th[k], r[k], r02, rsp))
        if not rows:
            print("   (no data)\n")
            continue
        print(f"   {'z':>5} {'best window':>16} {'ratio':>7} "
              f"{'[0,2] Myr':>10} {'[3,10] Myr':>11}")
        for z, tl, th, r, r02, rsp in rows:
            print(f"   {z:>5.2f} {f'[{tl:.0f},{th:.0f}]':>16} {r:>7.3f} "
                  f"{r02:>10.3f} {rsp:>11.3f}")
        top = winners.most_common(3)
        print("   winners: " + ", ".join(
            f"[{w[0]:.0f},{w[1]:.0f}] x{c}" for w, c in top))
        r02_all = np.array([r for *_x, r, _s in
                            [(z, tl, th, rr, r02, rsp) for z, tl, th, rr, r02, rsp in rows]])
        vals02 = np.array([row[4] for row in rows])
        valssp = np.array([row[5] for row in rows])
        good = np.isfinite(vals02)
        if good.any():
            print(f"   [0,2] Myr ratio: median {np.median(vals02[good]):.3f}, "
                  f"range {vals02[good].min():.3f}-{vals02[good].max():.3f}, "
                  f"always same sign: {bool(np.all((vals02[good] > 1) == (vals02[good][0] > 1)))}")
        goods = np.isfinite(valssp)
        if goods.any():
            print(f"   [3,10] Myr ratio: median {np.median(valssp[goods]):.3f}, "
                  f"range {valssp[goods].min():.3f}-{valssp[goods].max():.3f}")
        print()


if __name__ == "__main__":
    main()
