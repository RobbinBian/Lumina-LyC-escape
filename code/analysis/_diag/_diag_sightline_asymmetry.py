#!/usr/bin/env python3
"""Does the typical sightline over- or under-state the angle average?

The published text says underestimates outnumber overestimates by 3-5x, on the
dust-free sample. The joint distribution with dust looks like it runs the other
way at low f_esc, which is what a few fully blocked sightlines dragging the 4pi
mean below the median would do. Measure it instead of reading it off the panel:
per bin of f_esc(4pi), the median sightline relative to the mean, the fraction
of sightlines above the mean, and the two factor-of-two error rates.

Ratios are unaffected by the constant ISM factor, so this runs on the resolved
values straight from the catalog.
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
BINS = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001])
CHUNK = 4096

for variant in ("dtm", "dustfree"):
    n_h = np.zeros(BINS.size - 1)
    s_medratio = np.zeros(BINS.size - 1)
    s_above = np.zeros(BINS.size - 1)
    s_under2 = np.zeros(BINS.size - 1)
    s_over2 = np.zeros(BINS.size - 1)
    for snap in SNAPS:
        p = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
        if not p.exists():
            continue
        with h5py.File(p, "r") as h:
            if "map" not in h or h["map"].shape[0] == 0:
                continue
            n = h["map"].shape[0]
            for a in range(0, n, CHUNK):
                b = min(a + CHUNK, n)
                m = np.clip(np.asarray(h["map"][a:b], float), 0.0, None)
                f4 = m.mean(axis=1)
                ok = np.isfinite(f4) & (f4 > 0)
                if not np.any(ok):
                    continue
                m, f4 = m[ok], f4[ok]
                med = np.median(m, axis=1)
                above = (m > f4[:, None]).mean(axis=1)
                under2 = (m < 0.5 * f4[:, None]).mean(axis=1)
                over2 = (m > 2.0 * f4[:, None]).mean(axis=1)
                w = np.digitize(f4, BINS) - 1
                good = (w >= 0) & (w < BINS.size - 1)
                for arr, acc in ((med / f4, s_medratio), (above, s_above),
                                 (under2, s_under2), (over2, s_over2)):
                    acc += np.bincount(w[good], weights=arr[good],
                                       minlength=BINS.size - 1)[:BINS.size - 1]
                n_h += np.bincount(w[good], minlength=BINS.size - 1)[:BINS.size - 1]
    print(f"\n=== {variant} ===", flush=True)
    print(f"{'f4pi bin':>13}{'halos':>10}{'median/mean':>13}"
          f"{'frac above':>12}{'P(<1/2)':>10}{'P(>2x)':>9}{'under/over':>12}", flush=True)
    for i in range(BINS.size - 1):
        if n_h[i] < 20:
            continue
        mr, ab = s_medratio[i] / n_h[i], s_above[i] / n_h[i]
        u2, o2 = s_under2[i] / n_h[i], s_over2[i] / n_h[i]
        ratio = u2 / o2 if o2 > 0 else np.inf
        print(f"{BINS[i]:>6.2f}-{BINS[i+1]:<6.2f}{int(n_h[i]):>10,}{mr:>13.3f}"
              f"{ab:>12.3f}{u2:>10.4f}{o2:>9.4f}{ratio:>12.1f}", flush=True)
