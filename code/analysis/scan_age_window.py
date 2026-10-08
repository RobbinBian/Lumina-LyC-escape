#!/usr/bin/env python3
"""Which stellar age window actually tracks f_esc in this simulation.

The 3.5-10 Myr window is SPHINX's, set by their stellar population model and
their feedback timing, and it does not transfer here unexamined. Two things
differ in Lumina.

Our BPASS table (bin-imf_chab100) peaks in LyC output at 2 Myr, is down to
31 per cent by 5 Myr and 3.7 per cent by 10 Myr, and has already emitted half
of all ionizing photons by 3.2 Myr. It is also strongly metallicity
dependent: at 3.16 Myr the relative output is 1.12 at Z = 0.002 against 0.55
at Z = 0.014. So the upper edge of a "still shining" window sits nearer 5 Myr
than 10 Myr for us.

Supernova timing differs too. The snapshot header gives SNII_MinMass = 8
Msun, whose main-sequence lifetime is roughly 35-40 Myr, so SNe here run from
about 3 Myr out to about 40 Myr rather than switching on at 3.5 Myr.

Rather than transplant a window or derive one from either model, this scans
the data: for a grid of (t_lo, t_hi) it forms each halo's Ndot-weighted
fraction of photons from stars in that window and measures how strongly that
fraction separates high from low f_esc at fixed halo mass AND fixed Ndot_int.
Both controls matter: a window that merely tracks luminosity would otherwise
win on luminosity's strength.

Usage:
  python scan_age_window.py --snap 121
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
EDGES_MYR = (0.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 50.0, 1e9)
MASS_WINDOWS = ((9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 11.6), (11.6, 13.5))
MIN_STARS = 10
N_NDOT_BINS = 6
CHUNK = 20_000_000


def per_halo_age_fractions(snap: int, variant: str):
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    with h5py.File(path, "r") as f:
        sg = np.asarray(f["stars/gid"], dtype=np.int64)
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        n_star = int(off[-1])
        n_blk = sg.size
        counts = np.diff(off)
        blk_of_star = np.repeat(np.arange(n_blk, dtype=np.int64), counts)

        n_edge = len(EDGES_MYR) - 1
        acc = np.zeros((n_blk, n_edge))
        tot = np.zeros(n_blk)
        age_ds, w_ds = f["stars/age_star"], f["stars/Ndot_int"]
        for a in range(0, n_star, CHUNK):
            b = min(a + CHUNK, n_star)
            age = np.asarray(age_ds[a:b], dtype=np.float64) * 1000.0
            w = np.asarray(w_ds[a:b], dtype=np.float64)
            blk = blk_of_star[a:b]
            ok = np.isfinite(age) & np.isfinite(w) & (w > 0.0) & (age >= 0.0)
            if not np.any(ok):
                continue
            np.add.at(tot, blk[ok], w[ok])
            which = np.digitize(age[ok], EDGES_MYR) - 1
            for k in range(n_edge):
                m = which == k
                if np.any(m):
                    np.add.at(acc[:, k], blk[ok][m], w[ok][m])

        gid_main = np.asarray(f["gid"], dtype=np.int64)
        fesc = np.asarray(f["f_esc"], dtype=np.float64)
        m200 = np.asarray(f["M_200"], dtype=np.float64) * 1e10 / f.attrs["HubbleParam"]
        ndot = np.asarray(f["Ndot_int"], dtype=np.float64)
        z = float(f.attrs["Redshift"])

    o = np.argsort(sg)
    loc = np.searchsorted(sg[o], gid_main)
    ok = loc < sg.size
    ok[ok] &= sg[o][loc[ok]] == gid_main[ok]
    rows = o[loc[ok]]
    frac = np.full((gid_main.size, acc.shape[1]), np.nan)
    nstar = np.zeros(gid_main.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        f_blk = acc / np.maximum(tot, 1e-300)[:, None]
    frac[ok] = f_blk[rows]
    nstar[ok] = counts[rows]
    return dict(z=z, fesc=fesc, logm=np.log10(np.clip(m200, 1.0, None)),
                logn=np.log10(np.clip(ndot, 1e-99, None)), frac=frac,
                n_star=nstar)


def effect_at_fixed_mass_and_ndot(q, fesc, logn, n_ndot=N_NDOT_BINS):
    """Median f_esc ratio, top vs bottom quartile of q, pooled over Ndot bins."""
    good = np.isfinite(q) & np.isfinite(fesc) & np.isfinite(logn)
    if np.count_nonzero(good) < 4000:
        return np.nan, 0
    q, fesc, logn = q[good], fesc[good], logn[good]
    edges = np.percentile(logn, np.linspace(0, 100, n_ndot + 1))
    ratios, weights = [], []
    for i in range(n_ndot):
        m = (logn >= edges[i]) & (logn < edges[i + 1] if i < n_ndot - 1
                                  else logn <= edges[i + 1])
        if np.count_nonzero(m) < 800:
            continue
        qq, ff = q[m], fesc[m]
        if np.percentile(qq, 84) - np.percentile(qq, 16) < 1e-9:
            continue
        lo = qq <= np.percentile(qq, 25)
        hi = qq >= np.percentile(qq, 75)
        f_lo, f_hi = np.median(ff[lo]), np.median(ff[hi])
        if f_lo <= 0:
            continue
        ratios.append(f_hi / f_lo)
        weights.append(np.count_nonzero(m))
    if not ratios:
        return np.nan, 0
    return float(np.average(ratios, weights=weights)), int(np.sum(weights))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--variant", default="dustfree")
    ap.add_argument("--out-dir", default=str(
        Path(__file__).resolve().parents[2] / "figures" / "_intermediate_cache" /
        "modern_astrophysics_series"))
    a = ap.parse_args()

    t0 = time.time()
    d = per_halo_age_fractions(a.snap, a.variant)
    n_edge = len(EDGES_MYR) - 1
    print(f"snap{a.snap:03d} z={d['z']:.2f}  ({time.time()-t0:.0f}s to reduce)",
          flush=True)

    windows, ratios, counts, mlo_l, mhi_l = [], [], [], [], []
    for m_lo, m_hi in MASS_WINDOWS:
        sel = ((d["logm"] >= m_lo) & (d["logm"] < m_hi)
               & (d["n_star"] >= MIN_STARS) & np.isfinite(d["fesc"]))
        n_sel = int(np.count_nonzero(sel))
        print(f"  logM {m_lo}-{m_hi}: {n_sel:,} haloes", flush=True)
        if n_sel < 4000:
            continue
        frac, fesc, logn = d["frac"][sel], d["fesc"][sel], d["logn"][sel]
        for i in range(n_edge):
            for j in range(i, n_edge):
                lo_e, hi_e = EDGES_MYR[i], EDGES_MYR[j + 1]
                if hi_e > 1e8:
                    continue
                q = frac[:, i:j + 1].sum(axis=1)
                r, n = effect_at_fixed_mass_and_ndot(q, fesc, logn)
                if not np.isfinite(r):
                    continue
                windows.append((lo_e, hi_e))
                ratios.append(r)
                counts.append(n)
                mlo_l.append(m_lo)
                mhi_l.append(m_hi)
        # report this window's best
        here = [(abs(r - 1.0), w, r) for w, r, ml in
                zip(windows, ratios, mlo_l) if ml == m_lo]
        if here:
            sc, w, r = max(here)
            print(f"    strongest: [{w[0]:.0f},{w[1]:.0f}] Myr  ratio {r:.3f}",
                  flush=True)

    out = Path(a.out_dir) / f"age_window_scan_snap{a.snap:03d}_{a.variant}_v1.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, z=d["z"], t_lo=np.array([w[0] for w in windows]),
                        t_hi=np.array([w[1] for w in windows]),
                        ratio=np.array(ratios), n=np.array(counts),
                        m_lo=np.array(mlo_l), m_hi=np.array(mhi_l))
    print(f"[write] {out.name}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
