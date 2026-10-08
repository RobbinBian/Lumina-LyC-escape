#!/usr/bin/env python3
"""Per-halo source properties for the FULL catalog, not the massive subsample.

The massive-map subsample that the leaker figures were built on turns out to
be a poor place to ask what controls f_esc. In the 11.0-11.6 dex window at
z = 4.75 its dust-free f_esc runs 0.956/0.979/0.990 at the 16/50/84
percentiles, with 88 per cent of haloes above 0.95, while the full catalog in
the same window runs 0.472/0.770/0.964. The subsample sits against the
ceiling and has roughly a fifth of the spread, so no property could have
looked predictive there regardless of the physics.

Two of the three source properties need nothing but the stars group, which is
now trustworthy on every snapshot after the particle-ID repair:

  fN310    Ndot-weighted fraction of ionizing photons from stars aged
           3-10 Myr, the window SPHINX identifies as the one that matters
           (Choustikov et al. 2024, arXiv:2304.08526)
  neff     (sum w)^2 / sum w^2 over per-star Ndot_int, the effective number
           of sources; 1 means one star dominates the halo's output

r_src is deliberately absent: it needs each star's displacement from the halo
centre, and stars/ stores no positions, so it can only be had by going back
to the snapshot. Left for later rather than faked.

Usage:
  python build_full_source_property_cache.py --snap 121
  python build_full_source_property_cache.py --all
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
OUT_DIR = (Path(__file__).resolve().parents[2] / "figures" /
           "_intermediate_cache" / "modern_astrophysics_series")
ALL_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
CHUNK = 20_000_000


def build(snap: int, variant: str = "dustfree", force: bool = False) -> Path:
    out = OUT_DIR / f"full_source_props_snap{snap:03d}_{variant}_v1.npz"
    if out.exists() and not force:
        with np.load(out) as chk:
            if "f_HI" in chk.files:
                print(f"  [have] {out.name}", flush=True)
                return out
        print(f"  [stale] {out.name}: missing f_HI, rebuilding", flush=True)
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    t0 = time.time()
    with h5py.File(path, "r") as f:
        if "stars" not in f or "age_star" not in f["stars"]:
            print(f"  [skip] snap{snap:03d}: no stars/age_star", flush=True)
            return out
        sg = np.asarray(f["stars/gid"], dtype=np.int64)
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        n_star = int(off[-1])
        n_blk = sg.size
        print(f"  snap{snap:03d} {variant}: {n_blk:,} blocks, {n_star:,} stars",
              flush=True)

        # per-star block index, so everything below is a segment reduction
        counts = np.diff(off)
        blk_of_star = np.repeat(np.arange(n_blk, dtype=np.int64), counts)

        # Age windows are measured from our own data, not carried over. The
        # scan (scan_age_window.py, job 21229630) shows the window that tracks
        # f_esc migrates with halo mass: [0,2] Myr wins at logM 10.0-10.5
        # (ratio 1.20, same sign at every redshift) while [20,50] Myr wins at
        # logM 11.0-11.6 (ratio 1.05-1.16, six redshifts running). SPHINX's
        # [3,10] sits between the two and is a weak negative effect in four of
        # our five mass windows, so all three are stored and the figure shows
        # which one has slope where.
        sum_w = np.zeros(n_blk)
        sum_w2 = np.zeros(n_blk)
        sum_w_lt2 = np.zeros(n_blk)
        sum_w_lt3 = np.zeros(n_blk)
        sum_w_lt10 = np.zeros(n_blk)
        sum_w_20_50 = np.zeros(n_blk)
        age_ds = f["stars/age_star"]
        w_ds = f["stars/Ndot_int"]
        for a in range(0, n_star, CHUNK):
            b = min(a + CHUNK, n_star)
            age = np.asarray(age_ds[a:b], dtype=np.float64) * 1000.0   # Gyr -> Myr
            w = np.asarray(w_ds[a:b], dtype=np.float64)
            blk = blk_of_star[a:b]
            good = np.isfinite(age) & np.isfinite(w) & (w > 0.0) & (age >= 0.0)
            if not np.any(good):
                continue
            blk_g, w_g, age_g = blk[good], w[good], age[good]
            np.add.at(sum_w, blk_g, w_g)
            np.add.at(sum_w2, blk_g, w_g * w_g)
            np.add.at(sum_w_lt2, blk_g, np.where(age_g < 2.0, w_g, 0.0))
            np.add.at(sum_w_lt3, blk_g, np.where(age_g < 3.0, w_g, 0.0))
            np.add.at(sum_w_lt10, blk_g, np.where(age_g < 10.0, w_g, 0.0))
            np.add.at(sum_w_20_50, blk_g,
                      np.where((age_g >= 20.0) & (age_g < 50.0), w_g, 0.0))

        gid_main = np.asarray(f["gid"], dtype=np.int64)
        fesc = np.asarray(f["f_esc"], dtype=np.float64)
        m200 = np.asarray(f["M_200"], dtype=np.float64) * 1.0e10 / f.attrs["HubbleParam"]
        ndot = np.asarray(f["Ndot_int"], dtype=np.float64)
        # f_HI is a main-table column already, unlike r_src/neff/fN*, which
        # need the stars group. No join needed -- it restates the selection
        # (fixed-point check against f_esc), not an independent source
        # property, so it is kept for the figure's "restates the cut" row.
        fhi = (np.asarray(f["f_HI"], dtype=np.float64)
               if "f_HI" in f else np.full(gid_main.size, np.nan))
        z = float(f.attrs["Redshift"])

    with np.errstate(invalid="ignore", divide="ignore"):
        neff = np.where(sum_w > 0.0, sum_w * sum_w / np.maximum(sum_w2, 1e-300), np.nan)
        fN310 = np.where(sum_w > 0.0, (sum_w_lt10 - sum_w_lt3) / np.maximum(sum_w, 1e-300), np.nan)
        fN_lt2 = np.where(sum_w > 0.0, sum_w_lt2 / np.maximum(sum_w, 1e-300), np.nan)
        fN2050 = np.where(sum_w > 0.0, sum_w_20_50 / np.maximum(sum_w, 1e-300), np.nan)

    # stars/gid is a permutation of gid, so line the block quantities up with
    # the main-table rows rather than assuming block i belongs to row i
    order = np.argsort(sg)
    loc = np.searchsorted(sg[order], gid_main)
    ok = loc < sg.size
    ok[ok] &= sg[order][loc[ok]] == gid_main[ok]
    rows = order[loc[ok]]
    neff_m = np.full(gid_main.size, np.nan)
    fN310_m = np.full(gid_main.size, np.nan)
    fN_lt2_m = np.full(gid_main.size, np.nan)
    fN2050_m = np.full(gid_main.size, np.nan)
    nstar_m = np.zeros(gid_main.size)
    neff_m[ok] = neff[rows]
    fN310_m[ok] = fN310[rows]
    fN_lt2_m[ok] = fN_lt2[rows]
    fN2050_m[ok] = fN2050[rows]
    nstar_m[ok] = counts[rows]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, gid=gid_main, z=z, f_esc=fesc, M_200=m200,
                        Ndot_int=ndot, neff=neff_m, fN310=fN310_m,
                        fN_lt2=fN_lt2_m, fN2050=fN2050_m, n_star=nstar_m,
                        f_HI=fhi)
    print(f"  [write] {out.name}  ({time.time() - t0:.0f}s, "
          f"{100.0 * np.isfinite(fN310_m).mean():.1f}% with stars)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--variant", default="dustfree")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    snaps = ALL_SNAPS if a.all else ([a.snap] if a.snap else [])
    if not snaps:
        ap.error("give --snap or --all")
    for s in snaps:
        p = CATALOG_DIR / f"ion_{s:03d}_{a.variant}.hdf5"
        if not p.exists():
            print(f"  [skip] snap{s:03d}: no catalog", flush=True)
            continue
        build(s, a.variant, a.force)


if __name__ == "__main__":
    main()
