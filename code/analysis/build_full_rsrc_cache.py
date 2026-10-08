#!/usr/bin/env python3
"""Ndot-weighted source centroid offset, r_src, for every catalog halo.

The catalog's stars group stores no positions, so the earlier r_src numbers
came from a cache that only ever covered the massive-map subsample. Positions
live in the snapshot as PartType4/IntCoordinates, and each catalog star
carries its particle_ids, so the two can be joined exactly.

r_src is the length of the Ndot-weighted mean displacement of a halo's stars
from its GroupPos, in units of Group_R_Crit200. Unlike n_eff (identically 1
for a one-star halo) and fN310 (a two-valued flag there), r_src stays
meaningful all the way down: a halo whose ionizing output is a single star
still has that star sitting somewhere. That matters because the mass range
where f_esc actually varies is logM < 11, and there the median halo holds one
or two stars.

age_ndot is built here too, for the same reason: the Ndot-weighted mean age is
defined for any star count, whereas the 3-10 Myr fraction is not informative
when there is one star to fall inside the window or not.

Displacements are wrapped to the periodic box before the centroid is taken.

Usage:
  python build_full_rsrc_cache.py --snap 121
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_groupcat_path, get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = (Path(__file__).resolve().parents[2] / "figures" /
           "_intermediate_cache" / "modern_astrophysics_series")
SLAB = 30_000_000


def build(snap: int, variant: str = "dustfree", force: bool = False) -> Path:
    out = OUT_DIR / f"full_rsrc_snap{snap:03d}_{variant}_v1.npz"
    if out.exists() and not force:
        print(f"  [have] {out.name}", flush=True)
        return out
    t0 = time.time()
    cat_path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"

    with h5py.File(cat_path, "r") as f:
        sg = np.asarray(f["stars/gid"], dtype=np.int64)
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        pids = np.asarray(f["stars/particle_ids"], dtype=np.int64)
        w = np.asarray(f["stars/Ndot_int"], dtype=np.float64)
        age = np.asarray(f["stars/age_star"], dtype=np.float64) * 1000.0
        gid_main = np.asarray(f["gid"], dtype=np.int64)
        box = float(f.attrs["BoxSize"])
    n_star = pids.size
    n_blk = sg.size
    print(f"  snap{snap:03d}: {n_blk:,} blocks, {n_star:,} stars, box={box:.1f}",
          flush=True)

    # positions for the catalog's stars, joined on particle id by sequential
    # slab reads (a point selection of this size is pathologically slow)
    order = np.argsort(pids, kind="stable")
    pid_sorted = pids[order]
    pos = np.full((n_star, 3), np.nan, dtype=np.float64)
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    with h5py.File(snap_path, "r") as s:
        id_ds = s["PartType4/ParticleIDs"]
        ic_ds = s["PartType4/IntCoordinates"]
        n_tot = id_ds.shape[0]
        for a in range(0, n_tot, SLAB):
            b = min(a + SLAB, n_tot)
            ids = np.asarray(id_ds[a:b], dtype=np.int64)
            hit = np.searchsorted(pid_sorted, ids)
            ok = hit < n_star
            ok[ok] &= pid_sorted[hit[ok]] == ids[ok]
            if not np.any(ok):
                continue
            ic = np.asarray(ic_ds[a:b][ok], dtype=np.float64)
            pos[order[hit[ok]]] = ic / 2.0**32 * box
    n_found = int(np.isfinite(pos[:, 0]).sum())
    print(f"  matched {n_found:,}/{n_star:,} star positions "
          f"({100.0 * n_found / n_star:.2f}%)", flush=True)

    with h5py.File(get_groupcat_path(snap), "r") as g:
        gpos = np.asarray(g["Group/GroupPos"], dtype=np.float64)
        r200 = np.asarray(g["Group/Group_R_Crit200"], dtype=np.float64)

    counts = np.diff(off)
    blk_of_star = np.repeat(np.arange(n_blk, dtype=np.int64), counts)
    centre = gpos[sg[blk_of_star]]
    dr = pos - centre
    dr -= box * np.round(dr / box)          # periodic wrap

    good = np.isfinite(dr[:, 0]) & np.isfinite(w) & (w > 0.0)
    sum_w = np.zeros(n_blk)
    sum_wr = np.zeros((n_blk, 3))
    sum_wage = np.zeros(n_blk)
    np.add.at(sum_w, blk_of_star[good], w[good])
    for k in range(3):
        np.add.at(sum_wr[:, k], blk_of_star[good], (w * dr[:, k])[good])
    np.add.at(sum_wage, blk_of_star[good], (w * age)[good])

    with np.errstate(invalid="ignore", divide="ignore"):
        cen = sum_wr / np.maximum(sum_w, 1e-300)[:, None]
        rv = r200[sg]
        r_src = np.where((sum_w > 0.0) & (rv > 0.0),
                         np.linalg.norm(cen, axis=1) / np.maximum(rv, 1e-300), np.nan)
        age_ndot = np.where(sum_w > 0.0, sum_wage / np.maximum(sum_w, 1e-300), np.nan)

    # stars/gid is a permutation of gid; line blocks up with main-table rows
    o = np.argsort(sg)
    loc = np.searchsorted(sg[o], gid_main)
    ok = loc < sg.size
    ok[ok] &= sg[o][loc[ok]] == gid_main[ok]
    rows = o[loc[ok]]
    r_src_m = np.full(gid_main.size, np.nan)
    age_m = np.full(gid_main.size, np.nan)
    r_src_m[ok] = r_src[rows]
    age_m[ok] = age_ndot[rows]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, gid=gid_main, r_src=r_src_m, age_ndot=age_m)
    print(f"  [write] {out.name}  ({time.time() - t0:.0f}s, "
          f"{100.0 * np.isfinite(r_src_m).mean():.1f}% finite)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--variant", default="dustfree")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    build(a.snap, a.variant, a.force)


if __name__ == "__main__":
    main()
