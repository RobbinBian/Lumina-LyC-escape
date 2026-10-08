#!/usr/bin/env python3
"""Ndot-weighted stellar metallicity per halo, joined from the snapshot.

The age window that matters is metallicity dependent in our own BPASS table
(bin-imf_chab100): at 3.16 Myr the relative LyC output is 1.12 at Z = 0.002
against 0.55 at Z = 0.014, a factor of two. A single window applied to every
halo therefore blurs together populations whose photons switch off at
different times, so the window scan needs to be repeatable inside metallicity
bins.

The catalog's stars group carries no metallicity, but every star carries its
particle_ids and the snapshot holds GFM_Metallicity in PartType4, so the two
join exactly, the same way star positions were recovered for r_src.

Usage:
  python build_full_metallicity_cache.py --snap 121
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
from config import get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = (Path(__file__).resolve().parents[2] / "figures" /
           "_intermediate_cache" / "modern_astrophysics_series")
SLAB = 30_000_000


def build(snap: int, variant: str = "dustfree", force: bool = False) -> Path:
    out = OUT_DIR / f"full_metal_snap{snap:03d}_{variant}_v1.npz"
    if out.exists() and not force:
        print(f"  [have] {out.name}", flush=True)
        return out
    t0 = time.time()
    with h5py.File(CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5", "r") as f:
        sg = np.asarray(f["stars/gid"], dtype=np.int64)
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        pids = np.asarray(f["stars/particle_ids"], dtype=np.int64)
        w = np.asarray(f["stars/Ndot_int"], dtype=np.float64)
        gid_main = np.asarray(f["gid"], dtype=np.int64)
    n_star, n_blk = pids.size, sg.size
    print(f"  snap{snap:03d}: {n_blk:,} blocks, {n_star:,} stars", flush=True)

    order = np.argsort(pids, kind="stable")
    pid_sorted = pids[order]
    Zs = np.full(n_star, np.nan)
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    with h5py.File(snap_path, "r") as s:
        id_ds = s["PartType4/ParticleIDs"]
        z_ds = s["PartType4/GFM_Metallicity"]
        n_tot = id_ds.shape[0]
        for a in range(0, n_tot, SLAB):
            b = min(a + SLAB, n_tot)
            ids = np.asarray(id_ds[a:b], dtype=np.int64)
            hit = np.searchsorted(pid_sorted, ids)
            ok = hit < n_star
            ok[ok] &= pid_sorted[hit[ok]] == ids[ok]
            if not np.any(ok):
                continue
            Zs[order[hit[ok]]] = np.asarray(z_ds[a:b][ok], dtype=np.float64)
    print(f"  matched {int(np.isfinite(Zs).sum()):,}/{n_star:,} "
          f"({100.0 * np.isfinite(Zs).mean():.2f}%)", flush=True)

    counts = np.diff(off)
    blk = np.repeat(np.arange(n_blk, dtype=np.int64), counts)
    good = np.isfinite(Zs) & np.isfinite(w) & (w > 0.0)
    sum_w = np.zeros(n_blk)
    sum_wz = np.zeros(n_blk)
    np.add.at(sum_w, blk[good], w[good])
    np.add.at(sum_wz, blk[good], (w * Zs)[good])
    with np.errstate(invalid="ignore", divide="ignore"):
        Z_blk = np.where(sum_w > 0.0, sum_wz / np.maximum(sum_w, 1e-300), np.nan)

    o = np.argsort(sg)
    loc = np.searchsorted(sg[o], gid_main)
    ok = loc < sg.size
    ok[ok] &= sg[o][loc[ok]] == gid_main[ok]
    Z_main = np.full(gid_main.size, np.nan)
    Z_main[ok] = Z_blk[o[loc[ok]]]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, gid=gid_main, Z_ndot=Z_main)
    print(f"  [write] {out.name}  ({time.time() - t0:.0f}s)", flush=True)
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
