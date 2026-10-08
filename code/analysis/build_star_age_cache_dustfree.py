"""Build the star-age photon-rate cache from the DUST-FREE catalogs.

Same binning and streaming logic as compute_star_age_snapshot() in
plot_preliminary_science_figures.py, but reading ion_*_dustfree.hdf5 so the
f_esc(t_star) figures match the paper's default (dust-free) convention.

snap048 is skipped: its stars group is misaligned (age_star is missing 9,769
rows from the middle; age<->Ndot pairing is wrong for ~97% of rows) in BOTH
the dtm and dustfree merges. snap121 has no age_star field. snap086 excluded
as in the dtm cache.

Output: figures/prelim_science/prelim_star_age_stats_dustfree_v1.npz
"""
import os
import sys

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_preliminary_science_figures import (
    AGE_CENTERS_MYR,
    AGE_EDGES_MYR,
    CATALOG_DIR,
    OUTDIR,
    STAR_CHUNK_SIZE,
)

SNAPS = [24, 36, 48, 57, 74, 80, 92, 97, 111, 116]
OUT_PATH = os.path.join(OUTDIR, "prelim_star_age_stats_dustfree_v1.npz")

# snap048's production-catalog stars group is misaligned (see memory
# bug-snap048-star-misalignment); the 2026-07-30 newgc re-run is clean, so
# read that snapshot from catalogs_newgc instead.
NEWGC_DIR = "/orcd/pool/008/yuanbian/LyC/catalogs_newgc"
NEWGC_SNAPS = {48}


def compute_snapshot(snap: int):
    base = NEWGC_DIR if snap in NEWGC_SNAPS else CATALOG_DIR
    path = os.path.join(base, f"ion_{snap:03d}_dustfree.hdf5")
    print(f"[star-age-df] snap{snap:03d}", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=32 * 1024 * 1024) as f:
        if "stars" not in f or "age_star" not in f["stars"]:
            print("  [skip] no stars/age_star", flush=True)
            return None
        z = float(f.attrs["Redshift"])
        n_age = int(f["stars/age_star"].shape[0])
        n_ndot = int(f["stars/Ndot_int"].shape[0])
        if n_age != n_ndot:
            print(f"  [skip] misaligned stars group: age={n_age:,} ndot={n_ndot:,}", flush=True)
            return None
        hist_int = np.zeros(len(AGE_CENTERS_MYR), dtype=np.float64)
        hist_esc = np.zeros(len(AGE_CENTERS_MYR), dtype=np.float64)
        total_int = total_esc = 0.0
        n_rows = 0
        for start in range(0, n_age, STAR_CHUNK_SIZE):
            stop = min(start + STAR_CHUNK_SIZE, n_age)
            if start and start % 50_000_000 == 0:
                print(f"  snap{snap:03d}: {start:,}/{n_age:,}", flush=True)
            age_myr = f["stars/age_star"][start:stop] * 1.0e3
            ndot_int = f["stars/Ndot_int"][start:stop]
            ndot_esc = f["stars/Ndot_esc"][start:stop]
            valid = (
                np.isfinite(age_myr)
                & (age_myr >= 0.0)
                & np.isfinite(ndot_int)
                & (ndot_int > 0.0)
                & np.isfinite(ndot_esc)
            )
            if not np.any(valid):
                continue
            age = age_myr[valid]
            ni = ndot_int[valid]
            ne = np.clip(ndot_esc[valid], 0.0, None)
            n_rows += int(age.size)
            total_int += float(np.sum(ni))
            total_esc += float(np.sum(ne))
            hist_int += np.histogram(age, bins=AGE_EDGES_MYR, weights=ni)[0]
            hist_esc += np.histogram(age, bins=AGE_EDGES_MYR, weights=ne)[0]
    return dict(snap=snap, z=z, n_rows=n_rows, total_int=total_int,
                total_esc=total_esc, hist_int=hist_int, hist_esc=hist_esc)


def main():
    rows = [r for r in (compute_snapshot(s) for s in SNAPS) if r is not None]
    payload = {
        "snap": np.array([r["snap"] for r in rows], dtype=np.int32),
        "z": np.array([r["z"] for r in rows]),
        "n_rows": np.array([r["n_rows"] for r in rows], dtype=np.float64),
        "total_int": np.array([r["total_int"] for r in rows]),
        "total_esc": np.array([r["total_esc"] for r in rows]),
        "hist_int": np.vstack([r["hist_int"] for r in rows]),
        "hist_esc": np.vstack([r["hist_esc"] for r in rows]),
        "age_edges_myr": AGE_EDGES_MYR,
        "age_centers_myr": AGE_CENTERS_MYR,
    }
    np.savez_compressed(OUT_PATH, **payload)
    print(f"[star-age-df] wrote {OUT_PATH} with {len(rows)} snapshots", flush=True)


if __name__ == "__main__":
    main()
