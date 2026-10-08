#!/usr/bin/env python3
"""Extract every gas cell inside a cube around chosen halos, FoF member or not.

The showcase quadrant maps are built from a halo's FoF member gas, so they stop
on the group's ragged percolation surface and leave the panel corners empty.
This pulls the *field* gas as well, so the maps can be filled with real cells
instead of being faded out.

Cost control.  PartType0/IntCoordinates is 2.56 TB and there is no spatial
index, but the ordering is not uniform: roughly the first 21% are FoF members
(ordered by group), the next ~50% are spatially ordered with consecutive cells
about one mean cell apart, and the last ~30% are spatially unordered.  Each
HDF5 chunk holds 2^21 cells, which at the mean cell spacing of 500/6000 cMpc
covers a ~10 cMpc region, so in the ordered part a cheap per-chunk sample tells
us which chunks can possibly touch a 0.66 cMpc target.  Only those chunks, plus
the whole unordered tail, are read in full.

Output: an npz per halo with the field-gas indices and their physical fields.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import h5py

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_showcase_neutral_island import (  # noqa: E402
    DEFAULT_GASPATH,
    DEFAULT_SIMPATH,
    read_groupcat_row,
    read_sim_meta,
)

BOX_INT = 2.0**32
FIELDS = ("Masses", "Density", "HII_Fraction", "InternalEnergy", "GFM_Metallicity")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, default=111)
    p.add_argument("--gids", type=int, nargs="+", default=[27, 23])
    p.add_argument("--half-ckpc", type=float, default=340.0,
                   help="half-width of the cube to extract, per halo")
    p.add_argument("--sample-per-chunk", type=int, default=512)
    p.add_argument("--margin", type=float, default=0.35,
                   help="fractional pad on each sampled chunk bounding box")
    p.add_argument("--simpath", type=Path, default=DEFAULT_SIMPATH)
    p.add_argument("--gaspath", type=Path, default=DEFAULT_GASPATH)
    p.add_argument("--outdir", type=Path,
                   default=Path("/home/yuanbian/project/LyC/figures/_intermediate_cache/halo_field_gas"))
    return p.parse_args()


def main():
    args = parse_args()
    meta = read_sim_meta(args.snap, args.simpath)
    h, box_ckpc = meta["h"], meta["box_ckpc"]
    # target centres in units of box fraction, which is what IntCoordinates uses
    centres, r200 = {}, {}
    for gid in args.gids:
        pos = np.asarray(
            read_groupcat_row(args.simpath, args.snap, "Group", "GroupPos", gid), dtype=np.float64
        )
        centres[gid] = ((pos % meta["box_code"]) / h) / box_ckpc
        r200[gid] = float(
            read_groupcat_row(args.simpath, args.snap, "Group", "Group_R_Crit200", gid)
        ) / h
        print(f"[target] gid {gid}: centre {centres[gid]} box-frac, R200 {r200[gid]:.0f} ckpc",
              flush=True)
    hf = float(args.half_ckpc) / box_ckpc  # half-width in box fractions

    pt0 = args.gaspath / "PartType0"
    path = pt0 / f"IntCoordinates_{args.snap:03d}.hdf5"
    t_start = time.time()
    with h5py.File(path, "r") as f:
        d = f["IntCoordinates"]
        n = d.shape[0]
        cs = d.chunks[0]
        n_chunks = (n + cs - 1) // cs
        print(f"[scan] {n:,} cells, {n_chunks:,} chunks of {cs:,}", flush=True)

        # ---- pass 1: cheap per-chunk sample -> which chunks must be read -----
        need = np.zeros(n_chunks, dtype=bool)
        k = int(args.sample_per_chunk)
        t0 = time.time()
        for c in range(n_chunks):
            i0 = c * cs
            i1 = min(i0 + k, n)
            if i1 <= i0:
                continue
            a = d[i0:i1].astype(np.float64) / BOX_INT
            if a.size == 0:
                need[c] = True      # cannot rule it out, so read it
                continue
            lo, hi = a.min(axis=0), a.max(axis=0)
            span = hi - lo
            if np.any(span > 0.25):
                need[c] = True          # unordered chunk: cannot be excluded
                continue
            pad = args.margin * np.maximum(span, 1e-6)
            lo, hi = lo - pad, hi + pad
            # Periodic AABB overlap, axis by axis: two intervals touch iff the
            # wrapped distance between their centres is within the sum of their
            # half-widths.  The earlier form compared edge-to-edge wrapped
            # distances against a single half-width, which is satisfied almost
            # always and flagged ~7800 chunks where a few dozen are possible.
            c_chunk = 0.5 * (lo + hi)
            h_chunk = 0.5 * (hi - lo)
            for gid in args.gids:
                sep = np.abs(centres[gid] - c_chunk)
                sep = np.minimum(sep, 1.0 - sep)   # not `d`: that is the dataset
                if np.all(sep <= hf + h_chunk):
                    need[c] = True
                    break
            if c % 10000 == 0 and c:
                print(f"  [index] {c:,}/{n_chunks:,} chunks, {need[:c].sum():,} flagged, "
                      f"{time.time()-t0:.0f}s", flush=True)
        n_need = int(need.sum())
        print(f"[index] must read {n_need:,}/{n_chunks:,} chunks "
              f"({n_need*cs*12/1e12:.2f} TB) after {time.time()-t0:.0f}s", flush=True)

        # ---- pass 2: read the flagged chunks, keep cells inside each cube ----
        hits = {gid: [] for gid in args.gids}
        t0 = time.time()
        done = 0
        for c in np.flatnonzero(need):
            i0 = c * cs
            i1 = min(i0 + cs, n)
            a = d[i0:i1].astype(np.float64) / BOX_INT
            for gid in args.gids:
                dr = a - centres[gid][None, :]
                dr -= np.round(dr)
                sel = np.flatnonzero(np.all(np.abs(dr) <= hf, axis=1))
                if sel.size:
                    hits[gid].append(sel + i0)
            done += 1
            if done % 200 == 0:
                frac = done / max(n_need, 1)
                el = time.time() - t0
                print(f"  [read] {done:,}/{n_need:,} chunks ({100*frac:.1f}%), "
                      f"{el/60:.1f} min elapsed, ~{el/max(frac,1e-9)/60*(1-frac):.1f} min left",
                      flush=True)

    args.outdir.mkdir(parents=True, exist_ok=True)
    for gid in args.gids:
        idx = np.unique(np.concatenate(hits[gid])) if hits[gid] else np.zeros(0, dtype=np.int64)
        print(f"[gid {gid}] {idx.size:,} cells in the +-{args.half_ckpc:.0f} ckpc cube", flush=True)
        out = {"gid": gid, "index": idx, "half_ckpc": args.half_ckpc,
               "centre_boxfrac": centres[gid], "r200_ckpc": r200[gid]}
        with h5py.File(pt0 / f"IntCoordinates_{args.snap:03d}.hdf5", "r") as f:
            out["IntCoordinates"] = f["IntCoordinates"][idx, :] if idx.size else np.zeros((0, 3))
        for name in FIELDS:
            fp = pt0 / f"{name}_{args.snap:03d}.hdf5"
            with h5py.File(fp, "r") as f:
                key = name if name in f else list(f.keys())[0]
                out[name] = f[key][idx] if idx.size else np.zeros(0)
            print(f"    read {name}", flush=True)
        np.savez_compressed(args.outdir / f"field_gas_snap{args.snap:03d}_gid{gid}.npz", **out)
        print(f"    saved {args.outdir / f'field_gas_snap{args.snap:03d}_gid{gid}.npz'}", flush=True)
    print(f"[done] total {(time.time()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
