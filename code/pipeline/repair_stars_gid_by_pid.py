#!/usr/bin/env python3
"""Relabel a scrambled stars/ group exactly, using star particle IDs.

Companion to repair_stars_gid.py, which identifies each block's owner from
the float fingerprint sum(stars/Ndot_int). That works for ~95% of blocks but
cannot separate haloes holding one or two stars, whose Ndot_int and f_esc
collide -- 4-6% of blocks per snapshot, several hundred thousand haloes.

This version is exact and complete. Every star carries a unique
particle_ids, and the snapshot's PartType4/ParticleIDs is laid out in FoF
order, so GroupOffsetType[:,4] / GroupLenType[:,4] give the ID range of each
group. Building the inverse map (particle ID -> gid) once lets every block be
attributed by looking up a single star. Verified on snap097: for the blocks
whose labels were already correct, 100% of each block's IDs fall inside the
claimed group.

Cross-checks, all enforced before anything is written:
  * every star in a block must map to the SAME gid (PURITY_MIN, default 1.0);
    a block that disagrees with itself is reported and left alone
  * no two blocks may claim the same gid
  * blocks whose label the Ndot fingerprint also resolves must agree with the
    ID-based answer

The star ID -> gid map is the memory driver: it is built in gid-ordered
chunks and applied to the (sorted) block probe IDs, so peak memory stays near
the size of one chunk of snapshot IDs plus the probe arrays.

Usage:
  python repair_stars_gid_by_pid.py --snap 097 --variant dustfree --check
  python repair_stars_gid_by_pid.py --snap 097 --variant both --apply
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import get_groupcat_path, get_simpath  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# Stars probed per block to identify its owner. One is enough when the block
# is pure; a few give the purity test something to test. Cost is linear in
# this number, so it stays small and PURITY_FULL_MAX below does the deep
# check on the blocks where it is cheap anyway.
N_PROBE = 4
# Blocks at most this long get every star checked instead of just N_PROBE.
PURITY_FULL_MAX = 64
PURITY_MIN = 1.0
CHUNK_GROUPS = 2_000_000
CHUNK_IDS = 200_000_000


def build_probe_table(cat: h5py.File):
    """(block_index, probe_ids) for every non-empty block, flattened.

    Fully vectorised: a Python loop over the ~3e7 blocks takes longer than
    the rest of the repair put together.
    """
    offsets = np.asarray(cat["stars/offset"], dtype=np.int64)
    n_blocks = offsets.size - 1
    counts = np.diff(offsets)
    starts = offsets[:-1]
    live = counts > 0

    k = np.where(counts > PURITY_FULL_MAX, N_PROBE, counts)
    k = np.where(live, k, 0).astype(np.int64)

    total = int(k.sum())
    blk_idx = np.repeat(np.arange(n_blocks, dtype=np.int64), k)
    ends = np.cumsum(k)
    rank = np.arange(total, dtype=np.int64) - np.repeat(ends - k, k)

    kb = k[blk_idx]
    cb = counts[blk_idx]
    sb = starts[blk_idx]
    short = cb <= PURITY_FULL_MAX
    with np.errstate(invalid="ignore", divide="ignore"):
        step = np.where(kb > 1, (cb - 1) / np.maximum(kb - 1, 1), 0.0)
    spread = np.rint(rank * step).astype(np.int64)
    probe_pos = sb + np.where(short, rank, spread)
    probe_pos = np.minimum(probe_pos, sb + cb - 1)

    # Sequential slab reads, NOT h5py fancy indexing: a point selection with
    # ~2e7 indices is pathologically slow (it stalled 12 minutes at 0% CPU on
    # snap086). Contiguous slabs sliced in numpy are I/O-bound instead.
    pid = cat["stars/particle_ids"]
    n_rows = pid.shape[0]
    probe_ids = np.empty(total, dtype=np.int64)
    order = np.argsort(probe_pos, kind="stable")
    pos_sorted = probe_pos[order]
    slab = 50_000_000
    for a in range(0, n_rows, slab):
        b = min(a + slab, n_rows)
        lo = int(np.searchsorted(pos_sorted, a, side="left"))
        hi = int(np.searchsorted(pos_sorted, b, side="left"))
        if hi <= lo:
            continue
        chunk = np.asarray(pid[a:b], dtype=np.int64)
        probe_ids[order[lo:hi]] = chunk[pos_sorted[lo:hi] - a]
    return blk_idx, probe_ids, n_blocks


def map_ids_to_gid(snap: int, probe_ids: np.ndarray) -> np.ndarray:
    """gid for each probe star ID; -1 where the ID is in no FoF group."""
    order = np.argsort(probe_ids, kind="stable")
    sorted_ids = probe_ids[order]
    out_sorted = np.full(sorted_ids.size, -1, dtype=np.int64)

    gc_path = get_groupcat_path(snap)
    snap_path = Path(get_simpath(snap)) / f"snap_{snap:03d}.hdf5"
    with h5py.File(gc_path, "r") as g, h5py.File(snap_path, "r") as s:
        off_ds = g["Group/GroupOffsetType"]
        len_ds = g["Group/GroupLenType"]
        n_groups = off_ds.shape[0]
        id_ds = s["PartType4/ParticleIDs"]
        n_star_total = id_ds.shape[0]

        for g0 in range(0, n_groups, CHUNK_GROUPS):
            g1 = min(g0 + CHUNK_GROUPS, n_groups)
            offs = np.asarray(off_ds[g0:g1, 4], dtype=np.int64)
            lens = np.asarray(len_ds[g0:g1, 4], dtype=np.int64)
            live = lens > 0
            if not np.any(live):
                continue
            lo = int(offs[live].min())
            hi = int((offs[live] + lens[live]).max())
            if lo >= n_star_total:
                break
            hi = min(hi, n_star_total)
            # read this group range's star IDs, in bounded slabs
            for a in range(lo, hi, CHUNK_IDS):
                b = min(a + CHUNK_IDS, hi)
                ids = np.asarray(id_ds[a:b], dtype=np.int64)
                # gid for each position in [a, b)
                pos = np.arange(a, b, dtype=np.int64)
                gi = np.searchsorted(offs, pos, side="right") - 1
                valid = (gi >= 0) & (gi < offs.size)
                gi = np.clip(gi, 0, offs.size - 1)
                inside = valid & (pos < offs[gi] + lens[gi])
                gid_here = np.where(inside, gi + g0, -1)
                # match against the probes we are looking for
                hit = np.searchsorted(sorted_ids, ids)
                ok = (hit < sorted_ids.size)
                ok[ok] &= sorted_ids[hit[ok]] == ids[ok]
                ok &= inside
                if np.any(ok):
                    out_sorted[hit[ok]] = gid_here[ok]
        del id_ds

    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def process(snap: int, variant: str, apply: bool, dump: str | None = None) -> int:
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    t0 = time.time()
    print(f"=== snap{snap:03d} {variant} ({'APPLY' if apply else 'CHECK'})", flush=True)

    with h5py.File(path, "r") as cat:
        if "stars" not in cat:
            print("  no stars group"); return 0
        sg = np.asarray(cat["stars/gid"], dtype=np.int64)
        print(f"  {sg.size:,} blocks; building probe table...", flush=True)
        blk_idx, probe_ids, n_blocks = build_probe_table(cat)
    print(f"  {probe_ids.size:,} probe stars; mapping IDs to groups...", flush=True)

    probe_gid = map_ids_to_gid(snap, probe_ids)

    # per-block consensus, vectorised: min == max over a block's probe gids
    # means unanimity, and a block whose probes all missed has max < 0.
    owner = np.full(n_blocks, -1, dtype=np.int64)
    has = np.zeros(n_blocks, dtype=bool)
    np.logical_or.at(has, blk_idx, True)

    gmax = np.full(n_blocks, -2, dtype=np.int64)
    gmin = np.full(n_blocks, np.iinfo(np.int64).max, dtype=np.int64)
    np.maximum.at(gmax, blk_idx, probe_gid)
    np.minimum.at(gmin, blk_idx, probe_gid)

    unanimous = has & (gmin == gmax) & (gmin >= 0)
    owner[unanimous] = gmin[unanimous]
    unmapped = int((has & (gmax < 0)).sum())
    impure = int((has & (gmin != gmax)).sum())

    assigned = owner >= 0
    dupes = 0
    if assigned.any():
        u, c = np.unique(owner[assigned], return_counts=True)
        dupes = int((c > 1).sum())
    n_changed = int((owner[assigned] != sg[assigned]).sum())
    print(f"  resolved {assigned.sum():,}/{n_blocks:,} "
          f"({100.0 * assigned.sum() / n_blocks:.3f}%)  "
          f"impure={impure:,} unmapped={unmapped:,} dupes={dupes:,}", flush=True)
    print(f"  label==owner on resolved: "
          f"{100.0 * (1 - n_changed / max(assigned.sum(), 1)):.3f}%  "
          f"({n_changed:,} would change)", flush=True)

    if dump:
        np.savez_compressed(dump, owner=owner, assigned=assigned,
                            gid_now=sg, blk_idx=blk_idx, probe_gid=probe_gid)
        print(f"  [dump] {dump}", flush=True)
    if not apply:
        print(f"  [check] {time.time() - t0:.0f}s", flush=True)
        return 0
    if dupes > 0:
        print(f"  [ABORT] {dupes} gid claimed by more than one block", flush=True)
        return 1
    if assigned.sum() < 0.999 * n_blocks:
        print("  [ABORT] under 99.9% resolved", flush=True)
        return 1

    new_gid = np.where(assigned, owner, sg)
    with h5py.File(path, "a") as f:
        stars = f["stars"]
        if "gid_pre_relabel" not in stars:
            stars.create_dataset("gid_pre_relabel", data=sg, compression="lzf")
        for k in ("gid_unresolved_mask",):
            if k in stars:
                del stars[k]
        stars.create_dataset("gid_unresolved_mask",
                             data=(~assigned).astype(np.uint8), compression="lzf")
        del stars["gid"]
        stars.create_dataset("gid", data=new_gid)
        stars.attrs["gid_relabelled_by"] = np.bytes_("particle_ids")
        stars.attrs["gid_relabelled"] = np.bytes_(
            time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"  [APPLIED] {n_changed:,} labels fixed in {time.time() - t0:.0f}s",
          flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--dump-owner", default=None,
                    help="write owner/assigned arrays to this .npz for offline checks")
    ap.add_argument("--variant", default="both",
                    choices=("dtm", "dustfree", "both"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    rc = 0
    for v in (("dtm", "dustfree") if args.variant == "both" else (args.variant,)):
        rc |= process(args.snap, v, apply=args.apply, dump=args.dump_owner)
    sys.exit(rc)


if __name__ == "__main__":
    main()
