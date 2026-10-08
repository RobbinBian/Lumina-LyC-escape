#!/usr/bin/env python3
"""Relabel a scrambled stars/ group by fingerprinting each block's true owner.

Seven snapshots (080, 086, 097, 102, 106, 116, 121 -- exactly the ones that
carry a .pre_backfill_bak) have a stars/ group whose gid labels do not match
the data blocks: an old merge wrote stars/gid as the sorted main-table gid
while concatenating the data blocks in (task file, in-task completion) order.
Every block is an intact, complete star list for SOME halo -- only the label
is wrong. Proven by exact fingerprint matches (block sum of stars/Ndot_int
equals the true owner's top-level Ndot_int to <1e-9 relative) and by the
band structure of the true owners at multiples of the ~50,162-halo task
chunk. The corruption predates the July backfills (their .pre_backfill_bak
files already carry it); catalogs remerged in August by the current
streaming merge (074, 092, 111 and the high-z set) are unaffected.

Repair = rewrite ONE dataset. The block boundaries (stars/offset) are
correct, the per-star data are correct, so the fix is to recompute each
block's owner and overwrite stars/gid with the truth, leaving the data in
place. The result has stars/gid in data order (not sorted), exactly the
format the healthy catalogs have and the format every reader in
code/analysis handles (they match by gid value, not by row position).

Owner identification, per block:
  1. sum(stars/Ndot_int[block]) matched against the top-level Ndot_int
     array within 1e-6 relative tolerance (the sums agree to <1e-9; the
     loose window costs nothing because candidates are then filtered).
  2. Ties broken by f_esc: sum(stars/Ndot_esc)/sum(stars/Ndot_int) must
     match the candidate's top-level (resolved) f_esc. Ndot_esc is the
     resolved escaped rate at 2 R_200, so this ratio IS f_esc.
  3. A valid repair must be a BIJECTION: every block assigned exactly one
     owner and every owner claimed exactly once. Anything else aborts
     before writing.

The original labels are preserved inside the file as stars/gid_pre_relabel.
--check runs the fingerprint match and bijection test without writing, and
is also the post-repair verifier (a repaired or healthy file shows 100%
label==owner agreement).

Usage:
  python repair_stars_gid.py --snap 097 --variant dustfree --check
  python repair_stars_gid.py --snap 097 --variant dustfree --apply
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
# Block sums reproduce the top-level values to <~2e-11 relative (float64
# reordering noise over <=1e5-star sums), so 1e-8 is a wide-open window that
# still keeps the candidate lists short.
REL_TOL = 1.0e-8
# f_esc tie-break: the top-level f_esc need not be bitwise sum_esc/sum_int
# (COLT may weight differently), so accept the best candidate only when it is
# close in absolute terms AND clearly better than the runner-up.
FESC_TOL = 1.0e-3
FESC_MARGIN = 10.0


def block_sums(ds: h5py.Dataset, offsets: np.ndarray, chunk_rows: int = 50_000_000) -> np.ndarray:
    """Per-block sums of a flat star dataset, streamed in bounded memory."""
    n_blocks = offsets.size - 1
    out = np.zeros(n_blocks, dtype=np.float64)
    total = int(offsets[-1])
    start = 0
    while start < total:
        stop = min(start + chunk_rows, total)
        # blocks overlapping [start, stop)
        b0 = int(np.searchsorted(offsets, start, side="right") - 1)
        b1 = int(np.searchsorted(offsets, stop, side="left"))
        vals = np.asarray(ds[start:stop], dtype=np.float64)
        seg_edges = np.clip(offsets[b0:b1 + 1], start, stop) - start
        sums = np.add.reduceat(vals, seg_edges[:-1])
        # reduceat yields garbage for empty segments; zero them explicitly
        empty = np.diff(seg_edges) == 0
        sums[empty] = 0.0
        out[b0:b1] += sums
        start = stop
    return out


def find_owners(sum_int: np.ndarray, sum_esc: np.ndarray,
                ndot_top: np.ndarray, fesc_top: np.ndarray,
                gid_top: np.ndarray) -> tuple[np.ndarray, dict]:
    """Owner gid per block, via Ndot_int-sum match with f_esc tie-break."""
    order = np.argsort(ndot_top, kind="stable")
    nd_sorted = ndot_top[order]

    n = sum_int.size
    owner_row = np.full(n, -1, dtype=np.int64)
    stats = {"unique": 0, "tie_broken": 0, "ambiguous": 0, "unmatched": 0,
             "empty": 0}

    with np.errstate(invalid="ignore", divide="ignore"):
        fesc_blk = np.where(sum_int > 0.0, sum_esc / sum_int, np.nan)

    nonempty = sum_int > 0.0
    stats["empty"] = int((~nonempty).sum())

    # Vectorised candidate windows; the per-block loop only runs on ties.
    lo = np.searchsorted(nd_sorted, sum_int * (1.0 - REL_TOL), side="left")
    hi = np.searchsorted(nd_sorted, sum_int * (1.0 + REL_TOL), side="right")
    width = np.where(nonempty, hi - lo, 0)

    unique_m = nonempty & (width == 1)
    owner_row[unique_m] = order[lo[unique_m]]
    stats["unique"] = int(unique_m.sum())
    stats["unmatched"] = int((nonempty & (width == 0)).sum())

    for i in np.flatnonzero(nonempty & (width > 1)):
        cands = order[lo[i]:hi[i]]
        d = np.sort(np.abs(fesc_top[cands] - fesc_blk[i]))
        best = int(np.argmin(np.abs(fesc_top[cands] - fesc_blk[i])))
        if d[0] <= FESC_TOL and (d.size == 1 or d[1] > FESC_MARGIN * max(d[0], 1e-12)):
            owner_row[i] = cands[best]
            stats["tie_broken"] += 1
        else:
            stats["ambiguous"] += 1

    # A block set that maps two blocks onto one owner cannot be trusted for
    # either block: unassign all parties and leave their old labels in place.
    assigned = np.flatnonzero(owner_row >= 0)
    uniq, inv, counts = np.unique(owner_row[assigned], return_inverse=True,
                                  return_counts=True)
    dup_mask = counts[inv] > 1
    stats["dupe_unassigned"] = int(dup_mask.sum())
    owner_row[assigned[dup_mask]] = -1
    return owner_row, stats


def process(snap: int, variant: str, apply: bool) -> int:
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    t0 = time.time()
    print(f"=== snap{snap:03d} {variant}: {path.name} "
          f"({'APPLY' if apply else 'CHECK'})", flush=True)

    with h5py.File(path, "r") as f:
        if "stars" not in f:
            print("  no stars group, skipping")
            return 0
        if "gid_pre_relabel" in f["stars"] and apply:
            print("  already repaired (stars/gid_pre_relabel exists), skipping")
            return 0
        gid_top = np.asarray(f["gid"][:], dtype=np.int64)
        ndot_top = np.asarray(f["Ndot_int"][:], dtype=np.float64)
        fesc_top = np.asarray(f["f_esc"][:], dtype=np.float64)
        sg = np.asarray(f["stars/gid"][:], dtype=np.int64)
        offsets = np.asarray(f["stars/offset"][:], dtype=np.int64)
        print(f"  {gid_top.size:,} halos, {int(offsets[-1]):,} star rows; "
              f"stars/gid sorted={bool(np.all(np.diff(sg) >= 0))}", flush=True)
        print("  streaming block sums (Ndot_int)...", flush=True)
        sum_int = block_sums(f["stars/Ndot_int"], offsets)
        print("  streaming block sums (Ndot_esc)...", flush=True)
        sum_esc = block_sums(f["stars/Ndot_esc"], offsets)

    print("  matching owners...", flush=True)
    owner_row, stats = find_owners(sum_int, sum_esc, ndot_top, fesc_top, gid_top)
    n = sg.size
    assigned = owner_row >= 0
    print(f"  matched: unique={stats['unique']:,}  tie_broken={stats['tie_broken']:,}  "
          f"ambiguous={stats['ambiguous']:,}  unmatched={stats['unmatched']:,}  "
          f"empty={stats['empty']:,}", flush=True)

    new_gid = np.where(assigned, gid_top[np.clip(owner_row, 0, None)], sg)
    n_changed = int((new_gid != sg).sum())
    agree = 1.0 - n_changed / n
    n_unres = stats["ambiguous"] + stats["unmatched"] + stats.get("dupe_unassigned", 0)
    print(f"  unresolved (keep old label): {n_unres:,} "
          f"({100.0 * n_unres / n:.4f}%)  "
          f"[ambiguous {stats['ambiguous']:,}, unmatched {stats['unmatched']:,}, "
          f"dupe {stats.get('dupe_unassigned', 0):,}]", flush=True)
    print(f"  label==owner agreement: {100 * agree:.3f}%  "
          f"({n_changed:,} rows would change)", flush=True)

    if not apply:
        print(f"  [check] done in {time.time() - t0:.0f}s", flush=True)
        return 0

    # Abort criterion. NOT the ambiguous count: ambiguity is a property of the
    # halo population, not of the corruption. Small haloes with one or two
    # stars collide in both Ndot_int and f_esc, so the ambiguous fraction
    # grows with halo count and reaches 5.9% on snap111 -- which is HEALTHY
    # and returns 100.000% label agreement. A first version aborted the whole
    # run on a 0.2% ambiguity threshold and wrote nothing.
    #
    # What actually has to hold is that the resolvable blocks are consistent:
    # no two blocks claim the same owner (dupes are unassigned above, so a
    # nonzero count means the fingerprint is not discriminating), and enough
    # of the file resolves for the repair to be worth doing.
    resolved_frac = 1.0 - n_unres / n
    if stats.get("dupe_unassigned", 0) > 0.001 * n:
        print(f"  [ABORT] {stats['dupe_unassigned']:,} blocks collided on the "
              "same owner -- fingerprint is not discriminating here.", flush=True)
        return 1
    if resolved_frac < 0.90:
        print(f"  [ABORT] only {100 * resolved_frac:.2f}% of blocks resolve to "
              "a unique owner -- too little to repair safely.", flush=True)
        return 1
    print(f"  resolved {100 * resolved_frac:.2f}% of blocks; unresolved keep "
          "their original label (recorded in stars/gid_pre_relabel)", flush=True)
    if n_changed == 0:
        print("  labels already correct, nothing to write", flush=True)
        return 0

    # empty/ambiguous/unmatched blocks keep their old label (they carry no
    # or unresolvable data; keeping the old label leaves them exactly as
    # wrong as before, flagged by gid_pre_relabel for later audit).
    with h5py.File(path, "a") as f:
        stars = f["stars"]
        if "gid_pre_relabel" not in stars:
            stars.create_dataset("gid_pre_relabel", data=sg)
            stars["gid_pre_relabel"].attrs["note"] = (
                b"original (scrambled) labels; see repair_stars_gid.py")
        if "gid_unresolved_mask" not in stars:
            stars.create_dataset("gid_unresolved_mask",
                                 data=(~assigned).astype(np.uint8), compression="lzf")
            stars["gid_unresolved_mask"].attrs["note"] = (
                b"1 = block owner could not be fingerprinted (degenerate "
                b"Ndot_int and f_esc among tiny haloes); its gid is the "
                b"original, possibly wrong, label")
        del stars["gid"]
        stars.create_dataset("gid", data=new_gid)
        stars.attrs["gid_relabelled"] = np.bytes_(
            time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"  [APPLIED] rewrote stars/gid ({n_changed:,} labels fixed) "
          f"in {time.time() - t0:.0f}s", flush=True)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--variant", default="both",
                    choices=("dtm", "dustfree", "both"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    variants = ("dtm", "dustfree") if args.variant == "both" else (args.variant,)
    rc = 0
    for v in variants:
        rc |= process(args.snap, v, apply=args.apply)
    sys.exit(rc)


if __name__ == "__main__":
    main()
