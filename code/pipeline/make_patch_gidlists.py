#!/usr/bin/env python3
"""Build the gid lists needed to bring a catalog up to full coverage.

For the snapshots whose existing rows are already new-vintage (verified: every
gid is in the current runlist, zero orphans, and M_200/M_gas match the current
group catalog exactly), there is no reason to recompute what is already there.
Only the halos the current runlist contains and the catalog does not need to be
run:

    patch = current_runlist - gids_already_in_catalog

This is the opposite of how tables_rebuild/rest_snap*.npy was built. That list
was `old_runlist - catalog`, which is wrong in both directions: ~80% of its
entries are gids the current group catalog no longer calls star-bearing halos
(rb102 confirmed this empirically -- 3.63M processed, ok=0, every one a
prescreen skip), while ~18M gids the current runlist *does* contain were left
uncovered.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

import hdf5plugin  # noqa: F401
import h5py

RUNLIST_DIR = "/home/yuanbian/project/LyC/tables_newgc"
CATALOG_DIR = "/orcd/pool/008/yuanbian/LyC/catalogs"


def build(snap: int, out_dir: str, dry_run: bool) -> None:
    runlist = np.load(os.path.join(RUNLIST_DIR, f"runlist_snap{snap:03d}.npy"))

    present = []
    for variant in ("dtm", "dustfree"):
        path = os.path.join(CATALOG_DIR, f"ion_{snap:03d}_{variant}.hdf5")
        if not os.path.exists(path):
            print(f"[snap {snap:03d}] no {variant} catalog at {path}")
            continue
        with h5py.File(path, "r") as h:
            present.append(np.asarray(h["gid"][:]))

    if not present:
        print(f"[snap {snap:03d}] no existing catalog -> the whole runlist must be run")
        patch = runlist
        covered = np.array([], dtype=np.int64)
    else:
        # A halo counts as covered only if BOTH variants have it; the pair has to
        # stay matched, and 4 of 11 snapshots were already found to disagree
        # between dtm and dustfree by a few thousand rows.
        covered = present[0] if len(present) == 1 else np.intersect1d(*present)
        patch = np.setdiff1d(runlist, covered)

    stray = np.setdiff1d(covered, runlist)
    print(f"[snap {snap:03d}] runlist={runlist.size:,}  covered_by_both={covered.size:,}  "
          f"patch={patch.size:,} ({patch.size / max(runlist.size, 1):.1%})")
    if len(present) == 2 and present[0].size != present[1].size:
        print(f"           dtm={present[0].size:,} vs dustfree={present[1].size:,} "
              f"-> {abs(present[0].size - present[1].size):,} unmatched rows go back into the patch")
    if stray.size:
        print(f"           WARNING: {stray.size:,} catalog gids are NOT in the current runlist")

    if dry_run:
        return
    out = os.path.join(out_dir, f"patch_snap{snap:03d}.npy")
    tmp = out + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, patch.astype(np.int64))
    os.replace(tmp, out)
    print(f"           -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", type=str, required=True)
    parser.add_argument("--out-dir", type=str, default=RUNLIST_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for snap in [int(s) for s in args.snaps.split(",") if s.strip()]:
        build(snap, args.out_dir, args.dry_run)


if __name__ == "__main__":
    main()
