#!/usr/bin/env python3
"""Extract the snap 106 halos that were computed once and then lost.

An unguarded `pipeline_halo.py --merge` rebuilt ion_106_*.hdf5 from a
backfill-only partial directory, taking the catalog from ~19.82M rows down to
16,641,541.  The partial files that held the missing results are gone, and so
are the production done-logs -- but the archive taken 2026-07-29 01:11 captured
those done-logs before they were deleted, and they still record every gid that
completed successfully.

That does not bring the results back; it identifies exactly which halos have to
be recomputed, which is the difference between re-running ~3.2M halos and
re-running the whole 38.9M runlist.

Before trusting the list, this also checks its vintage: the recovered gids must
be a subset of the CURRENT group catalog's runlist, or recomputing them would
mix vintages the way snap 074 did.
"""

from __future__ import annotations

import glob
import os

import numpy as np

import hdf5plugin  # noqa: F401
import h5py

ARCHIVE_DONE = (
    "/orcd/data/mvogelsb/001/yuanbian/LyC_oldgc_archive_2026-07-29"
    "/tables/done_logs_pipeline_both"
)
CATALOG = "/orcd/pool/008/yuanbian/LyC/catalogs/ion_106_dtm.hdf5"
NEW_RUNLIST = "/home/yuanbian/project/LyC/tables_newgc/runlist_snap106.npy"
OLD_RUNLIST = "/home/yuanbian/project/LyC/tables/runlist_snap106.npy"
OUT = "/home/yuanbian/project/LyC/tables_newgc/snap106_lost_gids.txt"
SNAP = 106


def ok_gids_from_done_logs(directory: str, snap: int) -> np.ndarray:
    files = sorted(glob.glob(os.path.join(directory, f"done_snap{snap:03d}_*.tsv")))
    print(f"[done-logs] {len(files)} files in {directory}")
    seen: set[int] = set()
    for path in files:
        with open(path) as fh:
            next(fh, None)
            for line in fh:
                tab = line.find("\t")
                if tab < 0:
                    continue
                if line[tab + 1:tab + 3] == "ok":
                    try:
                        seen.add(int(line[:tab]))
                    except ValueError:
                        pass
    return np.fromiter(seen, dtype=np.int64, count=len(seen))


recovered = np.unique(ok_gids_from_done_logs(ARCHIVE_DONE, SNAP))
print(f"[recovered] {recovered.size:,} gids recorded as ok before the loss")

with h5py.File(CATALOG, "r") as h:
    present = np.asarray(h["gid"][:])
print(f"[catalog]   {present.size:,} gids currently in ion_{SNAP}_dtm.hdf5")

lost = np.setdiff1d(recovered, present, assume_unique=False)
print(f"[lost]      {lost.size:,} gids computed once and no longer present")

new_rl = np.load(NEW_RUNLIST)
in_new = np.isin(lost, new_rl)
print(f"\n[vintage] lost gids that are in the CURRENT runlist: {in_new.sum():,} / {lost.size:,} "
      f"({in_new.mean():.2%})")
if os.path.exists(OLD_RUNLIST):
    old_rl = np.load(OLD_RUNLIST)
    print(f"[vintage] lost gids that are in the OLD runlist:     {np.isin(lost, old_rl).sum():,} "
          f"({np.isin(lost, old_rl).mean():.2%})")

# Only recompute what the current group catalog still calls a halo. Anything
# outside the current runlist belongs to the superseded vintage and must not be
# resurrected -- that is exactly how snap 074 ended up crossed.
usable = lost[in_new]
print(f"\n[usable] {usable.size:,} gids are safe to recompute against the current catalog")
if usable.size != lost.size:
    print(f"[usable] {lost.size - usable.size:,} dropped as stale-vintage gids")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
tmp = OUT + ".tmp"
np.savetxt(tmp, usable, fmt="%d")
os.replace(tmp, OUT)
print(f"\n[write] {OUT}")
print(f"        feed it to pipeline_halo.slurm with GID_FILE={OUT}")
