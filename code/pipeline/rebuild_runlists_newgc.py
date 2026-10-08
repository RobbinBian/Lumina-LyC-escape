#!/usr/bin/env python3
"""Rebuild runlists against the CURRENT group catalog.

The production runlists in tables/ were built 2026-05-05 from the group
catalog that has since been replaced (see the archive README).  Every halo
selection, and therefore every COLT run, inherits that vintage.  This rebuilds
them from whatever get_simpath() resolves to today.

Two deliberate differences from select_halos.py:

  * per-snapshot simpath via get_simpath(), not the module-level SIMPATH
    constant.  select_halos.py hardcodes SIMPATH (= SIMPATH_Z_HIGH), which is
    wrong for the z < 5 snapshots (126, 136) that live in a different tree.
  * vectorised, and writes the .npy gid array the pipeline actually loads,
    not just the TSV.

Selection criteria are unchanged: n_stars >= MIN_STARS and n_gas >= MIN_GAS_CELLS.

Output goes to a separate tables directory so the archived old runlists and
done-logs are never touched.  Passing that directory to the pipeline isolates
both the runlist and the done-log skip state, which is what keeps the re-run
from being skipped as already-done.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

import hdf5plugin  # noqa: F401
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MIN_GAS_CELLS, MIN_STARS, TABLES_DIR, get_simpath  # noqa: E402

DEFAULT_OUT = "/home/yuanbian/project/LyC/tables_newgc"


def rebuild(snap: int, outdir: Path, old_dir: Path, write_tsv: bool) -> dict | None:
    simpath = get_simpath(snap)
    path = Path(simpath) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    if not path.exists():
        print(f"[snap {snap:03d}] SKIP: no group catalog at {path}", flush=True)
        return None

    with h5py.File(path, "r") as f:
        if "Group" not in f:
            print(f"[snap {snap:03d}] SKIP: no Group in {path}", flush=True)
            return None
        grp = f["Group"]
        len_type = grp["GroupLenType"][:, [0, 4]]
        n_groups = len_type.shape[0]
        mask = (len_type[:, 1] >= MIN_STARS) & (len_type[:, 0] >= MIN_GAS_CELLS)
        gids = np.nonzero(mask)[0].astype(np.int64)
        first_sub = grp["GroupFirstSub"][:][gids] if "GroupFirstSub" in grp else np.full(gids.size, -1, np.int64)
        n_gas = len_type[gids, 0]
        n_stars = len_type[gids, 1]

    outdir.mkdir(parents=True, exist_ok=True)
    npy_path = outdir / f"runlist_snap{snap:03d}.npy"
    # Write through a file object: np.save() silently appends ".npy" to a path
    # that does not already end in it, which would leave the temp file under a
    # different name than the one being renamed.
    tmp = npy_path.with_name(npy_path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, gids)
    tmp.replace(npy_path)

    if write_tsv:
        tsv_path = outdir / f"runlist_snap{snap:03d}.tsv"
        table = np.column_stack([gids, first_sub, n_stars, n_gas])
        with open(tsv_path.with_suffix(".tsv.tmp"), "w") as fh:
            fh.write("gid\tsubhalo_id\tn_stars\tn_gas\n")
            np.savetxt(fh, table, fmt="%d", delimiter="\t")
        tsv_path.with_suffix(".tsv.tmp").replace(tsv_path)

    # How much does the selection actually change?
    old_path = old_dir / f"runlist_snap{snap:03d}.npy"
    overlap_line = ""
    if old_path.exists():
        old = np.load(old_path)
        common = np.intersect1d(gids, old, assume_unique=False).size
        overlap_line = (
            f"  old={old.size:,} new={gids.size:,} shared={common:,} "
            f"({common / max(old.size, 1):.2%} of old, {common / max(gids.size, 1):.2%} of new) "
            f"dropped={old.size - common:,} added={gids.size - common:,}"
        )

    print(
        f"[snap {snap:03d}] groups={n_groups:,} selected={gids.size:,} -> {npy_path.name}\n{overlap_line}",
        flush=True,
    )
    return {"snap": snap, "n_groups": n_groups, "n_selected": int(gids.size)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snaps", type=str, required=True, help="comma-separated snapshot numbers")
    parser.add_argument("--outdir", type=str, default=DEFAULT_OUT)
    parser.add_argument("--old-dir", type=str, default=TABLES_DIR)
    parser.add_argument("--no-tsv", action="store_true", help="write only the .npy the pipeline loads")
    args = parser.parse_args()

    snaps = [int(s) for s in args.snaps.split(",") if s.strip()]
    outdir, old_dir = Path(args.outdir), Path(args.old_dir)
    print(f"[INFO] criteria: n_stars >= {MIN_STARS}, n_gas >= {MIN_GAS_CELLS}")
    print(f"[INFO] out: {outdir}   compare against: {old_dir}\n")

    for snap in snaps:
        try:
            rebuild(snap, outdir, old_dir, write_tsv=not args.no_tsv)
        except Exception as exc:  # noqa: BLE001 - one bad snapshot must not stop the rest
            print(f"[snap {snap:03d}] ERROR: {type(exc).__name__}: {exc}", flush=True)


if __name__ == "__main__":
    main()
