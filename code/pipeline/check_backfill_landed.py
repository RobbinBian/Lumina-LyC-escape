#!/usr/bin/env python3
"""Did the isolated backfill campaign's halos actually LAND in the catalogs?

The campaign computed halos listed in tables_backfill/backfill_gids_snapNNN.txt,
then an append->mstars->corr chain was supposed to merge them into
ion_NNN_{dtm,dustfree}.hdf5. Several of those chain jobs FAILED (and their logs
have since been purged), and snap126 has a .pre_backfill_bak for dtm but not
dustfree -- so "the campaign finished computing" does NOT prove "the halos are
in the catalog". This checks the only thing that matters: are those gids
present in the merged catalogs, per variant.
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

CATS = Path("/orcd/pool/008/yuanbian/LyC/catalogs")
TDIR = Path.home() / "project/LyC/tables_backfill"


def main() -> None:
    snaps = [int(a) for a in sys.argv[1:]]
    for snap in snaps:
        gid_path = TDIR / f"backfill_gids_snap{snap:03d}.txt"
        print(f"\n{'=' * 66}\nsnap{snap:03d}\n{'=' * 66}", flush=True)
        if not gid_path.exists():
            print("  no backfill gid list (not part of the isolated campaign)", flush=True)
            continue
        want = np.unique(np.loadtxt(gid_path, dtype=np.int64))
        print(f"  backfill target: {want.size:,} gids", flush=True)

        for variant in ("dtm", "dustfree"):
            cat = CATS / f"ion_{snap:03d}_{variant}.hdf5"
            bak = CATS / f"ion_{snap:03d}_{variant}.hdf5.pre_backfill_bak"
            if not cat.exists():
                print(f"  {variant}: catalog absent -> backfill NOT landed", flush=True)
                continue
            with h5py.File(cat, "r") as f:
                gids = np.asarray(f["gid"][:], dtype=np.int64)
            n_rows = gids.size
            srt = np.sort(gids)
            idx = np.clip(np.searchsorted(srt, want), 0, srt.size - 1)
            present = srt[idx] == want
            n_in = int(present.sum())
            n_missing = int(want.size - n_in)
            dups = int(n_rows - np.unique(gids).size)

            bak_rows = None
            if bak.exists():
                try:
                    with h5py.File(bak, "r") as f:
                        bak_rows = int(f["gid"].shape[0])
                except Exception:
                    bak_rows = -1
            grew = "" if bak_rows is None else f"  (backup had {bak_rows:,}, grew by {n_rows - bak_rows:+,})"
            flag = "OK" if n_missing == 0 else "*** MISSING ***"
            print(
                f"  {variant}: rows={n_rows:,}  backfill_in_catalog={n_in:,}/{want.size:,}  "
                f"missing={n_missing:,}  dup_rows={dups:,}  [{flag}]{grew}",
                flush=True,
            )
            if n_missing:
                print(f"    sample missing: {want[~present][:5].tolist()}", flush=True)


if __name__ == "__main__":
    main()
