#!/usr/bin/env python3
"""Precisely: which successfully-computed (status=ok) halos never reached the catalog?

"In the backfill target list but absent from the catalog" is mostly benign --
those gids were mostly status=skip (no stars / below threshold), which are
*supposed* to stay out. The only real defect is a gid the pipeline computed
successfully (status=ok) that is still missing from a catalog variant.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

CATS = Path("/orcd/pool/008/yuanbian/LyC/catalogs")
DLOG = Path.home() / "project/LyC/tables_backfill/done_logs_pipeline_both"


def ok_gids(snap: int) -> np.ndarray:
    out = []
    for path in glob.glob(f"{DLOG}/done_snap{snap:03d}_*.tsv"):
        with open(path, errors="ignore") as fh:
            next(fh, None)
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2 and parts[1] == "ok":
                    try:
                        out.append(int(parts[0]))
                    except ValueError:
                        pass
    return np.unique(np.asarray(out, dtype=np.int64)) if out else np.empty(0, np.int64)


def main() -> None:
    for snap in (int(a) for a in sys.argv[1:]):
        ok = ok_gids(snap)
        print(f"\nsnap{snap:03d}: done-log status=ok -> {ok.size:,} unique gids", flush=True)
        if ok.size == 0:
            continue
        for variant in ("dtm", "dustfree"):
            cat = CATS / f"ion_{snap:03d}_{variant}.hdf5"
            if not cat.exists():
                print(f"  {variant}: catalog absent", flush=True)
                continue
            with h5py.File(cat, "r") as f:
                gids = np.asarray(f["gid"][:], dtype=np.int64)
            srt = np.sort(gids)
            idx = np.clip(np.searchsorted(srt, ok), 0, srt.size - 1)
            missing = ok[srt[idx] != ok]
            flag = "OK - nothing lost" if missing.size == 0 else "*** COMPUTED BUT NOT IN CATALOG ***"
            print(f"  {variant}: {missing.size:,} of {ok.size:,} computed gids absent  [{flag}]", flush=True)
            if missing.size:
                np.savetxt(f"/home/yuanbian/project/LyC/tables_backfill/relost_snap{snap:03d}_{variant}.txt",
                           missing, fmt="%d")
                print(f"    -> wrote relost_snap{snap:03d}_{variant}.txt; sample {missing[:5].tolist()}", flush=True)


if __name__ == "__main__":
    main()
