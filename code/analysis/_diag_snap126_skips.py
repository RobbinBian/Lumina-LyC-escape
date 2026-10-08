#!/usr/bin/env python3
"""Why did 98.7% of snap126's backfill get skipped, and how many rows could
completing 126/136 actually add?

pipeline_halo.py emits "skip" (not "fail") for a halo with no star inside the
emission sphere R200. Those halos can never produce a catalog row, so if the
skips are of that kind, part of snap126's apparent shortfall is a selection
effect rather than unfinished work.

Group_LenType_Crit200[:, 4] is the star count inside R200, which is exactly the
condition, and it is a cheap lookup in the group catalogue.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from config import get_groupcat_path  # noqa: E402

DONE = Path("/home/yuanbian/project/LyC/tables_backfill/done_logs_pipeline_both")
DELTA = "/home/yuanbian/project/LyC/tables_newgc/delta_snap{}.npy"
RUNLIST = "/home/yuanbian/project/LyC/tables_newgc/runlist_snap{:03d}.npy"


def star_counts(snap, gids):
    with h5py.File(str(get_groupcat_path(snap)), "r") as f:
        ds = f["Group"]["Group_LenType_Crit200"]
        n = ds.shape[0]
        ok = gids < n
        out = np.zeros(gids.size, dtype=np.int64)
        idx = np.argsort(gids[ok])
        sel = np.sort(gids[ok])
        out[np.flatnonzero(ok)[idx]] = ds[:, 4][sel] if sel.size else 0
    return out, ok


for snap in (126, 136):
    print(f"\n================ snap {snap} ================", flush=True)
    # 1. the skipped gids from the July backfill (126 only has these)
    rows = []
    for f in sorted(DONE.glob(f"done_snap{snap}_*.tsv")):
        for line in open(f).read().splitlines()[1:]:
            p = line.split("\t")
            if len(p) >= 2 and p[0].isdigit():
                rows.append((int(p[0]), p[1]))
    if rows:
        g = np.array([r[0] for r in rows]); st = np.array([r[1] for r in rows])
        for want in ("skip", "ok", "fail"):
            m = st == want
            if not m.any():
                continue
            cnt, inrange = star_counts(snap, g[m])
            nostar = np.mean(cnt[inrange] == 0) if inrange.any() else float("nan")
            print(f"  done-log '{want}': {m.sum():>8,}   R200 内无恒星的比例 {100*nostar:6.2f}%", flush=True)

    # 2. the whole outstanding delta: how many could ever yield a row?
    d = np.asarray(np.load(DELTA.format(snap), mmap_mode="r"), dtype=np.int64)
    cnt, inrange = star_counts(snap, d)
    has = int(np.sum(cnt[inrange] >= 1))
    print(f"  delta 共 {d.size:,} 个 gid", flush=True)
    print(f"    R200 内有恒星(可能产出目录行): {has:,}  ({100*has/d.size:.1f}%)", flush=True)
    print(f"    R200 内无恒星(永远不会产出):   {d.size-has:,}  ({100*(d.size-has)/d.size:.1f}%)", flush=True)
