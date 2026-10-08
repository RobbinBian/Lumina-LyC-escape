#!/usr/bin/env python3
"""Append one snapshot's row to the muv_xiion cache instead of rebuilding it.

build_cache() in plot_muv_xiion_observational_axis.py rebuilds every snapshot
whenever the requested snapshot list changes, which for a one-snapshot
addition means re-reading ~350 GB of ion catalogs for no reason. Every
per-snapshot key in the cache is a plain stacked row and accumulate_snapshot()
is independent per snapshot, so splicing is exactly equivalent.

Written 2026-08-19 to add snap 121 (z=4.75) after _diag_muv_ion_join.py
cleared its gid join. Kept general in case the next snapshot lands the same
way.

  python _extend_muv_cache_snap.py 121
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

import plot_muv_xiion_observational_axis as M

PER_SNAP_KEYS = (
    "redshift", "volume_cMpc3", "top_valid_muv_rows", "outside_valid_muv_rows",
    "count", "sum_fesc", "sum_lnu", "sum_int", "sum_esc", "sum_bpass",
    "fesc_muv", "log_xiion", "log_xiion_bpass", "log_dndot_esc",
    "log_dndot_int", "log_simmonds2024_xiion", "delta_log_xiion_simmonds2024",
)


def main() -> None:
    snap = int(sys.argv[1])
    path = M.cache_path()
    with np.load(path, allow_pickle=False) as data:
        payload = {k: data[k] for k in data.files}
    snaps = [int(s) for s in payload["snaps"]]
    if snap in snaps:
        print(f"[skip] snap {snap} already in {path}")
        return
    if int(payload["cache_version"]) != M.CACHE_VERSION:
        raise SystemExit(f"cache version {int(payload['cache_version'])} != "
                         f"{M.CACHE_VERSION}; do a full rebuild instead")

    row = M.accumulate_snapshot(snap, 4_000_000)

    # Snapshot-ascending order, matching what auto-discovery hands build_cache.
    pos = int(np.searchsorted(np.asarray(snaps), snap))
    for key in PER_SNAP_KEYS:
        payload[key] = np.insert(payload[key], pos, np.asarray(row[key]), axis=0)
    payload["snaps"] = np.insert(payload["snaps"], pos, np.int32(snap))
    payload["available_muv_snaps"] = np.asarray(M.discover_muv_snaps(), dtype=np.int32)
    payload["available_lyc_dtm_snaps"] = np.asarray(M.discover_lyc_dtm_snaps(), dtype=np.int32)

    shutil.copy2(path, path.with_suffix(".npz.bak"))
    np.savez_compressed(path, **payload)
    print(f"[write] {path}  snaps -> {[int(s) for s in payload['snaps']]}", flush=True)
    print(f"[backup] {path.with_suffix('.npz.bak')}", flush=True)


if __name__ == "__main__":
    main()
