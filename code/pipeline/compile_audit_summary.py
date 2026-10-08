#!/usr/bin/env python3
"""Compile the final completeness audit table across all 15 catalog snapshots.

Combines:
  - Done-log ground truth (exact, not sampled) for 111/116/121
  - Two-stage sampled audit (audit_missing_halos.py) for the rest
  - Known dead-tree exclusions for 48/80 (no reliable group catalog source)

Usage: python compile_audit_summary.py
"""
import h5py
import numpy as np
from pathlib import Path

TABLES_DIR = Path("/home/yuanbian/project/LyC/tables")
CATALOGS_DIR = Path("/orcd/pool/008/yuanbian/LyC/catalogs")

DONE_LOG_GROUND_TRUTH = {
    111: dict(runlist=38_836_138, missing=10_009_382, true_gap=148),
    116: dict(runlist=38_371_157, missing=7_790_236, true_gap=17_759),
    121: dict(runlist=37_684_169, missing=7_072_392, true_gap=551_430),
}
DEAD_TREE_SNAPS = {48, 80}

ALL_SNAPS = [24, 36, 48, 57, 74, 80, 86, 92, 97, 111, 116, 121, 126, 136]


def get_z(snap: int) -> float:
    try:
        with h5py.File(CATALOGS_DIR / f"ion_{snap:03d}_dtm.hdf5", "r") as f:
            return float(f.attrs["Redshift"])
    except Exception:
        return float("nan")


def main() -> None:
    rows = []
    for snap in ALL_SNAPS:
        z = get_z(snap)
        if snap in DEAD_TREE_SNAPS:
            rows.append((snap, z, None, None, None, "dead-tree (no group catalog source)"))
            continue
        if snap in DONE_LOG_GROUND_TRUTH:
            d = DONE_LOG_GROUND_TRUTH[snap]
            pct = 100 * d["true_gap"] / d["runlist"]
            rows.append((snap, z, d["runlist"], d["missing"], d["true_gap"], f"{pct:.4f}% (done-log exact)"))
            continue
        npz_path = TABLES_DIR / f"audit_missing_snap{snap:03d}.npz"
        if not npz_path.exists():
            rows.append((snap, z, None, None, None, "NOT YET AUDITED"))
            continue
        d = np.load(npz_path)
        runlist = int(d["n_runlist"])
        missing = int(d["n_missing"])
        est = int(d["est_true_gap"])
        pct = 100 * est / runlist
        rows.append((snap, z, runlist, missing, est, f"{pct:.4f}% (sampled estimate)"))

    print(f"{'snap':>5} {'z':>6} {'runlist':>12} {'missing':>12} {'true_gap':>10}  note")
    print("-" * 80)
    total_runlist = 0
    total_gap = 0
    for snap, z, runlist, missing, gap, note in rows:
        if runlist is None:
            print(f"{snap:>5} {z:>6.2f} {'--':>12} {'--':>12} {'--':>10}  {note}")
            continue
        total_runlist += runlist
        total_gap += gap
        print(f"{snap:>5} {z:>6.2f} {runlist:>12,} {missing:>12,} {gap:>10,}  {note}")
    print("-" * 80)
    print(f"TOTAL (13 auditable snaps): true gap = {total_gap:,} / {total_runlist:,} runlist "
          f"({100*total_gap/total_runlist:.4f}%)")


if __name__ == "__main__":
    main()
