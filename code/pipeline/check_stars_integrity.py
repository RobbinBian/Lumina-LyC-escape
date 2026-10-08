#!/usr/bin/env python3
"""Fast integrity check for a catalog's stars/ group.

The stars/ group is a CSR-style store: block i holds every star of halo
stars/gid[i], and block order is the pipeline's processing order, so
stars/gid is a PERMUTATION of the main gid column, never a copy of it.
Two separate merge scripts encoded the opposite assumption and one of them
scrambled seven snapshots, so the invariant gets its own checker.

Structural checks (cheap, always run):
  * one block per halo, offsets monotonic and covering the flat arrays
  * stars/gid is a permutation of gid: no duplicate, no unknown label
  * per-star datasets all share the flat length

Physical check (--physical): r(log M_stars, log n_star) over haloes with
stars. Correct catalogs sit at >= 0.92; the scrambled ones fell to 0.0-0.6,
which is what exposed the bug in the first place.

Usage:
  python check_stars_integrity.py --snap 86 --variant dustfree --physical
  python check_stars_integrity.py --all --physical
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

CATALOG_DIR = Path(os.environ.get("LYC_CATALOG_DIR",
                                 "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"))
ALL_SNAPS = (24, 36, 48, 57, 66, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)


def check(path: Path, physical: bool) -> bool:
    if not path.exists():
        print(f"{path.name:28s} MISSING")
        return False
    with h5py.File(path, "r") as f:
        if "stars" not in f:
            print(f"{path.name:28s} no stars group")
            return True
        gid = np.asarray(f["gid"], dtype=np.int64)
        s = f["stars"]
        sg = np.asarray(s["gid"], dtype=np.int64)
        off = np.asarray(s["offset"], dtype=np.int64)
        n = gid.size
        problems = []

        if sg.size != n:
            problems.append(f"stars/gid len {sg.size:,} != gid len {n:,}")
        if off.size != sg.size + 1:
            problems.append(f"offset len {off.size:,} != blocks+1")
        if off.size and (off[0] != 0 or np.any(np.diff(off) < 0)):
            problems.append("offset not monotonic from 0")
        if sg.size == n and not np.array_equal(np.sort(sg), gid):
            dup = sg.size - np.unique(sg).size
            problems.append(f"stars/gid not a permutation of gid (dup={dup:,})")

        n_star = int(off[-1])
        for k in s.keys():
            if k in ("gid", "offset"):
                continue
            L = s[k].shape[0]
            if L not in (n_star, sg.size):
                problems.append(f"{k} len {L:,} is neither {n_star:,} nor blocks")

        tag = ""
        if physical and "M_stars" in f and n_star:
            cnt = np.diff(off)
            live = cnt > 0
            ms = np.asarray(f["M_stars"], dtype=np.float64)
            # map block -> its halo's M_stars via the labels themselves
            pos = np.searchsorted(gid, sg[live])
            m = ms[pos]
            ok = (m > 0) & (cnt[live] > 0)
            if ok.sum() > 100:
                r = float(np.corrcoef(np.log10(m[ok]),
                                      np.log10(cnt[live][ok]))[0, 1])
                tag = f"  r(logM*,log n*)={r:+.3f}"
                # Reported, never used as a pass/fail gate. r falls off
                # monotonically toward high redshift purely because haloes
                # there hold a handful of stars and log n* is coarsely
                # quantised: healthy catalogs run +0.716 at snap024 up to
                # +0.963 at snap121. A single threshold flunked snap024/036,
                # both of which the exhaustive per-star test then cleared
                # (verify_stars_exhaustive.py, job 21145984). Use that test
                # for verdicts; this number is only a smell check, and a
                # value far below its neighbours is worth a look.
                if r < 0.30:
                    problems.append(
                        f"r={r:+.3f} far below any healthy epoch; "
                        "confirm with verify_stars_exhaustive.py")

        by = (s.attrs.get("gid_relabelled_by", b"").decode()
              if "gid_relabelled_by" in s.attrs else "")
        prov = f"  [{by}]" if by else ""
        if problems:
            print(f"{path.name:28s} FAIL{tag}{prov}")
            for p in problems:
                print(f"    - {p}")
            return False
        print(f"{path.name:28s} ok   {sg.size:,} blocks, {n_star:,} stars{tag}{prov}")
        return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int)
    ap.add_argument("--variant", default="both",
                    choices=("dtm", "dustfree", "both"))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--physical", action="store_true")
    a = ap.parse_args()
    snaps = ALL_SNAPS if a.all else ([a.snap] if a.snap else [])
    if not snaps:
        ap.error("give --snap or --all")
    variants = ("dtm", "dustfree") if a.variant == "both" else (a.variant,)
    bad = 0
    for sn in snaps:
        for v in variants:
            if not check(CATALOG_DIR / f"ion_{sn:03d}_{v}.hdf5", a.physical):
                bad += 1
    print(f"\n{bad} file(s) failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
