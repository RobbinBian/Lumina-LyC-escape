#!/usr/bin/env python3
"""Validate the particle-ID relabelling against the surviving partial files.

The partials are written one task at a time, straight out of the pipeline,
and never passed through the merge that scrambled stars/. So each partial's
own (gid, star particle_ids) pairing is ground truth that is fully
independent of both the merged catalog and the Ndot fingerprint.

Two tests:
  MAP  the snapshot-derived ID -> gid map must reproduce the partial's own
       label for each sampled halo. This tests the map alone.
  END  the repaired block that claims gid G must hold exactly the star ID set
       the partial recorded for halo G. This tests the whole repair.

Usage:
  python validate_stars_repair.py --snap 86 --variant dustfree \
      --owner /path/owner86df.npz --n-partials 40
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_stars_gid_by_pid import CATALOG_DIR, map_ids_to_gid  # noqa: E402


def sample_partials(snap, variant, n_files, per_file, rng):
    d = CATALOG_DIR / f"partial_snap{snap:03d}_{variant}"
    files = sorted(glob.glob(str(d / "partial_*.hdf5")))
    if not files:
        raise SystemExit(f"no partials under {d}")
    pick = rng.choice(len(files), size=min(n_files, len(files)), replace=False)
    gids, probe, truth_ids = [], [], {}
    for fi in sorted(pick):
        with h5py.File(files[fi], "r") as f:
            if "stars" not in f:
                continue
            sg = np.asarray(f["stars/gid"], dtype=np.int64)
            off = np.asarray(f["stars/offset"], dtype=np.int64)
            cnt = np.diff(off)
            live = np.flatnonzero(cnt > 0)
            if live.size == 0:
                continue
            take = rng.choice(live, size=min(per_file, live.size), replace=False)
            ids = f["stars/particle_ids"]
            for b in np.sort(take):
                a, c = int(off[b]), int(off[b + 1])
                blk = np.asarray(ids[a:c], dtype=np.int64)
                g = int(sg[b])
                gids.append(g)
                probe.append(blk[0])
                truth_ids[g] = np.sort(blk)
    return (np.asarray(gids, dtype=np.int64),
            np.asarray(probe, dtype=np.int64), truth_ids, len(files))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snap", type=int, required=True)
    ap.add_argument("--variant", default="dustfree")
    ap.add_argument("--owner", default=None, help="owner .npz from --dump-owner")
    ap.add_argument("--n-partials", type=int, default=40)
    ap.add_argument("--per-file", type=int, default=25)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    gids, probe, truth, n_files = sample_partials(
        a.snap, a.variant, a.n_partials, a.per_file, rng)
    print(f"snap{a.snap:03d} {a.variant}: {n_files:,} partials on disk, "
          f"sampled {gids.size:,} haloes", flush=True)

    # --- MAP test -------------------------------------------------------
    got = map_ids_to_gid(a.snap, probe)
    ok = got == gids
    miss = got < 0
    print(f"  MAP  agree {ok.sum():,}/{gids.size:,} "
          f"({100.0 * ok.mean():.3f}%)  unmapped={int(miss.sum()):,}")
    if not ok.all():
        bad = np.flatnonzero(~ok)[:5]
        for i in bad:
            print(f"       partial says gid={gids[i]}, map says {got[i]}")

    # --- END test -------------------------------------------------------
    if not a.owner:
        print("  END  skipped (no --owner)")
        return 0 if ok.all() else 1
    z = np.load(a.owner)
    owner = z["owner"]
    where = np.full(int(owner.max()) + 2, -1, dtype=np.int64)
    asg = owner >= 0
    where[owner[asg]] = np.flatnonzero(asg)

    path = CATALOG_DIR / f"ion_{a.snap:03d}_{a.variant}.hdf5"
    n_same = n_checked = n_nofit = 0
    with h5py.File(path, "r") as f:
        off = np.asarray(f["stars/offset"], dtype=np.int64)
        ids = f["stars/particle_ids"]
        for g in sorted(truth):
            if g >= where.size or where[g] < 0:
                n_nofit += 1
                continue
            b = int(where[g])
            blk = np.sort(np.asarray(ids[off[b]:off[b + 1]], dtype=np.int64))
            n_checked += 1
            t = truth[g]
            if blk.size == t.size and np.array_equal(blk, t):
                n_same += 1
    print(f"  END  identical star sets {n_same:,}/{n_checked:,} "
          f"({100.0 * n_same / max(n_checked, 1):.3f}%)  "
          f"no-block={n_nofit:,}")
    return 0 if (ok.all() and n_same == n_checked) else 1


if __name__ == "__main__":
    sys.exit(main())
