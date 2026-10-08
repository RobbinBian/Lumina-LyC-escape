#!/usr/bin/env python3
"""Tertile caches from catalogs_newgc for whichever snapshots need them.

Generalises the one-off _build_env_cache_116_newgc.py. The newgc campaign
lands snapshots one at a time, so this is re-run as they appear; snap092
arrived 2026-08-12 22:13 and snap111 2026-08-13 00:10, after fig22 had
already been built from their stale production caches.

Usage: _build_env_cache_newgc.py 92 111
"""
import sys
from pathlib import Path

import plot_miralda_environment_density as env

NEWGC = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")


def main() -> None:
    snaps = [int(a) for a in sys.argv[1:]]
    if not snaps:
        raise SystemExit("give snapshot numbers, e.g. 92 111")
    env.CATALOG_DIR = NEWGC
    env.CATALOG_TAG = "_newgc"
    print(f"[catalog] {env.CATALOG_DIR} (tag {env.CATALOG_TAG})", flush=True)
    for snap in snaps:
        cat = NEWGC / f"ion_{snap:03d}_{env.VARIANT}.hdf5"
        if not cat.exists():
            print(f"[skip] snap{snap:03d}: {cat.name} not in newgc yet", flush=True)
            continue
        print(f"=== snap{snap:03d} ===", flush=True)
        env.compute_snapshot(
            snap=snap, radius_cmpc=10.0, grid_size=256, cat_chunk=1_000_000,
            fof_chunk=2_000_000, min_count=50, workers=8, force=False,
        )
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
