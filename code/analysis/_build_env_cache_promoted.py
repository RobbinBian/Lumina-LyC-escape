#!/usr/bin/env python3
"""Rebuild the tertile caches for snapshots whose production catalog changed
under them via the 2026-08-13 newgc promotion, but which never got a
'_newgc'-tagged cache built (that tag was only used while newgc and
production still disagreed). 24/36/57/74 are now on newgc data by way of
plain production, so the untagged cache built 07-28 (pre-promotion) is
stale and must be forced to rebuild from the current file.
"""
import sys

import plot_miralda_environment_density as env

SNAPS = (24, 36, 57, 74)


def main() -> None:
    for snap in SNAPS:
        print(f"=== snap{snap:03d} ===", flush=True)
        env.compute_snapshot(
            snap=snap, radius_cmpc=10.0, grid_size=256, cat_chunk=1_000_000,
            fof_chunk=2_000_000, min_count=50, workers=8, force=True,
        )
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
