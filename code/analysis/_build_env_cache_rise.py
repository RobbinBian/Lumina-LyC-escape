#!/usr/bin/env python3
"""Fill the gaps in the rise-into-z=6.29 sequence.

036 (z=11.93, null) and 057 (z=8.90, mild ~1.04) already have tertile
caches, as do 074 (z=7.46, ~1.16), 092 (z=6.29, ~1.45) and 097 (z=5.99,
~1.41). 048 (z=10.01) and 080 (z=6.99) never got one built at all, leaving
a gap on either side of where the rise turns from mild to steep. 086
(z=6.63) already has a newgc-tagged cache from earlier in the session.

Both 048 and 080's production catalogs are the newgc-promoted ones already
(2026-08-13), so the default CATALOG_DIR is correct as-is.
"""
import plot_miralda_environment_density as env

SNAPS = (48, 80)


def main() -> None:
    for snap in SNAPS:
        print(f"=== snap{snap:03d} ===", flush=True)
        env.compute_snapshot(
            snap=snap, radius_cmpc=10.0, grid_size=256, cat_chunk=1_000_000,
            fof_chunk=2_000_000, min_count=50, workers=8, force=False,
        )
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
