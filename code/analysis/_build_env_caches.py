#!/usr/bin/env python3
"""Rebuild every environment-figure cache under the dust-free variant.

Builds caches only (never calls plot(), so it cannot clobber the production
figure).  All 11 snapshots that have both a dust-free catalog and a surviving
FoF tab; snap 80's tertile cache is included because its FoF tab is needed
here -- it is NOT (its FoF tab is gone with the vanished
500cMpc_new_subfind_above_z_4p75 tree), so snap 80 is omitted and its stale
dtm-era cache must not be reused.  The z=6.99 column therefore drops out of
the dust-free figure entirely rather than silently mixing variants.
"""
from plot_miralda_environment_density import VARIANT, compute_snapshot

SNAPS = (24, 36, 57, 74, 92, 97, 111, 116, 121, 126)
COMMON = dict(
    radius_cmpc=10.0, grid_size=256, cat_chunk=1_000_000,
    fof_chunk=2_000_000, min_count=50, workers=8, force=False,
)

print(f"variant = {VARIANT}", flush=True)
for snap in SNAPS:
    print(f"=== snap{snap:03d} ===", flush=True)
    compute_snapshot(snap=snap, **COMMON)
print("=== all caches built ===", flush=True)
