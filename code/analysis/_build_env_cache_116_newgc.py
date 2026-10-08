#!/usr/bin/env python3
"""One-off: snap116 tertile cache from catalogs_newgc.

The 097/102/106 newgc tertile caches already exist; 116 was left on the
stale production catalog, and its lowest mass bin shows an 18% tertile
excursion that may be an artifact of that catalog's dwarf incompleteness.
Built here so fig22 (env ratio curves) compares like with like across the
whole transient window.
"""
from pathlib import Path

import plot_miralda_environment_density as env

env.CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
env.CATALOG_TAG = "_newgc"
print(f"[catalog] {env.CATALOG_DIR} (tag {env.CATALOG_TAG})", flush=True)

env.compute_snapshot(
    snap=116, radius_cmpc=10.0, grid_size=256, cat_chunk=1_000_000,
    fof_chunk=2_000_000, min_count=50, workers=8, force=False,
)
print("=== done ===", flush=True)
