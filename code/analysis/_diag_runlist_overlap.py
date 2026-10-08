#!/usr/bin/env python3
"""Do the old tables/ runlists and the tables_newgc/ runlists hold the same gids?

Row counts match to a few parts in 10^6, but gid is an index into the group
catalogue, so equal counts prove nothing. plot_fig5_fig6_catalog_style.py loads
a runlist and then reads Group_M_Crit200 at those gids from the CURRENT group
catalogue, so an old-vintage runlist silently pairs old gids with new masses and
the completeness curve is wrong.
"""
from __future__ import annotations

import numpy as np

OLD = "/orcd/pool/008/yuanbian/LyC/tables/runlist_snap{:03d}.npy"
NEW = "/home/yuanbian/project/LyC/tables_newgc/runlist_snap{:03d}.npy"
SNAPS = (24, 36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)

print(f"{'snap':>5} {'old':>12} {'newgc':>12} {'shared':>12} {'overlap':>8}  verdict", flush=True)
for s in SNAPS:
    a = np.asarray(np.load(OLD.format(s), mmap_mode="r"), dtype=np.int64)
    b = np.asarray(np.load(NEW.format(s), mmap_mode="r"), dtype=np.int64)
    shared = np.intersect1d(a, b, assume_unique=False).size
    frac = shared / max(b.size, 1)
    print(f"{s:>5} {a.size:>12,} {b.size:>12,} {shared:>12,} {frac:>7.2%}  "
          f"{'identical' if frac > 0.9999 else 'DIFFERENT'}", flush=True)
