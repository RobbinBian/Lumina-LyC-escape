#!/usr/bin/env python3
"""Diagnose halos whose M_200 is zero/non-finite in the merged catalogs."""

import sys
from pathlib import Path

import h5py
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

sys.path.insert(0, "/home/yuanbian/project/LyC/code/pipeline")
import config  # noqa: E402

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 121, 126, 136)
CHUNK = 2_000_000


def scan(snap, variant="dtm"):
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    if not path.exists():
        return None
    with h5py.File(path, "r") as h:
        n = h["Ndot_int"].shape[0]
        n_bad = n_bad_emitting = n_emitting = 0
        bad_idx = []
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            m = np.asarray(h["M_200"][s:e], dtype=np.float64)
            nd = np.asarray(h["Ndot_int"][s:e], dtype=np.float64)
            bad = ~(np.isfinite(m) & (m > 0.0))
            emitting = np.isfinite(nd) & (nd > 0.0)
            n_bad += int(bad.sum())
            n_emitting += int(emitting.sum())
            n_bad_emitting += int((bad & emitting).sum())
            if bad.any():
                bad_idx.append(np.nonzero(bad)[0] + s)
    return {
        "snap": snap,
        "n": n,
        "n_bad": n_bad,
        "n_emitting": n_emitting,
        "n_bad_emitting": n_bad_emitting,
        "bad_idx": np.concatenate(bad_idx) if bad_idx else np.array([], dtype=np.int64),
    }


print("=== per-snapshot count of M_200 <= 0 or non-finite (dtm) ===")
print(f"{'snap':>5} {'N_rows':>12} {'N_badM200':>11} {'N_Ndot>0':>12} {'bad & Ndot>0':>13}")
results = {}
for snap in SNAPS:
    r = scan(snap)
    if r is None:
        continue
    results[snap] = r
    print(f"{r['snap']:>5} {r['n']:>12,} {r['n_bad']:>11,} {r['n_emitting']:>12,} {r['n_bad_emitting']:>13,}")

target = 74
r = results.get(target)
if r is None or r["bad_idx"].size == 0:
    raise SystemExit("no bad rows to inspect")

idx = r["bad_idx"]
print(f"\n=== snap {target}: {idx.size:,} rows with bad M_200 ===")

FIELDS = ("gid", "M_200", "R_200", "M_gas", "M_stars", "SFR_200", "subhalo_id", "Ndot_int", "f_esc", "f_HI", "f_abs")
with h5py.File(CATALOG_DIR / f"ion_{target:03d}_dtm.hdf5", "r") as h:
    n_rows = h["Ndot_int"].shape[0]
    sel = {}
    for name in FIELDS:
        if name not in h:
            continue
        sel[name] = np.asarray(h[name][:][idx])
    have_outside = "outside_only" in h
    if have_outside:
        obj = h["outside_only"]
        print(f"outside_only is a {type(obj).__name__}")
    n_total_cat = n_rows

for name, v in sel.items():
    if name in ("gid", "subhalo_id"):
        print(f"  {name:>12}: min={v.min()} max={v.max()} n_unique={np.unique(v).size} n_negative={(v < 0).sum()}")
    else:
        finite = np.isfinite(v)
        print(
            f"  {name:>12}: n_zero={(v == 0).sum():,} n_nan={(~finite).sum():,} "
            f"min={np.nanmin(v):.6g} max={np.nanmax(v):.6g}"
        )

all_zero = np.ones(idx.size, dtype=bool)
for name in ("M_200", "R_200", "M_gas", "M_stars", "SFR_200"):
    if name in sel:
        all_zero &= sel[name] == 0
print(f"\n  rows where ALL of M_200/R_200/M_gas/M_stars/SFR_200 are exactly 0: {all_zero.sum():,} / {idx.size:,}")
if "subhalo_id" in sel:
    print(f"  rows with subhalo_id == -1: {(sel['subhalo_id'] == -1).sum():,} / {idx.size:,}")

# gid structure
gid = sel["gid"]
print(f"\n  gid range of bad rows: [{gid.min():,}, {gid.max():,}]")
print(f"  row-index range of bad rows: [{idx.min():,}, {idx.max():,}] out of {n_total_cat:,}")
print(f"  bad rows are the LAST {int((idx >= n_total_cat - idx.size).sum()):,} rows of the file")
print(f"  gid contiguous? {'yes' if np.array_equal(np.sort(gid), np.arange(gid.min(), gid.min() + gid.size)) else 'no'}")

# Cross-check against the group catalog
simpath = config.get_simpath(target)
gc_path = Path(simpath) / f"fof_subhalo_tab_{target:03d}.hdf5"
print(f"\n=== group catalog {gc_path} ===")
with h5py.File(gc_path, "r") as f:
    grp = f["Group"]
    n_groups = grp["GroupLenType"].shape[0]
    print(f"  N_groups = {n_groups:,}")
    print(f"  bad gids >= N_groups: {(gid >= n_groups).sum():,} / {gid.size:,}")
    inrange = gid[gid < n_groups]
    if inrange.size:
        order = np.argsort(inrange)
        srt = inrange[order]
        m200_gc = grp["Group_M_Crit200"][:][srt]
        mstar_gc = grp["GroupMassType"][:, 4][srt]
        nstar_gc = grp["GroupLenType"][:, 4][srt]
        print(f"  for in-range bad gids: Group_M_Crit200 == 0 for {(m200_gc == 0).sum():,} / {srt.size:,}")
        print(f"    GroupMassType[:,4] (stars) > 0 for {(mstar_gc > 0).sum():,}")
        print(f"    GroupLenType[:,4] (n star particles) > 0 for {(nstar_gc > 0).sum():,}, median={np.median(nstar_gc):.0f}")
    # global stats
    m200_all = grp["Group_M_Crit200"][:]
    nstar_all = grp["GroupLenType"][:, 4]
    print(f"  groups with Group_M_Crit200 == 0: {(m200_all == 0).sum():,} / {n_groups:,}")
    print(f"    of which with >=1 star particle: {int(((m200_all == 0) & (nstar_all > 0)).sum()):,}")

# Compare with a control snapshot's group catalog
for control in (80, 92):
    cpath = Path(config.get_simpath(control)) / f"fof_subhalo_tab_{control:03d}.hdf5"
    if not cpath.exists():
        continue
    with h5py.File(cpath, "r") as f:
        grp = f["Group"]
        m200_all = grp["Group_M_Crit200"][:]
        nstar_all = grp["GroupLenType"][:, 4]
        n_groups = m200_all.size
        print(
            f"\n  [control snap {control}] {cpath.parent.name}: N_groups={n_groups:,} "
            f"M_Crit200==0: {(m200_all == 0).sum():,}  with stars: {int(((m200_all == 0) & (nstar_all > 0)).sum()):,}"
        )

# dustfree cross-check
df = CATALOG_DIR / f"ion_{target:03d}_dustfree.hdf5"
if df.exists():
    with h5py.File(df, "r") as h:
        gid_df = np.asarray(h["gid"][:])
        m200_df = np.asarray(h["M_200"][:])
    common = np.isin(gid_df, gid)
    print(f"\n=== dustfree ion_{target:03d} ===")
    print(f"  rows: {gid_df.size:,}; bad-gid rows present: {common.sum():,}")
    if common.any():
        print(f"  their M_200 == 0 in dustfree too: {(m200_df[common] == 0).sum():,} / {common.sum():,}")
