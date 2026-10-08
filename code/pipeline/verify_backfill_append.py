"""Verify append_backfill_partials.py output against original + partials.

Usage: verify_append.py <merged.hdf5> <original_backup.hdf5> <partials_dir> <backfill_gids.txt>
"""
import glob
import sys

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

merged_path, orig_path, pdir, gidfile = sys.argv[1:5]
rng = np.random.default_rng(42)
fails = []


def check(name, cond):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}")
    if not cond:
        fails.append(name)


with h5py.File(orig_path, "r") as f:
    old_gid = np.asarray(f["gid"], dtype=np.int64)
    old_scalar_keys = [k for k in f.keys()
                      if isinstance(f[k], h5py.Dataset)
                      and f[k].shape[:1] == (len(old_gid),)]
    old_sample_idx = rng.choice(len(old_gid), 500, replace=False)
    old_sample = {k: np.asarray(f[k])[old_sample_idx] for k in old_scalar_keys}
    old_stars_off = np.asarray(f["stars/offset"]) if "stars" in f else None
    if old_stars_off is not None:
        old_star_keys = [k for k in f["stars"].keys() if k not in ("gid", "offset")]
        old_star_flat = {k: np.asarray(f["stars"][k]) for k in old_star_keys}
    old_massive_gid = (np.asarray(f["massive_gid"], dtype=np.int64)
                      if "massive_gid" in f else np.array([], dtype=np.int64))

# collect partial data for sampled new gids
pfiles = sorted(glob.glob(f"{pdir}/partial_*.hdf5"))
partial_rows = {}
for fn in pfiles:
    with h5py.File(fn, "r") as f:
        gids = np.asarray(f["gid"], dtype=np.int64)
        fesc = np.asarray(f["f_esc"])
        ndot = np.asarray(f["Ndot_int"])
        for i, g in enumerate(gids):
            g = int(g)
            if g not in partial_rows:
                partial_rows[g] = (fesc[i], ndot[i])

backfill = set(np.loadtxt(gidfile, dtype=np.int64).tolist())
old_set = set(old_gid.tolist())
expect_new = np.array(sorted(g for g in partial_rows if g not in old_set),
                      dtype=np.int64)

with h5py.File(merged_path, "r") as f:
    gid = np.asarray(f["gid"], dtype=np.int64)
    print(f"merged rows: {len(gid):,} (old {len(old_gid):,} + expect_new {len(expect_new):,})")
    check("gid strictly increasing (sorted, unique)", bool(np.all(np.diff(gid) > 0)))
    check("row count = old + new", len(gid) == len(old_gid) + len(expect_new))
    new_mask = ~np.isin(gid, old_gid)
    check("new gid set matches partials-minus-old",
          np.array_equal(np.sort(gid[new_mask]), expect_new))
    check("all new gids in backfill list",
          all(int(g) in backfill for g in gid[new_mask]))

    # old rows preserved bit-for-bit (sampled)
    pos = np.searchsorted(gid, old_gid[old_sample_idx])
    ok_all = True
    for k in old_scalar_keys:
        if k == "gid":
            continue
        merged_vals = np.asarray(f[k])[pos]
        o = old_sample[k]
        if merged_vals.dtype.kind == "f":
            same = np.array_equal(merged_vals, o, equal_nan=True)
        else:
            same = np.array_equal(merged_vals, o)
        if not same:
            print(f"    mismatch in {k}")
            ok_all = False
    check("500 sampled old rows preserved across all scalar datasets", ok_all)

    # new rows match partial values (sampled)
    samp = rng.choice(expect_new, min(500, len(expect_new)), replace=False)
    pos = np.searchsorted(gid, samp)
    fesc_m = np.asarray(f["f_esc"])[pos]
    ndot_m = np.asarray(f["Ndot_int"])[pos]
    ok = all(np.isclose(fesc_m[i], partial_rows[int(g)][0], rtol=0, atol=0, equal_nan=True)
             and np.isclose(ndot_m[i], partial_rows[int(g)][1], rtol=0, atol=0, equal_nan=True)
             for i, g in enumerate(samp))
    check("500 sampled new rows match partial f_esc/Ndot_int exactly", ok)

    # corr layer NaN on new rows
    if "Ndot_esc_corr" in f:
        corr = np.asarray(f["Ndot_esc_corr"])[pos]
        check("corr layer is NaN on new rows", bool(np.all(np.isnan(corr))))

    # stars group integrity
    if "stars" in f:
        soff = np.asarray(f["stars/offset"], dtype=np.int64)
        check("stars offset length = N+1", len(soff) == len(gid) + 1)
        check("stars offsets monotone nondecreasing", bool(np.all(np.diff(soff) >= 0)))
        k0 = old_star_keys[0]
        flat = np.asarray(f["stars"][k0])
        check("stars flat length = offset[-1]", len(flat) == soff[-1])
        # sampled old halos keep identical star blocks
        ok = True
        for oi in old_sample_idx[:100]:
            g = old_gid[oi]
            mi = int(np.searchsorted(gid, g))
            a = old_star_flat[k0][old_stars_off[oi]:old_stars_off[oi + 1]]
            b = flat[soff[mi]:soff[mi + 1]]
            if not np.array_equal(a, b):
                print(f"    star block mismatch gid={g}")
                ok = False
        check("100 sampled old halos keep identical star blocks", ok)

    # massive block integrity
    if "massive_gid" in f:
        mg = np.asarray(f["massive_gid"], dtype=np.int64)
        check("massive_gid sorted", bool(np.all(np.diff(mg) > 0)))
        check("massive_gid superset of original", np.isin(old_massive_gid, mg).all())
        check("massive rows align with map dataset",
              f["map"].shape[0] == len(mg) if "map" in f else True)

print()
if fails:
    print(f"RESULT: {len(fails)} FAILURES: {fails}")
    sys.exit(1)
print("RESULT: ALL CHECKS PASSED")
