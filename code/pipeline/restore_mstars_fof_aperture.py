#!/usr/bin/env python3
"""Put M_stars back on the group-catalog (FOF) aperture for 97/116.

recompute_mstars_parttype4.py had been run on these two snapshots and no
others, replacing M_stars with a sum over PartType4 inside Group_R_Crit200.
Checked on the full arrays, that recompute fixed nothing: there were no
zero-valued M_stars to rescue in the first place (the script's stated
motivation does not occur in these catalogs), so its only effect was the
aperture change, which lowers M_stars by 0.04-0.06 dex.

With every other snapshot on the FOF aperture, leaving these two on R200 put
a spurious dip in the M_star-M_halo relation at exactly z = 5.99 and z =
5.00. Restoring them makes the sequence monotonic again.

Nothing is discarded. The R200 values are preserved as
M_stars_r200_recomputed before M_stars is overwritten, so this is reversible
and the aperture can be unified the other way later if wanted.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

NEWGC = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
VARIANTS = ("dtm", "dustfree")
KEEP = "M_stars_r200_recomputed"
ORIG = "M_stars_groupcat_original"


def restore(path: Path, apply: bool) -> None:
    with h5py.File(path, "r+" if apply else "r") as f:
        if ORIG not in f:
            print(f"[skip] {path.name}: no {ORIG}, already on FOF aperture")
            return
        cur = np.asarray(f["M_stars"][:], dtype=np.float64)
        orig = np.asarray(f[ORIG][:], dtype=np.float64)
        both = (cur > 0) & (orig > 0)
        frac = float(np.mean(np.abs(cur[both] / orig[both] - 1.0) > 0.05))
        print(f"[{'apply' if apply else 'plan'}] {path.name}: N={cur.size:,}  "
              f"{frac:.2%} of halos differ >5%  -> M_stars := {ORIG}")
        if not apply:
            return
        if KEEP in f:
            print(f"   {KEEP} already present, not overwriting it")
        else:
            ds = f.create_dataset(KEEP, data=f["M_stars"][:])
            ds.attrs["units"] = f["M_stars"].attrs.get("units", "1e10 Msun/h")
            ds.attrs["description"] = (
                "PartType4 stellar mass within Group_R_Crit200, the value "
                "M_stars held before restore_mstars_fof_aperture.py")
            ds.attrs["source"] = "recompute_mstars_parttype4.py"
        f["M_stars"][:] = f[ORIG][:]
        for k in ("description", "selection", "source"):
            if k in f["M_stars"].attrs:
                del f["M_stars"].attrs[k]
        f["M_stars"].attrs["units"] = f[ORIG].attrs.get("units", "1e10 Msun/h")
        f["M_stars"].attrs["description"] = (
            "Group catalog GroupMassType[:, 4] (FOF-group stellar mass), "
            "restored for aperture consistency with the other snapshots")
        f["M_stars"].attrs["source"] = "restore_mstars_fof_aperture.py"
        chk = np.asarray(f["M_stars"][:], dtype=np.float64)
        # equal_nan: some backfilled halos carry NaN M_stars in the group
        # catalog original, and NaN != NaN would fail a plain array_equal
        # even on a byte-identical copy.
        assert np.array_equal(chk, orig, equal_nan=True), "restore did not take"
        n_nan = int(np.sum(~np.isfinite(chk)))
        print(f"   restored and verified ({n_nan:,} NaN rows carried through)",
              flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--snaps", nargs="+", type=int, default=[97, 116])
    ap.add_argument("--dir", type=Path, default=NEWGC,
                    help="catalog directory; 121/126/136 have no newgc build "
                         "and are restored in the production directory itself")
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    for snap in args.snaps:
        for v in VARIANTS:
            p = args.dir / f"ion_{snap:03d}_{v}.hdf5"
            if not p.exists():
                print(f"[skip] {p.name}: missing")
                continue
            restore(p, args.apply)
    if not args.apply:
        print("\nDRY RUN. Re-run with --apply.")


if __name__ == "__main__":
    main()
