#!/usr/bin/env python3
"""
Step 1: Select halos for escape fraction calculation

Criteria (coarse filter based on FoF group catalog):
- At least MIN_STARS star particles in FoF group (GroupLenType[:,4])
- At least MIN_GAS_CELLS gas cells in FoF group (GroupLenType[:,0])

Note: this is a fast pre-filter. Step2 does the precise R_200 sphere cut.

Output:
- tables/runlist_snap{XXX}.tsv: list of (gid, subhalo_id, n_stars, n_gas) for each snapshot
"""

import os
import sys
import glob
import argparse
import numpy as np
import hdf5plugin  # noqa: F401 — register compression filters (LZ4/Blosc) before any HDF5 reads
import h5py

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from pipeline.config import (
        SIMPATH, TABLES_DIR, MIN_STARS, MIN_GAS_CELLS,
        SNAP_MIN, SNAP_MAX
    )
except ImportError:
    from config import (
        SIMPATH, TABLES_DIR, MIN_STARS, MIN_GAS_CELLS,
        SNAP_MIN, SNAP_MAX
    )


def find_groupcat_files(simpath: str, snap: int):
    files = glob.glob(os.path.join(simpath, f"fof_subhalo_tab_{snap:03d}.hdf5"))
    if not files:
        raise FileNotFoundError(f"No group catalog found for snap={snap} in {simpath}")
    return files


def select_halos_for_snapshot(simpath: str, snap: int, verbose: bool = True):
    
    """
    Select all halos meeting the selection criteria for a snapshot.

    Returns:
        List of dicts: [{gid, subhalo_id, n_stars, n_gas}, ...]
    """
    
    fpath = find_groupcat_files(simpath, snap)[0]
    results = []

    with h5py.File(fpath, "r") as f:
        if "Group" not in f:
            return results

        grp = f["Group"]
        len_type = grp["GroupLenType"][:]
        n_gas_arr = len_type[:, 0]
        n_stars_arr = len_type[:, 4]

        # GroupFirstSub: index of central subhalo for each group
        # -1 if no subhalos
        if "GroupFirstSub" in grp:
            first_sub = grp["GroupFirstSub"][:]
        else:
            first_sub = np.full(len_type.shape[0], -1, dtype=np.int64)

        mask = (n_stars_arr >= MIN_STARS) & (n_gas_arr >= MIN_GAS_CELLS)

        for i in np.where(mask)[0]:
            results.append({
                "gid": int(i),
                "subhalo_id": int(first_sub[i]),
                "n_stars": int(n_stars_arr[i]),
                "n_gas": int(n_gas_arr[i]),
            })

    if verbose:
        print(f"[snap {snap:03d}] Total groups: {len_type.shape[0]}, Selected: {len(results)}")

    return results


def write_runlist(results, snap: int, outdir: str):
    """Write runlist TSV file."""
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f"runlist_snap{snap:03d}.tsv")

    with open(outpath, "w") as f:
        f.write("gid\tsubhalo_id\tn_stars\tn_gas\n")
        for r in results:
            f.write(f"{r['gid']}\t{r['subhalo_id']}\t{r['n_stars']}\t{r['n_gas']}\n")

    return outpath


def main():
    parser = argparse.ArgumentParser(description="Select halos for escape fraction calculation")
    parser.add_argument("--snap", type=int, default=None,
                        help="Process single snapshot (default: all in range)")
    parser.add_argument("--snap-min", type=int, default=SNAP_MIN,
                        help=f"Minimum snapshot (default: {SNAP_MIN})")
    parser.add_argument("--snap-max", type=int, default=SNAP_MAX,
                        help=f"Maximum snapshot (default: {SNAP_MAX})")
    parser.add_argument("--simpath", type=str, default=SIMPATH,
                        help=f"Simulation path (default: {SIMPATH})")
    parser.add_argument("--outdir", type=str, default=TABLES_DIR,
                        help=f"Output directory (default: {TABLES_DIR})")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    if args.snap is not None:
        snaps = [args.snap]
    else:
        snaps = range(args.snap_min, args.snap_max + 1)

    print(f"[INFO] SIMPATH: {args.simpath}")
    print(f"[INFO] Selection criteria: n_stars >= {MIN_STARS}, n_gas >= {MIN_GAS_CELLS}")
    print(f"[INFO] Processing snapshots: {list(snaps)}")
    print()

    total_selected = 0

    for snap in snaps:
        try:
            results = select_halos_for_snapshot(args.simpath, snap, verbose=args.verbose)
            outpath = write_runlist(results, snap, args.outdir)
            print(f"[snap {snap:03d}] Wrote {len(results)} halos to {outpath}")
            total_selected += len(results)
        except FileNotFoundError as e:
            print(f"[snap {snap:03d}] SKIP: {e}")
        except Exception as e:
            print(f"[snap {snap:03d}] ERROR: {e}")
            import traceback
            traceback.print_exc()

    print()
    print(f"[DONE] Total halos selected across all snapshots: {total_selected}")


if __name__ == "__main__":
    main()