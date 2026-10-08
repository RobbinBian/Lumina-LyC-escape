#!/usr/bin/env python3
"""Check whether DTM and dustfree have matching halo counts for a snapshot.

Usage:
    python check_dtm_dustfree.py <snap>          # one snap, e.g. 86
    python check_dtm_dustfree.py 86 97 121       # several
    python check_dtm_dustfree.py --all           # all snaps with partials

Reports, per snap:
  - done-log progress (unique GIDs done / runlist total)
  - partial catalog unique GID counts: dtm vs dustfree
  - merged catalog counts if ion_<snap>_{dtm,dustfree}.hdf5 exist
  - VERDICT: MATCH / MISMATCH (with the GID difference)

Run with the astro conda env:
  ~/.conda/envs/astro/bin/python3 check_dtm_dustfree.py 86
"""
import sys, os, glob
import numpy as np
import h5py

CATALOGS = "/orcd/pool/008/yuanbian/LyC/catalogs"
RLBASE   = "/home/yuanbian/project/LyC/tables"
DLOG     = "/home/yuanbian/project/LyC/tables/done_logs_pipeline_both"


def partial_gids(snap, label):
    """Unique GIDs across all partial files for a snap+label."""
    d = f"{CATALOGS}/partial_snap{snap:03d}_{label}"
    gids = set()
    if not os.path.isdir(d):
        return gids, 0
    files = glob.glob(f"{d}/*.hdf5")
    for f in files:
        try:
            with h5py.File(f, "r") as h:
                gids.update(h["gid"][:].tolist())
        except Exception:
            pass
    return gids, len(files)


def merged_count(snap, label):
    """GID count in merged ion_<snap>_<label>.hdf5, or None if absent."""
    p = f"{CATALOGS}/ion_{snap:03d}_{label}.hdf5"
    if not os.path.exists(p):
        return None
    try:
        with h5py.File(p, "r") as h:
            return len(h["gid"][:])
    except Exception:
        return None


def done_count(snap):
    """Unique GIDs in done-log (any status) and runlist total."""
    s = set()
    for f in glob.glob(f"{DLOG}/done_snap{snap:03d}_*.tsv"):
        try:
            with open(f) as fh:
                next(fh)  # header
                for ln in fh:
                    try:
                        s.add(int(ln.split("\t", 1)[0]))
                    except Exception:
                        pass
        except Exception:
            pass
    rl = f"{RLBASE}/runlist_snap{snap:03d}.npy"
    total = len(np.load(rl)) if os.path.exists(rl) else 0
    return len(s), total


def check_snap(snap):
    print(f"\n{'='*56}\nsnap{snap:03d}\n{'='*56}")

    done, total = done_count(snap)
    if total:
        print(f"done-log : {done:,} / {total:,} = {100*done/total:.4f}%  "
              f"(remaining {total-done:,})")
    else:
        print("done-log : no runlist found")

    # Merged catalogs take precedence if present
    m_dtm = merged_count(snap, "dtm")
    m_df  = merged_count(snap, "dustfree")
    if m_dtm is not None or m_df is not None:
        print(f"merged   : dtm={m_dtm:,}  dustfree={m_df:,}"
              if m_dtm is not None and m_df is not None
              else f"merged   : dtm={m_dtm}  dustfree={m_df}")
        if m_dtm is not None and m_df is not None:
            verdict = "MATCH ✓" if m_dtm == m_df else f"MISMATCH ✗ (diff {abs(m_dtm-m_df):,})"
            print(f"verdict  : merged {verdict}")

    # Partial catalogs
    g_dtm, n_dtm = partial_gids(snap, "dtm")
    g_df,  n_df  = partial_gids(snap, "dustfree")
    print(f"partial  : dtm={len(g_dtm):,} ({n_dtm} files)  "
          f"dustfree={len(g_df):,} ({n_df} files)")

    if g_dtm or g_df:
        only_dtm = g_dtm - g_df
        only_df  = g_df - g_dtm
        if len(g_dtm) == len(g_df) and not only_dtm and not only_df:
            print(f"verdict  : partial MATCH ✓  ({len(g_dtm):,} GIDs both)")
            return True
        else:
            print(f"verdict  : partial MISMATCH ✗")
            print(f"           only in dtm     : {len(only_dtm):,}")
            print(f"           only in dustfree: {len(only_df):,}")
            if only_dtm:
                print(f"           sample dtm-only : {sorted(only_dtm)[:5]}")
            if only_df:
                print(f"           sample df-only  : {sorted(only_df)[:5]}")
            return False
    return None


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)

    if args[0] == "--all":
        snaps = sorted({
            int(os.path.basename(d).split("_")[1].replace("snap", ""))
            for d in glob.glob(f"{CATALOGS}/partial_snap*_dtm")
        })
    else:
        snaps = [int(a) for a in args]

    results = {}
    for snap in snaps:
        results[snap] = check_snap(snap)

    if len(snaps) > 1:
        print(f"\n{'='*56}\nSUMMARY\n{'='*56}")
        for snap, r in results.items():
            tag = {True: "MATCH ✓", False: "MISMATCH ✗", None: "no data"}[r]
            print(f"  snap{snap:03d}: {tag}")


if __name__ == "__main__":
    main()
