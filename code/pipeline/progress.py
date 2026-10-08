#!/usr/bin/env python3
"""LyC pipeline progress dashboard.

Usage:
    python progress.py            # all snaps + queue summary (cached, fast after 1st run)
    python progress.py 86 97      # only these snaps
    python progress.py --queue    # queue summary only (fast, no done-log scan)
    python progress.py --fresh    # bypass cache, force full rescan

Run with the astro env:
    ~/.conda/envs/astro/bin/python3 progress.py
"""
import sys, os, glob, subprocess, time
import numpy as np

CATALOGS = "/orcd/pool/008/yuanbian/LyC/catalogs"
RLBASE   = "/home/yuanbian/project/LyC/tables"
DLOG     = "/home/yuanbian/project/LyC/tables/done_logs_pipeline_both"
USER     = "yuanbian"

# Snapshot categories (23 with particle data)
MERGED  = [24, 36, 48, 57, 121]                         # already merged
ACTIVE  = [66, 74, 80, 86, 92, 97, 102, 106, 111, 116]  # Z_HIGH in progress
ZLOW    = [126, 131, 136, 141, 146]                     # Z_LOW data OK
CORRUPT = [152, 155, 158]                               # data broken


CACHE_TTL = 300  # seconds; use --fresh to bypass


def done_unique(snap, fresh=False):
    """Unique GIDs in done-log (any status). Cached for CACHE_TTL seconds."""
    files = glob.glob(f"{DLOG}/done_snap{snap:03d}_*.tsv")
    if not files:
        return 0

    cache_file = f"{DLOG}/.cache_snap{snap:03d}.txt"
    if not fresh and os.path.exists(cache_file):
        try:
            with open(cache_file) as fh:
                ts, count = fh.read().split()
            if time.time() - float(ts) < CACHE_TTL:
                return int(count)
        except Exception:
            pass

    s = set()
    for f in files:
        try:
            with open(f) as fh:
                next(fh)
                for ln in fh:
                    try:
                        s.add(int(ln.split("\t", 1)[0]))
                    except Exception:
                        pass
        except Exception:
            pass
    count = len(s)
    try:
        with open(cache_file, "w") as fh:
            fh.write(f"{time.time()}\t{count}")
    except Exception:
        pass
    return count


def runlist_total(snap):
    p = f"{RLBASE}/runlist_snap{snap:03d}.npy"
    return len(np.load(p)) if os.path.exists(p) else 0


def merged_exists(snap):
    # Require BOTH catalogs: the merge writes dtm fully before creating dustfree,
    # so a lone dtm file means the merge is still in progress (the dtm file is
    # created at merge start), which previously showed a premature "MERGED".
    return (os.path.exists(f"{CATALOGS}/ion_{snap:03d}_dtm.hdf5")
            and os.path.exists(f"{CATALOGS}/ion_{snap:03d}_dustfree.hdf5"))


def catalog_row_count(snap):
    """Return number of halos in the dtm catalog, or -1 on error."""
    path = f"{CATALOGS}/ion_{snap:03d}_dtm.hdf5"
    try:
        import h5py
        with h5py.File(path, "r") as f:
            return len(f["gid"])
    except Exception:
        return -1


def queue_summary():
    """Return (total, running, pending, mvogelsb_running, per_name_counts)."""
    try:
        out = subprocess.run(
            ["squeue", "-u", USER, "-h", "-r", "-o", "%j|%T|%P"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return None
    total = run = pend = mvo = 0
    names = {}
    for ln in out.strip().split("\n"):
        if "|" not in ln:
            continue
        name, state, part = ln.split("|")
        total += 1
        if state == "RUNNING":
            run += 1
            if "mvogel" in part:
                mvo += 1
        elif state == "PENDING":
            pend += 1
        names[name] = names.get(name, 0) + 1
    return total, run, pend, mvo, names


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = [a for a in sys.argv[1:] if a.startswith("--")]

    fresh = "--fresh" in flags
    if "--queue" not in flags:
        snaps = [int(a) for a in args] if args else (MERGED + ACTIVE + ZLOW + CORRUPT)
        snaps = sorted(set(snaps))

        print(f"{'Snap':<6} {'status':<12} {'done':>12} {'total':>12} {'%':>7} {'remaining':>12}")
        print("-" * 70)
        tot_remain = 0
        for snap in snaps:
            if snap in CORRUPT:
                print(f"snap{snap:<3} {'CORRUPT':<12} {'-':>12} {'-':>12} {'-':>7} {'(data broken)':>12}")
                continue
            total = runlist_total(snap)
            if total == 0:
                print(f"snap{snap:<3} {'no runlist':<12}")
                continue
            if merged_exists(snap):
                cat_n = catalog_row_count(snap)
                coverage = cat_n / total if (total > 0 and cat_n >= 0) else 1.0
                pct = f"{100*coverage:.1f}%"
                # A merged catalog existing on disk doesn't mean it covers the
                # full runlist -- "remaining" must reflect the actual gap, or
                # a merge that only picked up half the halos (e.g. snap126/136
                # mid-backfill) misleadingly prints as "0 remaining, done".
                merged_remain = max(0, total - cat_n)
                tot_remain += merged_remain
                print(f"snap{snap:<3} {'MERGED':<12} {cat_n:>12,} {total:>12,} {pct:>7} {merged_remain:>12,}")
                continue
            done = done_unique(snap, fresh=fresh)
            remain = total - done
            tot_remain += max(0, remain)
            if snap in ZLOW and done == 0:
                status = "Z_LOW idle"
            elif remain <= 2000:
                status = "≈done"
            else:
                status = "running"
            print(f"snap{snap:<3} {status:<12} {done:>12,} {total:>12,} "
                  f"{100*done/total:>6.1f}% {remain:>12,}")
        print("-" * 70)
        print(f"{'TOTAL remaining (shown active/idle snaps)':<46} {tot_remain:>12,}")
        print()

    # Queue summary (always, unless only snaps requested without --queue... show anyway)
    q = queue_summary()
    if q:
        total, run, pend, mvo, names = q
        print(f"Queue: {total}/500   running={run} (mvogelsb={mvo})   pending={pend}")
        # per-snap task counts (names like ps86)
        ps = {k: v for k, v in names.items() if k.startswith("ps")}
        if ps:
            line = "  ".join(f"{k}:{v}" for k, v in sorted(ps.items()))
            print(f"  by snap: {line}")
        wd = names.get("wdog", 0)
        if wd:
            print(f"  watchdog daemon: {wd} active")


if __name__ == "__main__":
    main()
