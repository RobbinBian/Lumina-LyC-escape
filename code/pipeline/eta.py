#!/usr/bin/env python3
"""Estimate time to finish all local LyC snapshots.

Rate = real progress (unique done-log growth) divided by remaining halos.

It keeps a state file (time + unique-done count). The BEST estimate comes from
running it twice with a gap: the second run measures the rate over the elapsed
time since the first. A few hours between runs gives a steady, reliable rate.
If no usable prior snapshot exists, it samples a live window instead.

Usage:
    python eta.py                # use prior snapshot if 5min-24h old, else sample
    python eta.py --window 600   # force a fresh live sample of N seconds
    python eta.py --rate 800000  # skip measuring, use a given halos/hr

Run with the astro env:
    ~/.conda/envs/astro/bin/python3 eta.py
"""
import sys, os, glob, time, json
import numpy as np

RLBASE = "/home/yuanbian/project/LyC/tables"
DLOG   = "/home/yuanbian/project/LyC/tables/done_logs_pipeline_both"
CATALOGS = "/orcd/pool/008/yuanbian/LyC/catalogs"
STATE  = os.path.expanduser("~/project/LyC/tables/.eta_state.json")

# Snaps that still need work (Z_HIGH active + Z_LOW ok). Corrupt 152/155/158
# and already-merged 24/36/48/57/86/121 are excluded.
ACTIVE = [66, 74, 80, 92, 97, 102, 106, 111, 116]
ZLOW   = [126, 131, 136, 141, 146]


def runlist_total(snap):
    p = f"{RLBASE}/runlist_snap{snap:03d}.npy"
    return len(np.load(p)) if os.path.exists(p) else 0


def done_unique(snap):
    s = set()
    for f in glob.glob(f"{DLOG}/done_snap{snap:03d}_*.tsv"):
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
    return len(s)


def merged(snap):
    return os.path.exists(f"{CATALOGS}/ion_{snap:03d}_dtm.hdf5")


def total_unique_done(snaps):
    """Sum of unique done GIDs across the given snaps (the real progress
    metric — ignores work-stealing duplicate appends)."""
    return sum(done_unique(s) for s in snaps)


def fmt(seconds):
    d = seconds / 86400
    if d >= 1:
        return f"{d:.1f} days"
    return f"{seconds/3600:.1f} hours"


def main():
    window = 120
    fixed_rate = None
    a = sys.argv[1:]
    for i, x in enumerate(a):
        if x == "--window" and i + 1 < len(a):
            window = int(a[i + 1])
        if x == "--rate" and i + 1 < len(a):
            fixed_rate = float(a[i + 1])

    force_window = any(x == "--window" for x in a)
    snaps = [s for s in ACTIVE + ZLOW if runlist_total(s) > 0 and not merged(s)]

    # --- Remaining halos + current unique-done snapshot ---
    print("Scanning done-logs ...", flush=True)
    now = time.time()
    remaining = 0
    done_now = 0
    rows = []
    for snap in snaps:
        total = runlist_total(snap)
        done = done_unique(snap)
        rem = max(0, total - done)
        remaining += rem
        done_now += done
        rows.append((snap, done, total, rem))

    for snap, done, total, rem in rows:
        print(f"  snap{snap:03d}: {done:>11,}/{total:<11,} done, {rem:>11,} remaining")
    print(f"  TOTAL remaining: {remaining:,}")
    print()

    # --- Processing rate ---
    rate_hr = None
    if fixed_rate is not None:
        rate_hr = fixed_rate
        print(f"Using supplied rate: {rate_hr:,.0f} halos/hr")
    elif not force_window and os.path.exists(STATE):
        try:
            prev = json.load(open(STATE))
            age = now - prev["time"]
            if 300 <= age <= 86400 and done_now > prev["done"]:
                rate_hr = (done_now - prev["done"]) / age * 3600
                print(f"Rate from last run {age/3600:.1f}h ago: "
                      f"+{done_now-prev['done']:,} unique done -> "
                      f"{rate_hr:,.0f} halos/hr")
        except Exception:
            pass

    if rate_hr is None:
        # No usable prior snapshot -> sample a live window now.
        elapsed_scan = time.time() - now
        sleep_left = max(0, window - elapsed_scan)
        print(f"No recent snapshot; sampling {sleep_left:.0f}s live window ...", flush=True)
        time.sleep(sleep_left)
        t1 = time.time()
        done1 = total_unique_done(snaps)
        rate_hr = (done1 - done_now) / (t1 - now) * 3600
        print(f"  +{done1-done_now:,} unique done in {t1-now:.0f}s "
              f"-> {rate_hr:,.0f} halos/hr")
        done_now = done1  # save the later snapshot

    # Save snapshot for next run (enables a long, stable baseline)
    try:
        json.dump({"time": time.time(), "done": done_now}, open(STATE, "w"))
    except Exception:
        pass
    print()

    # --- ETA ---
    if rate_hr <= 0:
        print("Rate is zero — nothing processing right now. Check the queue.")
        return
    sec_ideal = remaining / rate_hr * 3600
    print(f"ETA (this rate, continuous):      {fmt(sec_ideal)}")
    print(f"ETA (with ~25% timeout/queue loss): {fmt(sec_ideal / 0.75)}")
    print()
    print("Tip: run again in a few hours — a longer gap between runs gives a "
          "much steadier rate (short windows swing with prescreen-skip bursts).")
    print("Excludes corrupt 152/155/158 (need Aaron's data) and "
          "already-merged snaps.")


if __name__ == "__main__":
    main()
