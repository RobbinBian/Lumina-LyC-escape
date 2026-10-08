#!/usr/bin/env python3
"""Copy the newest build of every figure main.tex references into text/fig/.

Several scripts derive their output name from EXCLUDED_SNAPS, so the file on
disk is fig01c_global_absorption_channels_no126_136.pdf while main.tex asks for
fig01c_global_absorption_channels.pdf. A stale same-name file can also sit
beside the fresh suffixed one and mask it, which is how fig01b and fig01c both
went unnoticed. Candidates are therefore the exact name plus any
"_no<digits>..." variant, and the newest wins.

    python sync_figs_to_text.py [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
from datetime import datetime

ROOT = "/home/yuanbian/project/LyC"
TEX = os.path.join(ROOT, "text", "main.tex")
DST = os.path.join(ROOT, "text", "fig")
SRC = [os.path.join(ROOT, "figures", "modern_astrophysics_series"),
       os.path.join(ROOT, "figures", "multi_z"),
       os.path.join(ROOT, "figures")]
SUFFIX = re.compile(r"_no\d[\d_]*$")


def candidates(stem):
    out = []
    for d in SRC:
        p = os.path.join(d, stem + ".pdf")
        if os.path.exists(p):
            out.append(p)
        for q in glob.glob(os.path.join(d, stem + "_*.pdf")):
            if SUFFIX.search(os.path.basename(q)[:-4][len(stem):] or ""):
                out.append(q)
            elif SUFFIX.search(os.path.basename(q)[:-4]):
                out.append(q)
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    refs = sorted(set(re.findall(r"includegraphics\[[^\]]*\]\{fig/([^}]*)\}", open(TEX).read())))
    fmt = lambda t: datetime.fromtimestamp(t).strftime("%m-%d %H:%M")
    n_copy = n_same = n_miss = 0
    print(f"{'figure':<50} {'action':<9} {'source build':<13} {'in text/fig'}")
    for r in refs:
        if r == "orcid.pdf":
            continue
        stem = r[:-4] if r.endswith(".pdf") else r
        cands = candidates(stem)
        if not cands:
            print(f"{r:<50} {'MISSING':<9}"); n_miss += 1; continue
        best = max(cands, key=os.path.getmtime)
        dst = os.path.join(DST, r)
        dt = os.path.getmtime(dst) if os.path.exists(dst) else 0
        st = os.path.getmtime(best)
        if st <= dt + 1:
            print(f"{r:<50} {'current':<9} {fmt(st):<13} {fmt(dt)}"); n_same += 1; continue
        if not a.dry_run:
            shutil.copy2(best, dst)
        tag = "would copy" if a.dry_run else "COPIED"
        print(f"{r:<50} {tag:<9} {fmt(st):<13} <- {os.path.basename(best)}")
        n_copy += 1
    print(f"\n{n_copy} copied, {n_same} already current, {n_miss} missing")


if __name__ == "__main__":
    main()
