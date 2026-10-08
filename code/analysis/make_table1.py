#!/usr/bin/env python3
"""Generate the LaTeX body of Table 1 (per-snapshot catalog summary).

Counts come from cheap HDF5 metadata reads of the merged catalogs; the global
photon-budget columns come from the global-emissivity overview cache (rebuild
that cache first via plot_global_emissivity_overview.py whenever snapshots are
added). Output: text/table1_body.tex, one \\input-able row block.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE = (
    ROOT
    / "figures"
    / "_intermediate_cache"
    / "modern_astrophysics_series"
    / "global_emissivity_overview_no086_parttype4mstar_v1.npz"
)
OUT = ROOT / "text" / "table1_body.tex"
SNAPS = (24, 36, 48, 57, 74, 80, 92, 97, 111, 116, 121, 126, 136)


def thousands(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


def sci(x: float) -> str:
    if not np.isfinite(x) or x <= 0:
        return r"--"
    e = int(np.floor(np.log10(x)))
    m = x / 10.0**e
    return rf"${m:.1f}\times10^{{{e}}}$"


def main() -> None:
    cache = np.load(CACHE, allow_pickle=True)
    cache_snap = np.asarray(cache["snap"], dtype=int)
    total_int = np.asarray(cache["total_int"], dtype=float)
    total_esc = np.asarray(cache["total_esc"], dtype=float)
    volume_arr = np.atleast_1d(np.asarray(cache["volume"], dtype=float))

    rows = []
    for snap in SNAPS:
        path = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
        if not path.exists():
            continue
        with h5py.File(path, "r") as f:
            z = float(f.attrs["Redshift"])
            n_rt = int(f["gid"].shape[0])
            n_out = int(f["outside_only/gid"].shape[0]) if "outside_only" in f else 0
            n_massive = int(f["massive_gid"].shape[0]) if "massive_gid" in f else 0
        idx = np.nonzero(cache_snap == snap)[0]
        if idx.size:
            i = int(idx[0])
            vol = volume_arr[i] if volume_arr.size > 1 else volume_arr[0]
            fesc = total_esc[i] / total_int[i] if total_int[i] > 0 else np.nan
            n_int = total_int[i] / vol
            n_esc = total_esc[i] / vol
        else:
            fesc = n_int = n_esc = np.nan
        rows.append(
            f"{snap} & {z:.2f} & {thousands(n_rt)} & {thousands(n_out)} & "
            f"{thousands(n_massive)} & "
            + (f"{fesc:.3f}" if np.isfinite(fesc) else "--")
            + f" & {sci(n_int)} & {sci(n_esc)} \\\\"
        )
    OUT.write_text("\n".join(rows) + "\n")
    print(f"[saved] {OUT} ({len(rows)} rows)")
    for r in rows:
        print("  " + r)


if __name__ == "__main__":
    main()
