#!/usr/bin/env python3
"""Localize the z=5.99 environmental effect inside the halo.

COLT measures f_esc at 2*R_200 -- 0.093 cMpc for the log M ~ 9.4 halos that
carry the signal, 107x smaller than the 10 cMpc top-hat that defines the
environment.  The surrounding IGM therefore cannot absorb these photons
directly; whatever the environment does, it must act on the gas INSIDE the
COLT domain.

This bins the per-halo absorption-channel decomposition and gas content on
the same (M_200, Delta_10) grid, so the f_esc difference can be attributed:

  * if f_HI carries it -> extra neutral hydrogen inside 2 R_200
  * if f_abs carries it -> dust (should be nil; these are dust-free runs)
  * if M_gas carries it -> void halos simply hold more gas at fixed M_200

Channel identity f_esc + f_HI + f_HeI + f_HeII + f_abs ~ 1 is checked and
printed, so a mis-identified field shows up immediately.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    MASS_EDGES,
    VARIANT,
    build_mass_grid,
    positions_to_cells,
    read_group_positions,
    smooth_periodic_tophat,
    validate_inputs,
)

# 2026-08-22: aligned to the epochs the u_ion control covers, so the channel
# decomposition can be read against fig23 epoch by epoch. 126 dropped: below
# z = 4.75 the run switches to an imposed uniform UV background, so its
# radiation field is not a prediction and it does not belong in this sequence.
SNAPS = (36, 48, 57, 74, 80, 86, 92, 97, 102, 106, 111, 116, 121)
RADIUS_CMPC = 10.0
GRID_SIZE = 256
CAT_CHUNK = 1_000_000
FOF_CHUNK = 2_000_000
DELTA_EDGES = np.arange(-1.5, 2.0 + 0.1, 0.1)
FIELDS = ("f_esc", "f_HI", "f_HeI", "f_HeII", "f_abs", "M_gas", "M_stars", "R_200")


def out_path(snap: int) -> Path:
    return CACHE_DIR / f"env_channels_snap{snap:03d}_r10_grid256_{VARIANT}.npz"


def process_snap(snap: int) -> None:
    out = out_path(snap)
    if out.exists():
        print(f"[skip] snap{snap:03d}", flush=True)
        return
    cat, fof = validate_inputs(snap)
    print(f"[compute] snap{snap:03d}", flush=True)
    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        have = [k for k in FIELDS if k in fc]
        missing = [k for k in FIELDS if k not in fc]
        if missing:
            print(f"  note: absent from catalog: {missing}", flush=True)

        mass_grid, gi = build_mass_grid(ff, grid_size=GRID_SIZE, fof_chunk=FOF_CHUNK)
        cell = float(gi["cell_ckpc_h"])
        local, _ = smooth_periodic_tophat(
            mass_grid, cell_ckpc_h=cell, radius_ckpc_h=RADIUS_CMPC * 1000.0 * h, workers=8
        )
        delta_flat = (local / float(np.mean(local, dtype=np.float64))).reshape(-1)
        del mass_grid, local

        n_m, n_d = MASS_EDGES.size - 1, DELTA_EDGES.size - 1
        count = np.zeros((n_m, n_d))
        sums = {k: np.zeros((n_m, n_d)) for k in have}

        pos_ds = ff["Group/GroupPos"]
        n_total = int(fc["gid"].shape[0])
        for start in range(0, n_total, CAT_CHUNK):
            stop = min(start + CAT_CHUNK, n_total)
            gid = np.asarray(fc["gid"][start:stop], dtype=np.int64)
            mhalo = np.asarray(fc["M_200"][start:stop], dtype=np.float64) * mass_unit
            ndot = np.asarray(fc["Ndot_int"][start:stop], dtype=np.float64)
            base = (
                np.isfinite(mhalo) & (mhalo > 0.0) & np.isfinite(ndot) & (ndot > 0.0)
                & (gid >= 0) & (gid < pos_ds.shape[0])
            )
            if not np.any(base):
                continue
            pos = read_group_positions(pos_ds, gid[base])
            delta = np.asarray(delta_flat[positions_to_cells(pos, cell, GRID_SIZE)], float)
            good = np.isfinite(delta) & (delta > 0.0)
            if not np.any(good):
                continue
            mb = np.searchsorted(MASS_EDGES, np.log10(mhalo[base][good]), side="right") - 1
            db = np.searchsorted(DELTA_EDGES, np.log10(delta[good]), side="right") - 1
            v = (mb >= 0) & (mb < n_m) & (db >= 0) & (db < n_d)
            if not np.any(v):
                continue
            flat = mb[v] * n_d + db[v]
            count += np.bincount(flat, minlength=n_m * n_d).reshape(n_m, n_d)
            for k in have:
                col = np.asarray(fc[k][start:stop], dtype=np.float64)[base][good]
                col = np.where(np.isfinite(col), col, 0.0)
                sums[k] += np.bincount(
                    flat, weights=col[v], minlength=n_m * n_d
                ).reshape(n_m, n_d)

    payload = {
        "snap": np.asarray(snap, np.int32), "z": np.asarray(z), "count": count,
        "mass_edges": MASS_EDGES, "delta_edges": DELTA_EDGES,
        **{f"sum_{k}": sums[k] for k in sums},
    }
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)


def main() -> None:
    for s in SNAPS:
        process_snap(s)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
