#!/usr/bin/env python3
"""Bin f_esc and the escaped photon budget on the (M_200, Delta_R) plane.

The tertile caches built by plot_miralda_environment_density.py collapse
environment onto three bins, which is enough for a ratio but not enough to
show the SHAPE of the dependence.  This resolves the overdensity axis
continuously so that the central claim of the section can be read directly
off the image: if f_esc depends on halo mass alone, the top-row colour must
vary only horizontally -- vertical iso-colour stripes ARE the null result.

Same density field as the tertile caches (R=10 cMpc top-hat on the FoF halo
mass grid), so the two are directly comparable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as pmed  # noqa: E402
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    F_ESC_CLOUD,
    FESC_EDGES,
    MASS_EDGES,
    VARIANT,
    build_mass_grid,
    positions_to_cells,
    read_group_positions,
    resolve_catalog_dir,
    smooth_periodic_tophat,
    validate_inputs,
)

# Every snapshot with a dust-free catalog AND a surviving FoF tab.  snaps 48
# and 80 are absent because their group catalogs went with the deleted
# 500cMpc_new_subfind_above_z_4p75 tree, so halo positions -- and hence the
# density field -- cannot be rebuilt for them at all.
#
# 102 added 2026-08-11 (z=5.73) to test whether the z=5.99 (snap 097) f_esc
# anomaly reproduces on an independent snapshot now that snap102's catalog
# is complete (see snap102-106-merge-blocked-catalog-missing note) -- this
# was the standing revival condition for that investigation.
#
# 106 added 2026-08-11 (z=5.50) as well: it is the only other fully validated
# newgc snapshot sitting just BELOW the anomaly window, so it turns the
# revival test into an all-newgc chain (57/97/102/106/116) that does not have
# to borrow a flanking control from the stale production catalogs. 092/111/121
# cannot join that chain yet -- catalogs_newgc has only partial dirs for them.
SNAPS = (24, 36, 57, 74, 92, 97, 102, 106, 111, 116, 121, 126)
RADIUS_CMPC = 10.0
GRID_SIZE = 256
CAT_CHUNK = 1_000_000
FOF_CHUNK = 2_000_000
DELTA_EDGES = np.arange(-1.5, 2.0 + 0.1, 0.1)   # log10 Delta_R


def out_path(snap: int, tag: str = "") -> Path:
    return CACHE_DIR / f"env_plane_snap{snap:03d}_r10_grid256_{VARIANT}{tag}.npz"


def process_snap(snap: int) -> None:
    # Per-snapshot: catalogs_newgc only has a subset of SNAPS rebuilt, so
    # this can't be a single global swap (see resolve_catalog_dir's
    # docstring). The tag keeps a newgc-sourced result from colliding with
    # an already-cached production-sourced one for the same snapshot.
    pmed.CATALOG_DIR, tag = resolve_catalog_dir(snap)
    out = out_path(snap, tag)
    if out.exists():
        print(f"[skip] snap{snap:03d}: exists", flush=True)
        return
    cat, fof = validate_inputs(snap)
    print(f"[compute] snap{snap:03d}  catalog_dir={pmed.CATALOG_DIR}", flush=True)
    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h

        mass_grid, grid_info = build_mass_grid(ff, grid_size=GRID_SIZE, fof_chunk=FOF_CHUNK)
        if grid_info["mass_conservation_frac"] > 5.0e-6:
            raise RuntimeError(f"snap{snap:03d}: mass conservation failed")
        cell_ckpc_h = float(grid_info["cell_ckpc_h"])
        local_mass, _ = smooth_periodic_tophat(
            mass_grid, cell_ckpc_h=cell_ckpc_h,
            radius_ckpc_h=RADIUS_CMPC * 1000.0 * h, workers=8,
        )
        delta_flat = (local_mass / float(np.mean(local_mass, dtype=np.float64))).reshape(-1)
        del mass_grid, local_mass

        n_m, n_d, n_f = MASS_EDGES.size - 1, DELTA_EDGES.size - 1, FESC_EDGES.size - 1
        fesc_hist = np.zeros((n_m, n_d, n_f), dtype=np.float64)
        count = np.zeros((n_m, n_d), dtype=np.float64)
        ndot_esc = np.zeros((n_m, n_d), dtype=np.float64)
        ndot_int = np.zeros((n_m, n_d), dtype=np.float64)

        pos_ds = ff["Group/GroupPos"]
        n_total = int(fc["gid"].shape[0])
        for start in range(0, n_total, CAT_CHUNK):
            stop = min(start + CAT_CHUNK, n_total)
            if start and start % (CAT_CHUNK * 10) == 0:
                print(f"  halos: {start:,}/{n_total:,}", flush=True)
            gid = np.asarray(fc["gid"][start:stop], dtype=np.int64)
            mhalo = np.asarray(fc["M_200"][start:stop], dtype=np.float64) * mass_unit
            ndot = np.asarray(fc["Ndot_int"][start:stop], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(
                np.asarray(fc["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0
            )
            base = (
                np.isfinite(mhalo) & (mhalo > 0.0) & np.isfinite(ndot) & (ndot > 0.0)
                & np.isfinite(fesc) & (gid >= 0) & (gid < pos_ds.shape[0])
            )
            if not np.any(base):
                continue
            pos = read_group_positions(pos_ds, gid[base])
            delta = np.asarray(
                delta_flat[positions_to_cells(pos, cell_ckpc_h, GRID_SIZE)], dtype=np.float64
            )
            good = np.isfinite(delta) & (delta > 0.0)
            if not np.any(good):
                continue

            logd = np.log10(delta[good])
            logm = np.log10(mhalo[base][good])
            f_g = fesc[base][good]
            nd_g = ndot[base][good]

            mb = np.searchsorted(MASS_EDGES, logm, side="right") - 1
            db = np.searchsorted(DELTA_EDGES, logd, side="right") - 1
            fb = np.clip(
                np.searchsorted(FESC_EDGES, np.clip(f_g, FESC_EDGES[0], FESC_EDGES[-1]), side="right") - 1,
                0, n_f - 1,
            )
            v = (mb >= 0) & (mb < n_m) & (db >= 0) & (db < n_d)
            if not np.any(v):
                continue
            flat2 = mb[v] * n_d + db[v]
            count += np.bincount(flat2, minlength=n_m * n_d).reshape(n_m, n_d)
            ndot_int += np.bincount(flat2, weights=nd_g[v], minlength=n_m * n_d).reshape(n_m, n_d)
            ndot_esc += np.bincount(
                flat2, weights=(nd_g * f_g)[v], minlength=n_m * n_d
            ).reshape(n_m, n_d)
            fesc_hist += np.bincount(
                flat2 * n_f + fb[v], minlength=n_m * n_d * n_f
            ).reshape(n_m, n_d, n_f)

    payload = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z, dtype=np.float64),
        "mass_edges": MASS_EDGES,
        "delta_edges": DELTA_EDGES,
        "fesc_edges": FESC_EDGES,
        "count": count,
        "ndot_int": ndot_int,
        "ndot_esc": ndot_esc,
        "fesc_hist": fesc_hist,
    }
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)


def main() -> None:
    print(f"variant = {VARIANT}", flush=True)
    for snap in SNAPS:
        process_snap(snap)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
