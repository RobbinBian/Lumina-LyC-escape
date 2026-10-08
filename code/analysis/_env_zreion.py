#!/usr/bin/env python3
"""Does TIME SINCE local reionization explain the environmental f_esc effect?

_env_bubble_membership.py falsified the instantaneous-ionization explanation:
restricting to in-bubble halos removes only 1-5% of the high/low tertile
excess, because by z<7 nearly every halo of every tertile already sits inside
an ionized bubble.  The surviving hypothesis is that what matters is not
WHETHER a halo is ionized but HOW LONG it has been -- overdense regions
reionize earlier, so their gas has had longer to be photoheated and
photoevaporated.

This script samples the precomputed ReionizationRedshift field at every halo
position and accumulates f_esc histograms over
(overdensity tertile, mass bin, z_reion bin).  The decisive test is whether
the high/low tertile ratio survives at FIXED z_reion: if it collapses to
unity, timing is the mechanism; if it persists, timing is not it either.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    VARIANT,
    F_ESC_CLOUD,
    FESC_EDGES,
    MASS_EDGES,
    build_mass_grid,
    positions_to_cells,
    read_group_positions,
    smooth_periodic_tophat,
    validate_inputs,
)

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_320"
)
ZREION_FILE = REN_BASE / "z_reion/z_reion_50.hdf5"  # mass-weighted x_HII=0.5 crossing
SNAPS = (57, 74, 92, 97, 111)
RADIUS_CMPC = 10.0
GRID_SIZE = 256
CAT_CHUNK = 1_000_000
FOF_CHUNK = 2_000_000
ZREION_EDGES = np.concatenate([[0.0], np.arange(5.0, 12.5, 0.5), [40.0]])


def out_path(snap: int) -> Path:
    return CACHE_DIR / f"env_zreion_snap{snap:03d}_r10_grid256_{VARIANT}.npz"


def process_snap(snap: int, zreion_flat: np.ndarray, n_ren: int, box_ren: float) -> None:
    out = out_path(snap)
    if out.exists():
        print(f"[skip] snap{snap:03d}: exists", flush=True)
        return
    cat, fof = validate_inputs(snap)
    with np.load(CACHE_DIR / f"miralda_env_density_snap{snap:03d}_r10_grid256_{VARIANT}.npz") as data:
        delta_tertiles = np.asarray(data["delta_tertiles"], dtype=np.float64)

    print(f"[compute] snap{snap:03d}", flush=True)
    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z_cat = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        box_ckpc_h = float(ff["Header"].attrs["BoxSize"])
        if abs(box_ckpc_h - box_ren) / box_ren > 1e-6:
            raise RuntimeError(f"box mismatch: FoF {box_ckpc_h} vs z_reion {box_ren}")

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

        n_env, n_mass = 3, MASS_EDGES.size - 1
        n_zr, n_fesc = ZREION_EDGES.size - 1, FESC_EDGES.size - 1
        hist = np.zeros((n_env, n_mass, n_zr, n_fesc), dtype=np.float64)
        zr_sum = np.zeros((n_env, n_mass), dtype=np.float64)
        zr_cnt = np.zeros((n_env, n_mass), dtype=np.float64)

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
            delta = np.asarray(delta_flat[positions_to_cells(pos, cell_ckpc_h, GRID_SIZE)], dtype=np.float64)
            # ren_320 grids are z-fastest (see _env_bubble_membership.py)
            ijk = np.clip(np.floor(pos / (box_ren / n_ren)).astype(np.int64), 0, n_ren - 1)
            zr = np.asarray(zreion_flat[ijk[:, 2] + n_ren * ijk[:, 1] + n_ren * n_ren * ijk[:, 0]],
                            dtype=np.float64)
            good = np.isfinite(delta) & (delta > 0.0) & np.isfinite(zr)
            if not np.any(good):
                continue

            env_bin = np.searchsorted(delta_tertiles, np.log10(delta[good]), side="right")
            mass_bin = np.searchsorted(MASS_EDGES, np.log10(mhalo[base][good]), side="right") - 1
            zr_g = zr[good]
            zr_bin = np.clip(np.searchsorted(ZREION_EDGES, zr_g, side="right") - 1, 0, n_zr - 1)
            fesc_g = fesc[base][good]
            fesc_bin = np.clip(
                np.searchsorted(FESC_EDGES, np.clip(fesc_g, FESC_EDGES[0], FESC_EDGES[-1]), side="right") - 1,
                0, n_fesc - 1,
            )
            v = (mass_bin >= 0) & (mass_bin < n_mass) & (env_bin >= 0) & (env_bin < n_env)
            flat2 = env_bin[v] * n_mass + mass_bin[v]
            zr_sum += np.bincount(flat2, weights=zr_g[v], minlength=n_env * n_mass).reshape(n_env, n_mass)
            zr_cnt += np.bincount(flat2, minlength=n_env * n_mass).reshape(n_env, n_mass)
            flat4 = (flat2 * n_zr + zr_bin[v]) * n_fesc + fesc_bin[v]
            hist += np.bincount(flat4, minlength=n_env * n_mass * n_zr * n_fesc).reshape(
                n_env, n_mass, n_zr, n_fesc
            )

    payload = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z_cat, dtype=np.float64),
        "mass_edges": MASS_EDGES,
        "fesc_edges": FESC_EDGES,
        "zreion_edges": ZREION_EDGES,
        "delta_tertiles": delta_tertiles,
        "hist": hist,
        "zreion_sum": zr_sum,
        "zreion_count": zr_cnt,
    }
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)


def main() -> None:
    with h5py.File(ZREION_FILE, "r") as f:
        box_ren = float(f["Header"].attrs["BoxSize"])
        zreion = np.asarray(f["ReionizationRedshift"][:], dtype=np.float32)
    n_ren = zreion.shape[0]
    print(f"z_reion field: {zreion.shape}, box={box_ren} ckpc/h, "
          f"median={np.median(zreion):.3f}", flush=True)
    zreion_flat = zreion.reshape(-1)
    del zreion
    for snap in SNAPS:
        process_snap(snap, zreion_flat, n_ren, box_ren)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
