#!/usr/bin/env python3
"""Halo-level bubble membership for the environmental f_esc timing analysis.

For each snapshot: rebuild the R=10 cMpc halo-overdensity field (deterministic,
same pipeline as plot_miralda_environment_density.compute_snapshot, reusing the
cached tertile thresholds), then sample the ren_320 HII_Fraction field at every
catalog halo position.  Accumulates, per (overdensity tertile, 0.25-dex mass
bin): halo counts, in-bubble counts (x_HII > 0.5 at the halo's 1.56 cMpc cell),
and f_esc histograms split by bubble membership.  This upgrades the
volume-tertile covering fractions (check_env_xhi.py) to halo-weighted ones with
the EXACT tertile definition of the figure, and enables the direct test:
median f_esc(in-bubble) vs f_esc(out-of-bubble) at fixed mass AND environment.

Orientation guard: ren_320 Density is sampled at the same halo positions and
correlated against the FoF-grid overdensity; if the two fields' axis
conventions disagreed the correlation would vanish, so we abort below r=0.3.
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
    catalog_path,
    fof_path,
    positions_to_cells,
    read_group_positions,
    smooth_periodic_tophat,
    validate_inputs,
)

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/postprocessing/ren_320"
)
# snap -> ren_320 output index (z verified via Header/Redshift on both sides).
# snap 80 (z=6.99) is EXCLUDED: its FoF tab lived in the vanished
# 500cMpc_new_subfind_above_z_4p75 tree, so halo positions are unrecoverable
# until Oliver restores it -- its June-built r10 tertile cache still serves the
# tertile-level panels, but halo-level bubble membership cannot be computed.
REN_INDEX = {57: 184, 74: 226, 92: 304, 97: 326, 111: 386}
BOX_CMPC = 500.0
RADIUS_CMPC = 10.0
GRID_SIZE = 256
CAT_CHUNK = 1_000_000
FOF_CHUNK = 2_000_000
XHII_BUBBLE = 0.5


def out_path(snap: int) -> Path:
    return CACHE_DIR / f"env_bubble_membership_snap{snap:03d}_r10_grid256_{VARIANT}.npz"


def process_snap(snap: int) -> None:
    out = out_path(snap)
    if out.exists():
        print(f"[skip] snap{snap:03d}: {out} exists", flush=True)
        return
    cat, fof = validate_inputs(snap)
    ren_idx = REN_INDEX[snap]

    tert_cache = CACHE_DIR / f"miralda_env_density_snap{snap:03d}_r10_grid256_{VARIANT}.npz"
    with np.load(tert_cache, allow_pickle=False) as data:
        delta_tertiles = np.asarray(data["delta_tertiles"], dtype=np.float64)

    with h5py.File(REN_BASE / f"HII_Fraction/HII_Fraction_{ren_idx:03d}.hdf5", "r") as f:
        z_ren = float(f["Header"].attrs["Redshift"])
        xhii = np.asarray(f["HII_Fraction"][:], dtype=np.float32)
    with h5py.File(REN_BASE / f"Density/Density_{ren_idx:03d}.hdf5", "r") as f:
        ren_dens = np.asarray(f["Density"][:], dtype=np.float32)
    n_ren = xhii.shape[0]
    xhii_flat = xhii.reshape(-1)
    ren_dens_flat = ren_dens.reshape(-1)
    del xhii, ren_dens

    print(f"[compute] snap{snap:03d} (ren idx {ren_idx}, z_ren={z_ren:.3f})", flush=True)
    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z_cat = float(fc.attrs["Redshift"])
        if abs(z_cat - z_ren) > 0.02:
            raise RuntimeError(f"snap{snap:03d}: catalog z={z_cat:.4f} vs ren z={z_ren:.4f}")
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        box_ckpc_h = float(ff["Header"].attrs["BoxSize"])

        mass_grid, grid_info = build_mass_grid(ff, grid_size=GRID_SIZE, fof_chunk=FOF_CHUNK)
        if grid_info["mass_conservation_frac"] > 5.0e-6:
            raise RuntimeError(f"snap{snap:03d}: mass grid conservation failed: {grid_info}")
        cell_ckpc_h = float(grid_info["cell_ckpc_h"])
        local_mass, kernel_cells = smooth_periodic_tophat(
            mass_grid, cell_ckpc_h=cell_ckpc_h,
            radius_ckpc_h=RADIUS_CMPC * 1000.0 * h, workers=8,
        )
        smooth_mean = float(np.mean(local_mass, dtype=np.float64))
        delta_flat = (local_mass / smooth_mean).reshape(-1)
        del mass_grid, local_mass

        n_env = 3
        n_mass = MASS_EDGES.size - 1
        n_fesc = FESC_EDGES.size - 1
        count = np.zeros((n_env, n_mass), dtype=np.float64)
        in_bubble_count = np.zeros((n_env, n_mass), dtype=np.float64)
        fesc_hist_in = np.zeros((n_env, n_mass, n_fesc), dtype=np.float64)
        fesc_hist_out = np.zeros((n_env, n_mass, n_fesc), dtype=np.float64)
        corr_log_delta: list[np.ndarray] = []
        corr_log_ren: list[np.ndarray] = []

        pos_ds = ff["Group/GroupPos"]
        n_total = int(fc["gid"].shape[0])
        for start in range(0, n_total, CAT_CHUNK):
            stop = min(start + CAT_CHUNK, n_total)
            if start and start % (CAT_CHUNK * 5) == 0:
                print(f"  halos: {start:,}/{n_total:,}", flush=True)
            gid = np.asarray(fc["gid"][start:stop], dtype=np.int64)
            mhalo = np.asarray(fc["M_200"][start:stop], dtype=np.float64) * mass_unit
            ndot = np.asarray(fc["Ndot_int"][start:stop], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(
                np.asarray(fc["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0
            )
            base = (
                np.isfinite(mhalo) & (mhalo > 0.0)
                & np.isfinite(ndot) & (ndot > 0.0)
                & np.isfinite(fesc)
                & (gid >= 0) & (gid < pos_ds.shape[0])
            )
            if not np.any(base):
                continue
            pos = read_group_positions(pos_ds, gid[base])
            cell = positions_to_cells(pos, cell_ckpc_h, GRID_SIZE)
            delta = np.asarray(delta_flat[cell], dtype=np.float64)
            # ren_320 fields are C-ordered [x,y,z] (last axis fastest), unlike
            # positions_to_cells' x-fastest convention -- verified empirically:
            # r(log halo count, log ren density) = 0.63 with this ordering vs
            # 0.006 with positions_to_cells (which is correct for the FoF grid
            # only because deposit and sample there share the same convention).
            ijk_ren = np.clip(
                np.floor(pos / (box_ckpc_h / n_ren)).astype(np.int64), 0, n_ren - 1
            )
            ren_cell = ijk_ren[:, 2] + n_ren * ijk_ren[:, 1] + n_ren * n_ren * ijk_ren[:, 0]
            xh = np.asarray(xhii_flat[ren_cell], dtype=np.float64)
            rd = np.asarray(ren_dens_flat[ren_cell], dtype=np.float64)
            good = np.isfinite(delta) & (delta > 0.0)
            if not np.any(good):
                continue

            log_delta = np.log10(delta[good])
            env_bin = np.searchsorted(delta_tertiles, log_delta, side="right")
            mass_bin = np.searchsorted(MASS_EDGES, np.log10(mhalo[base][good]), side="right") - 1
            fesc_g = fesc[base][good]
            fesc_bin = np.clip(
                np.searchsorted(FESC_EDGES, np.clip(fesc_g, FESC_EDGES[0], FESC_EDGES[-1]), side="right") - 1,
                0, n_fesc - 1,
            )
            in_bub = xh[good] > XHII_BUBBLE
            valid = (mass_bin >= 0) & (mass_bin < n_mass)

            flat2 = env_bin[valid] * n_mass + mass_bin[valid]
            count += np.bincount(flat2, minlength=n_env * n_mass).reshape(n_env, n_mass)
            in_bubble_count += np.bincount(
                flat2[in_bub[valid]], minlength=n_env * n_mass
            ).reshape(n_env, n_mass)
            flat3 = flat2 * n_fesc + fesc_bin[valid]
            fesc_hist_in += np.bincount(
                flat3[in_bub[valid]], minlength=n_env * n_mass * n_fesc
            ).reshape(n_env, n_mass, n_fesc)
            fesc_hist_out += np.bincount(
                flat3[~in_bub[valid]], minlength=n_env * n_mass * n_fesc
            ).reshape(n_env, n_mass, n_fesc)

            if len(corr_log_delta) < 3:
                rd_good = rd[good]
                pos_dens = rd_good > 0
                corr_log_delta.append(log_delta[pos_dens][::37].astype(np.float32))
                corr_log_ren.append(np.log10(rd_good[pos_dens])[::37].astype(np.float32))

    a = np.concatenate(corr_log_delta)
    b = np.concatenate(corr_log_ren)
    r = float(np.corrcoef(a, b)[0, 1])
    print(f"  orientation check: Pearson r(log delta_FoF, log rho_ren) = {r:.3f} (n={a.size:,})", flush=True)
    if r < 0.3:
        raise RuntimeError(f"snap{snap:03d}: ren_320 grid orientation mismatch suspected (r={r:.3f})")

    payload = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z_cat, dtype=np.float64),
        "ren_index": np.asarray(ren_idx, dtype=np.int32),
        "xhii_threshold": np.asarray(XHII_BUBBLE, dtype=np.float64),
        "delta_tertiles": delta_tertiles,
        "mass_edges": MASS_EDGES,
        "fesc_edges": FESC_EDGES,
        "count": count,
        "in_bubble_count": in_bubble_count,
        "fesc_hist_in": fesc_hist_in,
        "fesc_hist_out": fesc_hist_out,
        "orientation_r": np.asarray(r, dtype=np.float64),
    }
    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)


def main() -> None:
    for snap in sorted(REN_INDEX):
        process_snap(snap)
    print("=== all snapshots done ===", flush=True)


if __name__ == "__main__":
    main()
