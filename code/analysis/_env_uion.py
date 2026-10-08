#!/usr/bin/env python3
"""Per-mass-bin controls for the environmental f_esc effect: z_reion and u_ion.

_env_gamma_local_test.py established, in a single mass window, that
conditioning on the local ionizing energy density absorbs ~80% of the
high/low overdensity ratio while conditioning on the local reionization
redshift absorbs under 10%. This script produces the same two controls
resolved in halo mass, so the result can be drawn against fig22's curve.

Both controls are accumulated in one pass over the same halos, so the three
curves in the figure (uncontrolled, fixed z_reion, fixed u_ion) differ only
in what is held fixed and not in sample, binning, or catalog vintage.

Control bins are per-snapshot quantiles of the halo population, not fixed
edges: u_ion spans different decades at every epoch as reionization
proceeds, and quantiles keep every bin populated in both tertiles, which is
what the matched estimator needs.

Fields: ren_320 IonEnergy (scalar ionizing energy density, NOT IonFlux --
see the note in _env_gamma_local_test.py) and z_reion, sampled at FoF halo
positions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_miralda_environment_density import (  # noqa: E402
    CACHE_DIR,
    F_ESC_CLOUD,
    FESC_EDGES,
    MASS_EDGES,
    VARIANT,
    build_mass_grid,
    fof_path,
    positions_to_cells,
    read_group_positions,
    resolve_catalog_dir,
    smooth_periodic_tophat,
)

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/"
    "Flagship_new/postprocessing/ren_320"
)
# Built by matching Header/Redshift on both sides, not assumed. Every entry
# below is an exact hit (|dz| = 0.0000 to four decimals) against the catalog's
# own Redshift attribute. snap024 is deliberately absent: its nearest ren
# output (073, z = 15.0462) misses the catalog's z = 15.0156 by 0.031, which
# is a different output, not a rounding difference.
# 2026-08-22: extended from the five epochs _env_gamma_local_test.py had to
# every snapshot fig22 draws, so the control curves span the same redshift
# sequence as the uncontrolled ones instead of a five-epoch subset.
REN_INDEX = {36: 114, 48: 156, 57: 184, 74: 226, 80: 256, 86: 280, 92: 304,
             97: 326, 102: 346, 106: 364, 111: 386, 116: 406, 121: 428}
SNAPS = tuple(sorted(REN_INDEX))
ZREION_FILE = REN_BASE / "z_reion" / "z_reion_50.hdf5"
RADIUS_CMPC = 10.0
GRID = 256
N_REN = 320
CHUNK = 1_000_000
N_CONTROL_BINS = 16


def out_path(snap: int) -> Path:
    # v2 adds the per-cell u_ion means (sum_log_uion, count_cell); v1
    # stays on disk so the earlier figures remain reproducible.
    return CACHE_DIR / f"env_uion_v2_snap{snap:03d}_r10_grid256_{VARIANT}.npz"


def load_ren(name: str, idx: int | None) -> np.ndarray:
    path = ZREION_FILE if idx is None else REN_BASE / name / f"{name}_{idx:03d}.hdf5"
    dset = "ReionizationRedshift" if idx is None else name
    with h5py.File(path, "r") as f:
        return np.asarray(f[dset][:], dtype=np.float32).reshape(-1)


def process(snap: int, zre_flat: np.ndarray) -> None:
    out = out_path(snap)
    if out.exists():
        print(f"[skip] snap{snap:03d}: exists", flush=True)
        return

    cat_dir, tag = resolve_catalog_dir(snap)
    cat = cat_dir / f"ion_{snap:03d}_{VARIANT}.hdf5"
    fof = fof_path(snap)
    print(f"[compute] snap{snap:03d}  cat={cat.name} ({tag or 'prod'})  "
          f"ren={REN_INDEX[snap]}", flush=True)

    uion_flat = load_ren("IonEnergy", REN_INDEX[snap])

    with np.load(CACHE_DIR / f"miralda_env_density_snap{snap:03d}"
                 f"_r10_grid256_{VARIANT}.npz") as d:
        delta_tertiles = np.asarray(d["delta_tertiles"], dtype=np.float64)

    with h5py.File(cat, "r", rdcc_nbytes=256 * 1024 * 1024) as fc, h5py.File(
        fof, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z_cat = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        box = float(ff["Header"].attrs["BoxSize"])

        mass_grid, info = build_mass_grid(ff, grid_size=GRID, fof_chunk=2_000_000)
        if info["mass_conservation_frac"] > 5.0e-6:
            raise RuntimeError(f"snap{snap:03d}: mass conservation failed")
        cell = float(info["cell_ckpc_h"])
        local, _ = smooth_periodic_tophat(
            mass_grid, cell_ckpc_h=cell,
            radius_ckpc_h=RADIUS_CMPC * 1000.0 * h, workers=8)
        delta_flat = (local / float(np.mean(local, dtype=np.float64))).reshape(-1)
        del mass_grid, local

        pos_ds = ff["Group/GroupPos"]
        n_total = int(fc["gid"].shape[0])
        cols = {k: [] for k in ("fesc", "logm", "delta", "uion", "zre")}
        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            if start and start % (CHUNK * 10) == 0:
                print(f"  halos: {start:,}/{n_total:,}", flush=True)
            gid = np.asarray(fc["gid"][start:stop], dtype=np.int64)
            mhalo = np.asarray(fc["M_200"][start:stop], dtype=np.float64) * mass_unit
            ndot = np.asarray(fc["Ndot_int"][start:stop], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(
                np.asarray(fc["f_esc"][start:stop], dtype=np.float64), 0.0, 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                logm = np.log10(mhalo)
            sel = (np.isfinite(logm) & np.isfinite(fesc) & np.isfinite(ndot)
                   & (ndot > 0.0) & (gid >= 0) & (gid < pos_ds.shape[0]))
            if not np.any(sel):
                continue
            pos = read_group_positions(pos_ds, gid[sel])
            ijk = np.clip(np.floor(pos / (box / N_REN)).astype(np.int64), 0, N_REN - 1)
            # ren grids are z-fastest (verified: r(log delta, log u_ion) ~ 0.6)
            flat = ijk[:, 2] + N_REN * ijk[:, 1] + N_REN * N_REN * ijk[:, 0]
            cols["fesc"].append(fesc[sel])
            cols["logm"].append(logm[sel])
            cols["delta"].append(delta_flat[positions_to_cells(pos, cell, GRID)])
            cols["uion"].append(uion_flat[flat].astype(np.float64))
            cols["zre"].append(zre_flat[flat].astype(np.float64))

    v = {k: np.concatenate(a) for k, a in cols.items()}
    good = (np.isfinite(v["delta"]) & (v["delta"] > 0.0)
            & np.isfinite(v["uion"]) & (v["uion"] > 0.0) & np.isfinite(v["zre"]))
    v = {k: a[good] for k, a in v.items()}
    print(f"  z={z_cat:.3f}  N={v['fesc'].size:,}", flush=True)

    r_u = float(np.corrcoef(np.log10(v["delta"]), np.log10(v["uion"]))[0, 1])
    r_z = float(np.corrcoef(np.log10(v["delta"]), v["zre"])[0, 1])
    print(f"  r(log delta, log u_ion) = {r_u:.3f}   "
          f"r(log delta, z_reion) = {r_z:.3f}", flush=True)
    # The axis check runs on z_reion, not u_ion. z_reion is a single fixed map
    # (when each cell crossed x_HII = 0.5), so its correlation with the
    # density field is a property of the maps and holds at every epoch. u_ion
    # is the CURRENT field: before overlap it is dominated by isolated
    # sources and only weakly traces large-scale density, so a low r there is
    # physics, not a mis-indexing. Checking u_ion aborted snap036 (z = 11.93,
    # x_HII ~ 0.01) at r = 0.177 for exactly that reason.
    if not np.isfinite(r_z) or abs(r_z) < 0.3:
        raise SystemExit("  ABORT: ren/FoF axis conventions disagree")
    r = r_u

    n_env, n_mass = 3, MASS_EDGES.size - 1
    n_ctrl, n_fesc = N_CONTROL_BINS, FESC_EDGES.size - 1
    env_bin = np.searchsorted(delta_tertiles, np.log10(v["delta"]), side="right")
    mass_bin = np.searchsorted(MASS_EDGES, v["logm"], side="right") - 1
    fesc_bin = np.clip(
        np.searchsorted(FESC_EDGES,
                        np.clip(v["fesc"], FESC_EDGES[0], FESC_EDGES[-1]),
                        side="right") - 1, 0, n_fesc - 1)
    keep = ((mass_bin >= 0) & (mass_bin < n_mass)
            & (env_bin >= 0) & (env_bin < n_env))

    payload = {
        "snap": np.asarray(snap, dtype=np.int32),
        "z": np.asarray(z_cat, dtype=np.float64),
        "mass_edges": MASS_EDGES,
        "fesc_edges": FESC_EDGES,
        "delta_tertiles": delta_tertiles,
        "r_delta_uion": np.asarray(r, dtype=np.float64),
    }
    # 2026-08-22: the driver's own amplitude, per (tertile, mass). Needed to
    # show WHY the effect peaks at 1e9-1e10: the ratio panels say a variable
    # absorbs the signal, this says how much that variable itself differs
    # between environments as a function of mass. Log-mean, since u_ion spans
    # decades and its distribution is close to log-normal.
    flat2 = env_bin[keep] * n_mass + mass_bin[keep]
    n_cell = n_env * n_mass
    payload["count_cell"] = np.bincount(flat2, minlength=n_cell).reshape(n_env, n_mass).astype(np.float64)
    payload["sum_log_uion"] = np.bincount(
        flat2, weights=np.log10(v["uion"][keep]), minlength=n_cell
    ).reshape(n_env, n_mass)
    for label, values in (("uion", v["uion"]), ("zreion", v["zre"])):
        # Per-snapshot quantile edges, so every control bin is populated.
        edges = np.quantile(values, np.linspace(0.0, 1.0, n_ctrl + 1))
        edges[0] -= 1.0e-9 * max(abs(edges[0]), 1.0)
        edges[-1] += 1.0e-9 * max(abs(edges[-1]), 1.0)
        cbin = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, n_ctrl - 1)
        flat4 = (((env_bin[keep] * n_mass + mass_bin[keep]) * n_ctrl
                  + cbin[keep]) * n_fesc + fesc_bin[keep])
        hist = np.bincount(flat4, minlength=n_env * n_mass * n_ctrl * n_fesc)
        payload[f"hist_{label}"] = hist.reshape(n_env, n_mass, n_ctrl, n_fesc).astype(np.float64)
        payload[f"{label}_edges"] = np.asarray(edges, dtype=np.float64)

    tmp = out.with_name(f"{out.stem}.tmp{out.suffix}")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp.replace(out)
    print(f"[write] {out}", flush=True)


def main() -> None:
    zre = load_ren("z_reion", None)
    print(f"z_reion field loaded: {zre.size:,} cells, median={np.median(zre):.3f}",
          flush=True)
    for snap in SNAPS:
        process(snap, zre)


if __name__ == "__main__":
    main()
