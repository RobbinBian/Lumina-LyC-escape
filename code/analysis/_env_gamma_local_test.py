#!/usr/bin/env python3
"""Does the local ionizing flux absorb the environmental f_esc signal?

The end-of-reionization transient (Section environment) is an enhancement of
f_esc in overdense regions at fixed halo mass, peaking at 1.41 at z = 5.99.
Two candidate drivers have already been tested and failed: conditioning on
the local reionization redshift removes only ~8% of it, and bubble
membership 1-5%.

This tests the remaining hypothesis, that what matters is not WHEN a halo
was ionized but how strongly it is being irradiated NOW. If so, the local
ionizing flux Gamma should absorb the signal: at fixed Gamma the high/low
overdensity ratio should collapse toward unity.

Controls, all measured the same way on the same halos so the numbers are
directly comparable:
  * split on Delta_10   -> reproduces the published ratio (sanity check)
  * split on z_reion    -> the known ~8% control
  * split on Gamma      -> the test

Fields: ren_320 IonEnergy (ionizing radiation energy density) and z_reion,
both 320^3 uniform Cartesian, sampled at FoF halo positions. ren grids are
z-fastest, unlike the FoF grid built here; an orientation check aborts if
that convention is wrong (a mismatch gives r ~ 0.006 instead of ~ 0.6).

2026-08-22: this used to read IonFlux[..., 0], described as "the HI-ionizing
group", and aborted on the orientation check with r = -0.000. IonFlux is not
frequency groups, it is the net flux VECTOR: its three components are signed
(min -4.5e9, max +4.6e9, half the cells negative) and average to ~0 because
isotropic irradiation cancels, so component 0 carries no information about
field strength and neither does |F| (r = 0.013 against z_reion). The axis
convention was never the problem. IonEnergy is the scalar energy density,
strictly positive, and gives r = 0.570 against z_reion and 0.831 against
HII_Fraction cell by cell, i.e. it is the local ionizing field the
hypothesis is about.
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_miralda_environment_density import (  # noqa: E402
    F_ESC_CLOUD,
    build_mass_grid,
    positions_to_cells,
    read_group_positions,
    resolve_catalog_dir,
    smooth_periodic_tophat,
)
from plot_miralda_environment_density import fof_path  # noqa: E402

REN_BASE = Path(
    "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/"
    "Flagship_new/postprocessing/ren_320"
)
# Verified by matching Header/Redshift on both sides, not assumed. 102 -> 346
# (z = 5.7285 against the catalog's 5.7280); the neighbouring 348 is z = 5.703
# and would have been a 0.025 mismatch.
REN_INDEX = {92: 304, 97: 326, 102: 346, 106: 364, 111: 386}
# 2026-08-22: widened from (97, 102, 106) to every epoch REN_INDEX covers, so
# the control is measured across the rise (92), the peak (97), the decay
# (102, 106) and the null (111). 92/97/111 also overlap the epochs the
# z_reion run covered, which makes the two controls directly comparable.
SNAPS = (92, 97, 102, 106, 111)
RADIUS_CMPC = 10.0
GRID = 256
CHUNK = 1_000_000
# Mass window where the transient lives and the catalog is complete.
LOGM_LO, LOGM_HI = 9.25, 9.75
MIN_PER_CELL = 500


def ren_field(name: str, dset: str, idx: int, comp: int | None = None) -> np.ndarray:
    p = REN_BASE / name / f"{name}_{idx:03d}.hdf5"
    with h5py.File(p, "r") as f:
        a = np.asarray(f[dset][:], dtype=np.float32)
    return a if comp is None else a[..., comp]


def zreion_field() -> np.ndarray:
    cands = sorted((REN_BASE / "z_reion").glob("z_reion_*.hdf5"))
    with h5py.File(cands[0], "r") as f:
        return np.asarray(f["ReionizationRedshift"][:], dtype=np.float32)


def tertile_ratio(fesc: np.ndarray, key: np.ndarray) -> tuple[float, int]:
    """median f_esc in the top third of `key` over the bottom third."""
    ok = np.isfinite(key) & np.isfinite(fesc)
    if ok.sum() < 3 * MIN_PER_CELL:
        return float("nan"), int(ok.sum())
    k, f = key[ok], fesc[ok]
    lo, hi = np.quantile(k, [1 / 3, 2 / 3])
    a, b = f[k <= lo], f[k >= hi]
    if a.size < MIN_PER_CELL or b.size < MIN_PER_CELL:
        return float("nan"), int(ok.sum())
    ma = float(np.median(a))
    return (float(np.median(b)) / ma if ma > 0 else float("nan")), int(ok.sum())


def run(snap: int) -> None:
    cat_dir, tag = resolve_catalog_dir(snap)
    cat = cat_dir / f"ion_{snap:03d}_dustfree.hdf5"
    fof = fof_path(snap)
    idx = REN_INDEX[snap]
    print(f"\n=== snap{snap:03d}  cat={cat.name} ({tag or 'prod'})  ren={idx} ===",
          flush=True)

    ionflux = ren_field("IonEnergy", "IonEnergy", idx).reshape(-1)
    zre = zreion_field().reshape(-1)
    n_ren = 320

    with h5py.File(cat, "r") as fc, h5py.File(fof, "r") as ff:
        z = float(fc.attrs["Redshift"])
        h = float(fc.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        box = float(ff["Header"].attrs["BoxSize"])

        mass_grid, gi = build_mass_grid(ff, grid_size=GRID, fof_chunk=2_000_000)
        cell = float(gi["cell_ckpc_h"])
        local, _ = smooth_periodic_tophat(
            mass_grid, cell_ckpc_h=cell,
            radius_ckpc_h=RADIUS_CMPC * 1000.0 * h, workers=8)
        delta_flat = (local / float(np.mean(local, dtype=np.float64))).reshape(-1)
        del mass_grid, local

        pos_ds = ff["Group/GroupPos"]
        n_tot = int(fc["gid"].shape[0])
        keep = {k: [] for k in ("fesc", "logm", "delta", "gamma", "zre")}
        for s0 in range(0, n_tot, CHUNK):
            s1 = min(s0 + CHUNK, n_tot)
            gid = np.asarray(fc["gid"][s0:s1], dtype=np.int64)
            m200 = np.asarray(fc["M_200"][s0:s1], dtype=np.float64) * mass_unit
            fesc = F_ESC_CLOUD * np.clip(
                np.asarray(fc["f_esc"][s0:s1], dtype=np.float64), 0.0, 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                logm = np.log10(m200)
            sel = (np.isfinite(logm) & (logm >= LOGM_LO) & (logm < LOGM_HI)
                   & np.isfinite(fesc) & (gid >= 0) & (gid < pos_ds.shape[0]))
            if not np.any(sel):
                continue
            pos = read_group_positions(pos_ds, gid[sel])
            d = delta_flat[positions_to_cells(pos, cell, GRID)]
            ijk = np.clip(np.floor(pos / (box / n_ren)).astype(np.int64), 0, n_ren - 1)
            flat = ijk[:, 2] + n_ren * ijk[:, 1] + n_ren * n_ren * ijk[:, 0]
            keep["fesc"].append(fesc[sel])
            keep["logm"].append(logm[sel])
            keep["delta"].append(d)
            keep["gamma"].append(ionflux[flat])
            keep["zre"].append(zre[flat])

    v = {k: np.concatenate(a) for k, a in keep.items()}
    print(f"  z={z:.3f}  N(halos in {LOGM_LO}-{LOGM_HI}) = {v['fesc'].size:,}", flush=True)

    good = v["delta"] > 0
    r = float(np.corrcoef(np.log10(v["delta"][good]),
                          np.log10(np.maximum(v["gamma"][good], 1e-30)))[0, 1])
    print(f"  orientation check: r(log delta, log u_ion) = {r:.3f}", flush=True)
    if not np.isfinite(r) or abs(r) < 0.3:
        raise SystemExit("  ABORT: ren/FoF axis conventions disagree")

    for name, key in (("Delta_10", v["delta"]), ("z_reion", v["zre"]),
                      ("u_ion", v["gamma"])):
        ratio, n = tertile_ratio(v["fesc"], key)
        print(f"  split on {name:9s}: top/bottom tertile f_esc ratio = "
              f"{ratio:6.3f}  (N={n:,})", flush=True)

    # The actual test: does the Delta_10 signal survive at fixed Gamma (and at
    # fixed z_reion, the known control)?
    for cname, ckey in (("u_ion", v["gamma"]), ("z_reion", v["zre"])):
        ok = np.isfinite(ckey)
        q = np.quantile(ckey[ok], np.linspace(0, 1, 6))
        out = []
        for a, b in zip(q[:-1], q[1:]):
            m = ok & (ckey >= a) & (ckey < b)
            if m.sum() < 3 * MIN_PER_CELL:
                continue
            rr, _ = tertile_ratio(v["fesc"][m], v["delta"][m])
            if np.isfinite(rr):
                out.append(rr)
        if out:
            print(f"  Delta_10 ratio at fixed {cname:9s}: "
                  f"{np.mean(out):.3f} (per-quintile {np.round(out, 3).tolist()})",
                  flush=True)


def main() -> None:
    for snap in SNAPS:
        run(snap)


if __name__ == "__main__":
    main()
