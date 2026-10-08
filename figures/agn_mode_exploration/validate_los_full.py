#!/usr/bin/env python3
"""Paired full-sample checks of the existing 21r/21t LOS measurements.

Output is isolated from the paper caches. The five estimators are: legacy;
internal sources; internal sources plus clipped steps; additionally gas
within 2 R200; and half-sized steps with both apertures applied.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import warnings

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from scipy.spatial import cKDTree

import los_column_vs_lambda as L
import los_response_continuous as C

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = HERE / "data/los_validation_20260922"
VARIANTS = ("legacy_repeat", "internal_sources", "clipped_exit", "gas_2r200", "half_step")
AUDITS = ("outside_ndot_fraction", "outside_star_fraction", "gas_outside_2r_fraction",
          "gas_outside_2r_mass_fraction", "n_stars", "n_gas", "drawn_outside_fraction")
SEED = 20260922
_W = {}


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity_rows(meta, old):
    keys = list(zip(meta["lam"], meta["m200"][meta["gids"]], meta["lbol"]))
    if len(set(keys)) != len(keys):
        raise ValueError("Non-unique halo fingerprints; explicit ID recovery required")
    lookup = {key: i for i, key in enumerate(keys)}
    return np.array([lookup[key] for key in zip(old["lam"], old["m200"], old["lbol"])])


def prepare(work):
    if (work / "manifest.json").exists():
        raise FileExistsError("Manifest already exists; use existing manifest, do not overwrite")
    work.mkdir(parents=True, exist_ok=True)
    p = C.build_pairs()
    old_r = dict(np.load(L.DATA / "los_columns_vs_lambda_snap121.npz"))
    old_t = dict(np.load(L.DATA / "los_response_continuous.npz"))
    k = old_t["k"]
    for name, actual in (("dlam", p["dlam"][k]), ("lam0", p["lam"][0, k]),
                         ("lam1", p["lam"][1, k]), ("lm", p["lm"][:, k].T),
                         ("lsfr", p["lsfr"][:, k].T)):
        np.testing.assert_allclose(actual, old_t[name], rtol=1.e-12, atol=1.e-12,
                                   err_msg=f"Historical 21t metadata changed: {name}")
    rrows = identity_rows(p["metas"][1], old_r)
    selected = L.subsample(p["metas"][1], np.random.default_rng(L.SEED))
    if set(rrows) != set(selected):
        raise ValueError("21r recovered identities differ from the original selection")
    counts = {}
    for epoch, snap in enumerate(C.GAS_SNAPS):
        meta = p["metas"][epoch]
        rows = np.union1d(p["rows"][epoch], rrows if epoch == 1 else []).astype(int)
        gids = meta["gids"][rows]
        order = np.argsort(meta["offt"][gids, 0])
        rows, gids = rows[order], gids[order]
        reverse = {int(row): i for i, row in enumerate(rows)}
        pair = np.full(len(rows), -1, dtype=int)
        pair[[reverse[int(row)] for row in p["rows"][epoch]]] = np.arange(len(p["dlam"]))
        figrow = np.full(len(rows), -1, dtype=int)
        if epoch == 1:
            figrow[[reverse[int(row)] for row in rrows]] = np.arange(len(rrows))
        data = {key: meta[key][gids] for key in ("offt", "lent", "pos", "r200", "m200")}
        data.update({key: meta[key][rows] for key in ("lam", "lbol", "haloid", "sfr")})
        data.update({key: meta[key] for key in ("h", "z", "box")})
        save_npz(work / f"targets_{snap}.npz", **data, gids=gids, pair=pair, figrow=figrow)
        counts[str(snap)] = len(rows)
    save_npz(work / "pairs.npz", dlam=p["dlam"], lm=p["lm"].T, lsfr=p["lsfr"].T,
             old_k=k, old_w=old_t["w"], old_NH=old_t["NH"], old_NHI=old_t["NHI"], old_T=old_t["T"])
    save_npz(work / "figure21r_original.npz", **old_r)
    paths = [Path(__file__), HERE / "los_column_vs_lambda.py", HERE / "los_response_continuous.py",
             L.DATA / "los_columns_vs_lambda_snap121.npz", L.DATA / "los_response_continuous.npz",
             ROOT / "code/thesan_python/colt_thesan.py", ROOT / "code/thesan_python/snapshot.py",
             ROOT / "code/analysis/compute_group_uv_luminosity.py",
             ROOT / "config-ion-eq-RHD-template.yaml"]
    manifest = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seed=SEED,
                    variants=VARIANTS, audits=AUDITS, targets=counts,
                    paired_candidates=len(p["dlam"]), original_pairs=len(k), original_21r=len(rrows),
                    outside_original_dlam_limits=int(np.sum((p["dlam"] < C.DLAM_EDGES[0]) |
                                                          (p["dlam"] >= C.DLAM_EDGES[-1]))),
                    sha256={str(path): sha256(path) for path in paths},
                    snapshots={str(s): str((L.SIMDIR / f"snap_{s:03d}.hdf5").resolve()) for s in C.GAS_SNAPS})
    manifest["fingerprint"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def sphere_exit(origin, direction, radius):
    dot = np.einsum("ij,ij->i", origin, direction)
    rad = dot**2 + radius**2 - np.einsum("ij,ij->i", origin, origin)
    return np.maximum(0., -dot + np.sqrt(np.maximum(rad, 0.)))


def integrate(pos, density, xhi, temp, noneos, cell_radius, origins, directions,
              radius, length_to_cm, clipped, step_fraction, tree=None):
    """Keep the legacy start-of-step nearest-cell quadrature; change exit only."""
    tree = tree if tree is not None else cKDTree(pos)
    point = origins.copy()
    n = len(point)
    column = np.zeros((n, 4))
    active = np.ones(n, dtype=bool)
    travelled = np.zeros(n)
    if clipped:
        if np.any(np.linalg.norm(origins, axis=1) >= radius):
            raise ValueError("Clipped integration requires internal origins")
        distance = sphere_exit(origins, directions, radius)
    for _ in range(8000 if clipped else L.MAX_STEPS):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        _, ci = tree.query(point[ids])
        step = np.maximum(step_fraction * cell_radius[ci], radius / L.MAX_STEPS * step_fraction / L.STEP_FRAC)
        if clipped:
            step = np.minimum(step, np.maximum(0., distance[ids] - travelled[ids]))
        nhdl = density[ci] * step * length_to_cm
        column[ids, 0] += nhdl
        column[ids, 1] += nhdl * xhi[ci]
        column[ids, 2] += nhdl * temp[ci] * noneos[ci]
        column[ids, 3] += nhdl * noneos[ci]
        point[ids] += directions[ids] * step[:, None]
        travelled[ids] += step
        if clipped:
            active[ids] = travelled[ids] < distance[ids] - radius * 1.e-12
        else:
            active[ids] = np.einsum("ij,ij->i", point[ids], point[ids]) < radius**2
    return column, int(active.sum())


def aggregate(column, multiplicity, nrays):
    cols = column.reshape(len(multiplicity), nrays, 4)
    nh_nhi = np.average(cols[:, :, :2].mean(axis=1), axis=0, weights=multiplicity)
    with np.errstate(invalid="ignore", divide="ignore"):
        per_star_t = (cols[:, :, 2] / cols[:, :, 3]).mean(axis=1)
    good = np.isfinite(per_star_t) & (multiplicity > 0)
    t = np.average(per_star_t[good], weights=multiplicity[good]) if good.any() else np.nan
    return np.r_[nh_nhi, t]


def trace(p0, p4, meta, index, grid, snap):
    gid = int(meta["gids"][index])
    a, h, box = 1 / (1 + float(meta["z"])), float(meta["h"]), float(meta["box"])
    center, radius = meta["pos"][index], float(meta["r200"][index])
    slices = [slice(int(meta["offt"][index, t]), int(meta["offt"][index, t] + meta["lent"][index, t])) for t in (0, 4)]
    sg, ss = slices
    result = np.full((len(VARIANTS), 3), np.nan)
    unfinished = np.full(len(VARIANTS), -1, dtype=int)
    audit = np.full(len(AUDITS), np.nan)
    aform = p4["GFM_StellarFormationTime"][ss].astype(float)
    real = aform > 0
    if not real.any():
        return result, unfinished, audit, "no_real_stars"
    initial = p4["GFM_InitialMass"][ss].astype(float)[real] * L.MSUN_UNIT
    metal = p4["GFM_Metallicity"][ss].astype(float)[real]
    spos = p4["IntCoordinates"][ss].astype(float)[real] * (box / 2.**32) - center
    spos -= box * np.rint(spos / box)
    age = np.maximum(L.cosmic_time_gyr(a) - L.cosmic_time_gyr(aform[real]), 1.e-4)
    ndot = L.bilinear_lookup(np.log10(age * 1.e9), metal, *grid) * initial
    if not np.isfinite(ndot).all() or np.any(ndot < 0) or ndot.sum() <= 0:
        return result, unfinished, audit, "invalid_source_weights"
    inside = np.linalg.norm(spos, axis=1) < radius
    audit[0:2] = (ndot[~inside].sum() / ndot.sum(), np.mean(~inside))
    audit[4] = len(ndot)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, snap, gid]))
    uniform = rng.random(L.N_DRAWS)
    draws_all = np.searchsorted(np.cumsum(ndot / ndot.sum()), uniform).clip(max=len(ndot)-1)
    audit[6] = np.mean(~inside[draws_all])
    if ndot[inside].sum() > 0:
        internal_ids = np.flatnonzero(inside)
        draws_in = internal_ids[np.searchsorted(np.cumsum(ndot[inside] / ndot[inside].sum()), uniform).clip(max=len(internal_ids)-1)]
    else:
        draws_in = np.array([], dtype=int)
    union = np.union1d(draws_all, draws_in)
    dirs = []
    for star in union:
        drng = np.random.default_rng(np.random.SeedSequence([SEED, snap, gid, int(star), 1]))
        v = drng.normal(size=(L.N_RAYS, 3))
        dirs.append(v / np.linalg.norm(v, axis=1, keepdims=True))
    dirs = np.concatenate(dirs)
    origins = np.repeat(spos[union], L.N_RAYS, axis=0)
    count_all = np.bincount(np.searchsorted(union, draws_all), minlength=len(union))
    count_in = np.bincount(np.searchsorted(union, draws_in), minlength=len(union))
    gpos = p0["IntCoordinates"][sg].astype(float) * (box / 2.**32) - center
    gpos -= box * np.rint(gpos / box)
    dens = p0["Density"][sg].astype(float)
    mass = p0["Masses"][sg].astype(float)
    hii = p0["HII_Fraction"][sg].astype(float)
    u = p0["InternalEnergy"][sg].astype(float)
    sfr = p0["StarFormationRate"][sg]
    if not len(gpos) or not np.all(np.isfinite(dens) & (dens > 0) & np.isfinite(mass) & (mass > 0)):
        return result, unfinished, audit, "invalid_gas"
    keep = np.linalg.norm(gpos, axis=1) < 2 * radius
    audit[2:4] = (np.mean(~keep), mass[~keep].sum() / mass.sum())
    audit[5] = len(gpos)
    nh = dens * (L.H_FRAC * L.RHO_CGS * h**2 / L.PROTONMASS / a**3)
    xhi = np.where(sfr > 0, 0., np.clip(1. - hii, 0., 1.))
    temp = L.GAMMA_M1 * u * L.UNIT_V2 * L.MU * L.PROTONMASS / L.BOLTZMANN
    noneos = (sfr <= 0).astype(float)
    rcell = np.cbrt(3 * mass / dens / (4 * np.pi))
    gas = (gpos, nh, xhi, temp, noneos, rcell)
    tree = cKDTree(gpos)
    cols, unf = integrate(*gas, origins, dirs, radius, a/h*L.KPC_CM, False, L.STEP_FRAC, tree)
    result[0], unfinished[0] = aggregate(cols, count_all, L.N_RAYS), unf
    if not draws_in.size:
        return result, unfinished, audit, "no_internal_ionizing_sources"
    active_stars = count_in > 0
    rays = np.repeat(active_stars, L.N_RAYS)
    counts = count_in[active_stars]
    result[1], unfinished[1] = aggregate(cols[rays], counts, L.N_RAYS), unf
    origins, dirs = origins[rays], dirs[rays]
    cols, unf = integrate(*gas, origins, dirs, radius, a/h*L.KPC_CM, True, L.STEP_FRAC, tree)
    result[2], unfinished[2] = aggregate(cols, counts, L.N_RAYS), unf
    if not keep.any():
        return result, unfinished, audit, "no_gas_inside_2r200"
    if not keep.all():
        gas = tuple(v[keep] for v in gas)
        tree = cKDTree(gas[0])
        cols, unf = integrate(*gas, origins, dirs, radius, a/h*L.KPC_CM, True, L.STEP_FRAC, tree)
    result[3], unfinished[3] = aggregate(cols, counts, L.N_RAYS), unf
    cols, unf = integrate(*gas, origins, dirs, radius, a/h*L.KPC_CM, True, L.STEP_FRAC/2, tree)
    result[4], unfinished[4] = aggregate(cols, counts, L.N_RAYS), unf
    return result, unfinished, audit, "ok"


def init_worker(work, snap):
    _W["meta"] = dict(np.load(Path(work) / f"targets_{snap}.npz"))
    grid = L.build_bpass_tables()
    _W["grid"] = (grid[0], grid[1], grid[3])
    _W["f"] = h5py.File(L.SIMDIR / f"snap_{snap:03d}.hdf5", "r")
    _W["snap"] = snap


def worker(index):
    start = time.monotonic()
    try:
        q, unf, audit, status = trace(_W["f"]["PartType0"], _W["f"]["PartType4"],
                                    _W["meta"], index, _W["grid"], _W["snap"])
    except Exception as exc:
        q = np.full((len(VARIANTS), 3), np.nan)
        unf, audit = np.full(len(VARIANTS), -1), np.full(len(AUDITS), np.nan)
        status = f"ERROR {type(exc).__name__}: {exc}"
    return index, q, unf, audit, status, time.monotonic() - start


def run(work, snap, part, parts, processes, pilot):
    manifest = json.loads((work / "manifest.json").read_text())
    if sha256(__file__) != manifest["sha256"][str(Path(__file__))]:
        raise RuntimeError("Validation code changed after manifest creation")
    n = manifest["targets"][str(snap)]
    if pilot:
        ix = np.unique(np.linspace(0, n - 1, pilot).astype(int))
        output = work / f"pilot_{snap}.npz"
    else:
        ix = np.arange(n)[part*n//parts:(part+1)*n//parts]
        output = work / "parts" / f"snap{snap}_{part:04d}_of_{parts:04d}.npz"
    arrays = dict(index=ix, q=np.full((len(ix), len(VARIANTS), 3), np.nan),
                  unfinished=np.full((len(ix), len(VARIANTS)), -1, dtype=int),
                  audit=np.full((len(ix), len(AUDITS)), np.nan),
                  status=np.full(len(ix), "", dtype="U240"), seconds=np.zeros(len(ix)),
                  done=np.zeros(len(ix), bool), fingerprint=manifest["fingerprint"])
    if output.exists():
        previous = dict(np.load(output))
        if str(previous["fingerprint"]) != manifest["fingerprint"] or not np.array_equal(previous["index"], ix):
            raise ValueError("Checkpoint manifest mismatch")
        arrays = previous
    lookup = {int(v): i for i, v in enumerate(ix)}
    pending = ix[~arrays["done"]]
    with mp.get_context("spawn").Pool(processes, initializer=init_worker, initargs=(str(work), snap)) as pool:
        for number, (i, q, unf, audit, status, seconds) in enumerate(pool.imap_unordered(worker, pending), 1):
            j = lookup[i]
            for key, value in (("q", q), ("unfinished", unf), ("audit", audit), ("status", status), ("seconds", seconds), ("done", True)):
                arrays[key][j] = value
            if number % 32 == 0 or number == len(pending):
                save_npz(output, **arrays)
                print(f"snap {snap} part {part}: {arrays['done'].sum()}/{len(ix)}; last {status}; {seconds:.2f}s", flush=True)
    if not len(pending):
        print(f"Already complete: {output}", flush=True)
    if np.any(np.char.startswith(arrays["status"], "ERROR")):
        raise RuntimeError(f"Per-halo errors recorded in {output}")
    if pilot:
        print("median seconds/halo:", np.median(arrays["seconds"]))
        print("status:", np.unique(arrays["status"], return_counts=True))
        print("max unfinished:", np.max(arrays["unfinished"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--snap", type=int, choices=C.GAS_SNAPS, default=121)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=128)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--pilot", type=int, default=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.work)
    else:
        if not 0 <= args.part < args.parts:
            parser.error("part must be in [0, parts)")
        run(args.work, args.snap, args.part, args.parts, args.processes, args.pilot)


if __name__ == "__main__":
    main()
