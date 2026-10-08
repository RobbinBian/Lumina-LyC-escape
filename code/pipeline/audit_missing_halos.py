#!/usr/bin/env python3
"""Audit the true completeness gap for one snapshot's LyC catalog.

Computes missing = runlist - (catalog gid UNION outside_only gid), then
classifies a sample of the missing gids in TWO stages, replicating the full
pipeline skip logic end to end (single-stage checks under-count skips by
~2 orders of magnitude -- validated against done-log ground truth):

  Stage 1 (batch_prescreen_stars, replicated from build_colt_ic):
    - skip: no real (non-wind, a_form>0) star within rmax -- correctly
      excluded, NOT a bug.
    - candidate: has qualifying stars -> passes to stage 2.

  Stage 2 (BPASS intrinsic photon rate, read from the existing muv_{snap}.hdf5
    side catalog -- Ndot_bpass is computed there from the SAME real,
    non-wind stars via BPASS interpolation, so this is a free, exact,
    already-computed cross-check, not a reimplementation):
    - skip: Ndot_bpass <= 0 (or gid absent from muv catalog, e.g. all stars
      too old/low-mass to emit ionizing photons) -- COLT's own
      "Total stellar photon rate must be positive" skip, legitimate.
    - candidate: Ndot_bpass > 0 -- SHOULD be in the catalog but isn't. This
      is the true, actionable gap (COLT crash or lost merge output).

Prints a summary and saves the classified sample to an .npz for follow-up
(e.g. feeding true-gap candidate_gids into reprocessing).

Usage: python audit_missing_halos.py --snap 92 [--sample 20000]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for thesan_python
from config import CATALOGS_DIR, TABLES_DIR, RMAX_FACTOR, get_simpath  # noqa: E402
from thesan_python.snapshot import SnapReader  # noqa: E402
from thesan_python.colt_thesan import _get_cosmology_and_units  # noqa: E402
from pipeline_halo import batch_prescreen_stars  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--sample", type=int, default=20000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--simpath", type=str, default=None,
                    help="override get_simpath(snap), for snaps missing a "
                         "monolithic snap_NNN.hdf5 symlink at the standard path")
    args = p.parse_args()
    snap = args.snap

    rl_path = Path(TABLES_DIR) / f"runlist_snap{snap:03d}.npy"
    runlist = np.asarray(np.load(rl_path, mmap_mode="r"), dtype=np.int64)

    cat_path = Path(CATALOGS_DIR) / f"ion_{snap:03d}_dtm.hdf5"
    with h5py.File(cat_path, "r") as f:
        gid_main = np.asarray(f["gid"], dtype=np.int64)
        gid_out = (
            np.asarray(f["outside_only/gid"], dtype=np.int64)
            if "outside_only" in f
            else np.array([], dtype=np.int64)
        )
    have = np.union1d(gid_main, gid_out)
    missing = np.setdiff1d(runlist, have, assume_unique=False)
    n_missing = len(missing)
    print(f"[snap {snap}] runlist={len(runlist):,} catalog={len(have):,} missing={n_missing:,}", flush=True)

    rng = np.random.default_rng(args.seed)
    if n_missing > args.sample:
        sample = rng.choice(missing, size=args.sample, replace=False)
    else:
        sample = missing
    sample = np.sort(sample)
    print(f"[snap {snap}] auditing {len(sample):,} sampled missing gids with exact pipeline logic", flush=True)

    simpath = args.simpath or get_simpath(snap)
    reader = SnapReader(simpath, snap)
    cosmo = _get_cosmology_and_units(simpath, snap)

    stage1_cand = []
    stage1_skip = []
    B = args.batch_size
    n_batches = (len(sample) + B - 1) // B
    for bi in range(n_batches):
        batch = sample[bi * B : (bi + 1) * B].tolist()
        cand, skip = batch_prescreen_stars(reader, batch, cosmo, RMAX_FACTOR)
        stage1_cand.extend(cand)
        stage1_skip.extend(skip)
        if (bi + 1) % 20 == 0 or bi == n_batches - 1:
            print(f"  [stage1 {bi+1}/{n_batches}] candidates so far: {len(stage1_cand):,}", flush=True)

    n_stage1_cand = len(stage1_cand)
    n_stage1_skip = len(stage1_skip)
    print(f"[snap {snap}] stage1: candidate={n_stage1_cand:,} skip={n_stage1_skip:,}", flush=True)

    # --- Stage 2: BPASS intrinsic photon rate from the existing muv catalog ---
    muv_path = Path(CATALOGS_DIR) / f"muv_{snap:03d}.hdf5"
    stage1_arr = np.array(stage1_cand, dtype=np.int64)
    if muv_path.exists() and len(stage1_arr):
        with h5py.File(muv_path, "r") as f:
            muv_gid = np.asarray(f["gid"], dtype=np.int64)  # pre-sorted
            muv_ndot = np.asarray(f["Ndot_bpass"], dtype=np.float64)
        pos = np.searchsorted(muv_gid, stage1_arr)
        pos = np.clip(pos, 0, len(muv_gid) - 1)
        matched = muv_gid[pos] == stage1_arr
        ndot = np.where(matched, muv_ndot[pos], 0.0)
        true_gap_mask = ndot > 0
    else:
        print(f"[WARN] no muv catalog at {muv_path}; cannot apply stage 2, "
              f"reporting stage-1 candidates as an UPPER BOUND on the true gap", flush=True)
        true_gap_mask = np.ones(len(stage1_arr), dtype=bool)

    true_gap_gids = stage1_arr[true_gap_mask]
    legit_skip_stage2 = stage1_arr[~true_gap_mask]
    n_true_gap = len(true_gap_gids)

    frac_true_gap = n_true_gap / max(len(sample), 1)
    est_true_gap = int(round(frac_true_gap * n_missing))

    print(f"\n[RESULT] snap {snap}:")
    print(f"  sampled: {len(sample):,}")
    print(f"  stage1 skip (no real star):        {n_stage1_skip:,}")
    print(f"  stage2 skip (Ndot_bpass<=0):        {len(legit_skip_stage2):,}")
    print(f"  TRUE GAP (candidate, Ndot_bpass>0): {n_true_gap:,} ({100*frac_true_gap:.3f}% of sample)")
    print(f"  ESTIMATED true gap across all missing: {est_true_gap:,} / {n_missing:,} runlist-missing "
          f"({100*est_true_gap/max(len(runlist),1):.4f}% of runlist)")

    out = Path(TABLES_DIR) / f"audit_missing_snap{snap:03d}.npz"
    np.savez_compressed(
        out,
        snap=snap,
        n_runlist=len(runlist),
        n_catalog=len(have),
        n_missing=n_missing,
        sample=sample,
        stage1_candidate_gids=stage1_arr,
        stage1_skip_gids=np.array(stage1_skip, dtype=np.int64),
        true_gap_gids=true_gap_gids,
        stage2_skip_gids=legit_skip_stage2,
        est_true_gap=est_true_gap,
        used_stage2=muv_path.exists(),
    )
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
