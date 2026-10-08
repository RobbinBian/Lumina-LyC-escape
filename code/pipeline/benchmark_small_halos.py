#!/usr/bin/env python3
"""
Benchmark COLT wall time for small halos (1-9 stars).

Directly calls process_one_halo() bypassing the runlist MIN_STARS filter.
Picks sample halos from the runlist TSV and times each one.

Usage (inside SLURM):
    python benchmark_small_halos.py --snap 121
    python benchmark_small_halos.py --snap 121 --n-samples 3
    python benchmark_small_halos.py --snap 121 --gids 11745147 23326644 7134810
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    ICS_DIR, OUTPUT_DIR, CONFIG_DIR,
    COLT_EXE, RMAX_FACTOR,
    BPASS_FILE, DUST_MODEL,
    dtm_formula, get_simpath,
)
from pipeline_halo import process_one_halo, cache_to_shm


def pick_sample_gids(runlist_path, n_samples=2):
    """Pick sample GIDs: n_samples per n_stars value from 1 to 9."""
    from collections import defaultdict
    by_nstars = defaultdict(list)
    with open(runlist_path) as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split('\t')
            gid = int(parts[0])
            n_stars = int(parts[2])
            if 1 <= n_stars <= 9:
                by_nstars[n_stars].append(gid)

    samples = []
    for ns in sorted(by_nstars.keys()):
        rng = np.random.default_rng(42)
        chosen = rng.choice(by_nstars[ns], size=min(n_samples, len(by_nstars[ns])), replace=False)
        for gid in chosen:
            samples.append((gid, ns))
    return samples


def build_colt_env():
    """Build clean COLT environment (same as pipeline_halo main)."""
    colt_env = os.environ.copy()
    colt_env["OMP_NUM_THREADS"] = str(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    for key in list(colt_env.keys()):
        if key.startswith(("PMI", "PMIX", "SLURM")):
            del colt_env[key]
    colt_env["OMPI_MCA_pmix"] = "^pmix3x"

    gcc_lib = "/home/software/gcc/11.2.0/lib64"
    ompi_lib = "/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/lib"
    ompi_deps = [
        "/orcd/software/core/001/spack/pkg/pmix/4.2.2/cbnwo3y/lib",
        "/orcd/software/core/001/spack/pkg/ucx/1.16.0/pmf3myv/lib",
        "/orcd/software/core/001/spack/pkg/hwloc/2.9.1/miyvzyy/lib",
        "/orcd/software/core/001/spack/pkg/libevent/2.1.12/rjddy4q/lib",
    ]
    ld_parts = [gcc_lib, ompi_lib] + [d for d in ompi_deps if os.path.isdir(d)]
    ld = colt_env.get("LD_LIBRARY_PATH", "")
    if ld:
        ld_parts.append(ld)
    colt_env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return colt_env


def main():
    parser = argparse.ArgumentParser(description="Benchmark COLT on small halos (1-9 stars)")
    parser.add_argument("--snap", type=int, required=True)
    parser.add_argument("--n-samples", type=int, default=2,
                        help="Number of sample halos per n_stars value (default: 2)")
    parser.add_argument("--gids", type=int, nargs="+", default=None,
                        help="Specific GIDs to test (overrides random sampling)")
    parser.add_argument("--dtm", type=str, default="auto",
                        help="DTM mode: 'auto' or '0' (default: auto, single run)")
    args = parser.parse_args()

    snap = args.snap
    simpath = get_simpath(snap)
    tables_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'tables')
    runlist_path = os.path.join(tables_dir, f"runlist_snap{snap:03d}.tsv")

    # Pick test halos
    if args.gids:
        # Look up n_stars for each gid
        nstars_map = {}
        with open(runlist_path) as f:
            next(f)
            for line in f:
                parts = line.strip().split('\t')
                g, ns = int(parts[0]), int(parts[2])
                if g in args.gids:
                    nstars_map[g] = ns
        samples = [(g, nstars_map.get(g, -1)) for g in args.gids]
    else:
        samples = pick_sample_gids(runlist_path, args.n_samples)

    print(f"=== Benchmark: {len(samples)} small halos, snap={snap} ===")
    print(f"{'gid':>12} {'n_stars':>8} {'status':>8} {'time_s':>10}")
    print("-" * 45)

    # Setup
    colt_env = build_colt_env()
    shm_source = cache_to_shm(BPASS_FILE)
    shm_dust = cache_to_shm(DUST_MODEL)

    dtm_val = 0.0 if args.dtm == "0" else dtm_formula(5.186)  # snap 121 ~ z=5.186

    results = []
    for gid, n_stars in samples:
        t0 = time.time()
        status, _ = process_one_halo(
            snap=snap, gid=gid, simpath=simpath,
            ics_dir=ICS_DIR, output_dir=OUTPUT_DIR, config_dir=CONFIG_DIR,
            colt_exe=COLT_EXE, rmax_factor=RMAX_FACTOR,
            basepath=simpath, colt_env=colt_env,
            existing_only=False, verbose=True,
            source_file=shm_source, dust_model=shm_dust,
            dust_to_metal=dtm_val, keep_ics=False,
        )
        elapsed = time.time() - t0
        results.append((gid, n_stars, status, elapsed))
        print(f"{gid:>12} {n_stars:>8} {status:>8} {elapsed:>10.1f}")

    # Summary
    print("\n=== Summary ===")
    ok_results = [(ns, t) for _, ns, s, t in results if s == "ok"]
    if ok_results:
        times = [t for _, t in ok_results]
        print(f"Successful:  {len(ok_results)}/{len(results)}")
        print(f"Mean time:   {np.mean(times):.1f} s")
        print(f"Median time: {np.median(times):.1f} s")
        print(f"Min/Max:     {np.min(times):.1f} / {np.max(times):.1f} s")

        # Per n_stars breakdown
        print(f"\n{'n_stars':>8} {'n_ok':>6} {'mean_s':>8} {'median_s':>10}")
        for ns in sorted(set(ns for ns, _ in ok_results)):
            ts = [t for n, t in ok_results if n == ns]
            print(f"{ns:>8} {len(ts):>6} {np.mean(ts):>8.1f} {np.median(ts):>10.1f}")
    else:
        print("No successful runs.")
        for gid, ns, status, t in results:
            print(f"  gid={gid} n_stars={ns} status={status} time={t:.1f}s")


if __name__ == "__main__":
    main()
