#!/usr/bin/env python3
"""
Benchmark: OMP scaling and MPI+OMP for massive halos in COLT.

Runs multiple tests to measure OpenMP scaling and MPI+OMP speedup:
  - OMP scaling: 2, 4, 8, 16 threads (shows atomic contention)
  - MPI+OMP: M ranks × K threads (reduces contention via separate memory)

Parses COLT stdout for "Wall clock efficiency" and total real clock time.

Usage:
    python benchmark_massive.py --snap 121 --gid 4
    python benchmark_massive.py --snap 121 --gid 4 --mpi-ranks 4
    python benchmark_massive.py --snap 121 --gid 4 --omp-only
"""

import os
import sys
import re
import subprocess
import argparse
import time
import shutil

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    SIMPATH, ICS_DIR, OUTPUT_DIR, CONFIG_DIR,
    COLT_EXE, COLT_TEMPLATE, RMAX_FACTOR,
    BPASS_FILE, DUST_MODEL,
)
from build_ics import build_ic_for_halo
from run_colt import generate_colt_config


# OpenMPI 4.1.4 (spack build, has SLURM/PMI/PMIx support)
OMPI414_BASE = "/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx"
OMPI414_BIN = os.path.join(OMPI414_BASE, "bin")
OMPI414_LIB = os.path.join(OMPI414_BASE, "lib")

# Dependencies for OpenMPI 4.1.4
OMPI414_DEP_LIBS = [
    "/orcd/software/core/001/spack/pkg/pmix/4.2.2/cbnwo3y/lib",
    "/orcd/software/core/001/spack/pkg/ucx/1.16.0/pmf3myv/lib",
    "/orcd/software/core/001/spack/pkg/hwloc/2.9.1/miyvzyy/lib",
    "/orcd/software/core/001/spack/pkg/libevent/2.1.12/rjddy4q/lib",
]


def parse_colt_output(text):
    """Extract timing info from COLT stdout."""
    result = {}

    m = re.search(r"Wall clock efficiency\s*=\s*([\d.]+)%", text)
    if m:
        result["wall_clock_efficiency"] = float(m.group(1))

    m = re.search(r"Total real clock time\s*=\s*([\d.]+)\s*s", text)
    if m:
        result["real_time_s"] = float(m.group(1))

    m = re.search(r"COLT MCRT calc\s*=\s*([\d.]+)\s*s\s*-->\s*([\d.]+)%\s*\[w/r:\s*([\d.]+)%\]", text)
    if m:
        result["mcrt_time_s"] = float(m.group(1))
        result["mcrt_frac_pct"] = float(m.group(2))
        result["mcrt_wr_pct"] = float(m.group(3))

    m = re.search(r"MPI_reduce\s*=\s*([\d.]+)\s*s", text)
    if m:
        result["mpi_reduce_s"] = float(m.group(1))

    return result


def run_colt_benchmark(config_path, colt_exe, env, mpi_ranks=0, label=""):
    """Run COLT and capture stdout for timing analysis."""
    if mpi_ranks > 1:
        mpirun = os.path.join(OMPI414_BIN, "mpirun")
        cmd = [mpirun, "-np", str(mpi_ranks),
               "--bind-to", "none",
               colt_exe, config_path]
    else:
        cmd = [colt_exe, config_path]

    print(f"\n{'='*70}")
    print(f"  BENCHMARK: {label}")
    print(f"  Command: {' '.join(cmd)}")
    print(f"  OMP_NUM_THREADS={env.get('OMP_NUM_THREADS', '?')}")
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    wall_time = time.time() - t0

    print(result.stdout)

    if result.returncode != 0:
        print(f"[ERROR] COLT exited with code {result.returncode}")
        return None

    parsed = parse_colt_output(result.stdout)
    parsed["external_wall_s"] = wall_time
    parsed["label"] = label
    return parsed


def build_env(omp_threads):
    """Build environment dict for COLT subprocess."""
    env = os.environ.copy()

    # LD_LIBRARY_PATH: OpenMPI 4.1.4 + deps first, then conda for GLIBCXX
    ld_parts = [OMPI414_LIB]
    ld_parts.extend(lib for lib in OMPI414_DEP_LIBS if os.path.isdir(lib))
    conda_lib = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "lib")
    if os.path.isdir(conda_lib):
        ld_parts.append(conda_lib)
    existing = env.get("LD_LIBRARY_PATH", "")
    if existing:
        ld_parts.append(existing)
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)

    # PATH: OpenMPI 4.1.4 bin first
    env["PATH"] = f"{OMPI414_BIN}:{env.get('PATH', '')}"

    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["HDF5_USE_FILE_LOCKING"] = "FALSE"

    return env


def main():
    parser = argparse.ArgumentParser(description="Benchmark OMP scaling and MPI+OMP for massive halos")
    parser.add_argument("--snap", type=int, required=True)
    parser.add_argument("--gid", type=int, required=True)
    parser.add_argument("--mpi-ranks", type=int, default=0,
                        help="MPI ranks for MPI test (0=auto: total_cpus//4)")
    parser.add_argument("--total-cpus", type=int, default=0,
                        help="Total CPUs (0=auto from SLURM or os.cpu_count)")
    parser.add_argument("--skip-build", action="store_true",
                        help="Skip IC build (assume IC exists)")
    parser.add_argument("--keep-output", action="store_true",
                        help="Keep COLT output files for inspection")
    parser.add_argument("--omp-only", action="store_true",
                        help="Only run OMP scaling tests (skip MPI)")
    parser.add_argument("--mpi-only", action="store_true",
                        help="Only run MPI test (skip OMP scaling)")
    parser.add_argument("--omp-threads", type=str, default="",
                        help="Comma-separated OMP thread counts to test (default: 2,4,8,16)")
    args = parser.parse_args()

    snap = args.snap
    gid = args.gid

    total_cpus = args.total_cpus or int(
        os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 16))
    mpi_ranks = args.mpi_ranks or max(1, total_cpus // 4)
    omp_per_rank = max(1, total_cpus // mpi_ranks)

    # OMP thread counts to test
    if args.omp_threads:
        omp_counts = [int(x) for x in args.omp_threads.split(",")]
    else:
        omp_counts = [t for t in [2, 4, 8, 16] if t <= total_cpus]

    print(f"[BENCH] snap={snap}, gid={gid}")
    print(f"[BENCH] total_cpus={total_cpus}")
    print(f"[BENCH] OMP scaling tests: {omp_counts} threads")
    if not args.omp_only:
        print(f"[BENCH] MPI test: {mpi_ranks} ranks x {omp_per_rank} OMP threads")
    print(f"[BENCH] OpenMPI 4.1.4: {OMPI414_BASE}")

    # --- Step 1: Ensure IC exists ---
    ic_path = os.path.join(ICS_DIR, f"colt_{snap:03d}_g{gid}.hdf5")

    if args.skip_build and os.path.exists(ic_path):
        print(f"[BENCH] IC exists: {ic_path}")
    elif os.path.exists(ic_path):
        print(f"[BENCH] IC already exists: {ic_path}")
    else:
        print(f"[BENCH] Building IC for gid={gid}...")
        t0 = time.time()
        result_path = build_ic_for_halo(SIMPATH, snap, gid, ICS_DIR,
                                        RMAX_FACTOR, verbose=True)
        dt = time.time() - t0
        if result_path is None:
            print(f"[ERROR] IC build returned None (no stars?)")
            sys.exit(1)
        ic_path = result_path
        print(f"[BENCH] IC built in {dt:.1f}s: {ic_path}")

    os.makedirs(CONFIG_DIR, exist_ok=True)

    # Collect all results
    results = []
    configs_created = []

    # --- OMP Scaling Tests ---
    if not args.mpi_only:
        for n_threads in omp_counts:
            bench_dir = os.path.join(OUTPUT_DIR, f"bench_omp{n_threads}_g{gid}")
            os.makedirs(bench_dir, exist_ok=True)

            env = build_env(n_threads)
            config_path = generate_colt_config(
                snap, gid, ic_path, bench_dir, CONFIG_DIR,
                source_file=BPASS_FILE, dust_model=DUST_MODEL)
            configs_created.append(config_path)

            res = run_colt_benchmark(
                config_path, COLT_EXE, env, mpi_ranks=0,
                label=f"OMP: 1 rank x {n_threads} threads")

            if res:
                res["test_type"] = "omp"
                res["n_threads"] = n_threads
                results.append(res)

            # Clean output between runs
            if not args.keep_output:
                shutil.rmtree(bench_dir, ignore_errors=True)

    # --- MPI + OMP Test ---
    if not args.omp_only:
        bench_dir = os.path.join(OUTPUT_DIR, f"bench_mpi_g{gid}")
        os.makedirs(bench_dir, exist_ok=True)

        env = build_env(omp_per_rank)
        config_path = generate_colt_config(
            snap, gid, ic_path, bench_dir, CONFIG_DIR,
            source_file=BPASS_FILE, dust_model=DUST_MODEL)
        configs_created.append(config_path)

        res = run_colt_benchmark(
            config_path, COLT_EXE, env, mpi_ranks=mpi_ranks,
            label=f"MPI+OMP: {mpi_ranks} ranks x {omp_per_rank} threads")

        if res:
            res["test_type"] = "mpi"
            res["n_threads"] = omp_per_rank
            res["mpi_ranks"] = mpi_ranks
            results.append(res)

        if not args.keep_output:
            shutil.rmtree(bench_dir, ignore_errors=True)

    # --- Cleanup configs ---
    for cfg in configs_created:
        if os.path.exists(cfg):
            os.remove(cfg)

    # --- Report ---
    print(f"\n{'='*70}")
    print(f"  BENCHMARK RESULTS: gid={gid}, snap={snap}, CPUs={total_cpus}")
    print(f"{'='*70}")

    # OMP scaling table
    omp_results = [r for r in results if r.get("test_type") == "omp"]
    if omp_results:
        print(f"\n  {'Threads':>8} {'WallEff%':>10} {'MCRT_wr%':>10} "
              f"{'RealTime':>10} {'WallTime':>10} {'Throughput':>12}")
        print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")

        # Use single-thread result as baseline for throughput calculation
        baseline_time = omp_results[0].get("external_wall_s", 1)

        for r in omp_results:
            nt = r.get("n_threads", "?")
            eff = r.get("wall_clock_efficiency", 0)
            wr = r.get("mcrt_wr_pct", 0)
            rt = r.get("real_time_s", 0)
            wt = r.get("external_wall_s", 0)
            # Effective throughput relative to 2-thread baseline
            tp = baseline_time / wt if wt > 0 else 0
            print(f"  {nt:>8} {eff:>10.2f} {wr:>10.2f} {rt:>10.1f}s {wt:>9.1f}s {tp:>11.2f}x")

    # MPI result
    mpi_results = [r for r in results if r.get("test_type") == "mpi"]
    if mpi_results:
        print(f"\n  MPI+OMP Results:")
        for r in mpi_results:
            ranks = r.get("mpi_ranks", "?")
            nt = r.get("n_threads", "?")
            print(f"    Config: {ranks} ranks x {nt} threads")
            if "wall_clock_efficiency" in r:
                print(f"    Wall clock efficiency: {r['wall_clock_efficiency']:.2f}%")
            if "real_time_s" in r:
                print(f"    COLT real time:        {r['real_time_s']:.1f}s")
            if "mcrt_wr_pct" in r:
                print(f"    MCRT w/r efficiency:   {r['mcrt_wr_pct']:.2f}%")
            if "mpi_reduce_s" in r:
                print(f"    MPI reduce time:       {r['mpi_reduce_s']:.1f}s")
            print(f"    External wall time:    {r['external_wall_s']:.1f}s")

    # Compare MPI vs best OMP at same total CPUs
    if omp_results and mpi_results:
        # Find OMP result with total_cpus threads
        omp_full = next((r for r in omp_results if r.get("n_threads") == total_cpus), None)
        mpi_r = mpi_results[0]
        if omp_full:
            t_omp = omp_full.get("external_wall_s", 0)
            t_mpi = mpi_r.get("external_wall_s", 0)
            if t_mpi > 0:
                print(f"\n  MPI Speedup vs {total_cpus}-thread OMP: {t_omp/t_mpi:.2f}x")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    main()
