#!/usr/bin/env python3
"""Reproduce a colt_rc:-6 crash via the REAL pipeline call path
(process_one_halo), not the standalone run_colt.py CLI (which needs a
precomputed L-lookup table that doesn't exist outside full pipeline runs).

Prints the full [COLT FAIL] message, which includes up to 500 chars of
COLT's actual stderr -- the real diagnostic we're after.

Usage: python diagnose_giant_crash2.py --snap 116 --gid 545
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

from config import (  # noqa: E402
    ICS_DIR, OUTPUT_DIR, CONFIG_DIR, COLT_EXE, BPASS_FILE, DUST_MODEL,
    RMAX_FACTOR, get_simpath,
)
from pipeline_halo import process_one_halo  # noqa: E402


def build_colt_env(n_threads: int) -> dict:
    colt_env = os.environ.copy()
    colt_env["OMP_NUM_THREADS"] = str(n_threads)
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--gid", type=int, required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--colt-exe", type=str, default=COLT_EXE)
    args = p.parse_args()

    simpath = get_simpath(args.snap)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CONFIG_DIR, exist_ok=True)
    os.makedirs(ICS_DIR, exist_ok=True)

    colt_env = build_colt_env(args.threads)
    print(f"[diag] snap={args.snap} gid={args.gid} threads={args.threads}", flush=True)
    print(f"[diag] simpath={simpath}", flush=True)
    print(f"[diag] colt_exe={args.colt_exe}", flush=True)

    status, data = process_one_halo(
        snap=args.snap, gid=args.gid, simpath=simpath,
        ics_dir=ICS_DIR, output_dir=OUTPUT_DIR, config_dir=CONFIG_DIR,
        colt_exe=args.colt_exe, rmax_factor=RMAX_FACTOR, basepath=simpath,
        colt_env=colt_env, existing_only=False, verbose=True,
        source_file=BPASS_FILE, dust_model=DUST_MODEL,
        dust_to_metal=0.0, keep_ics=True,
    )
    print(f"\n[RESULT] status={status}", flush=True)
    if data is not None:
        print(f"[RESULT] f_esc={data.get('f_esc')}", flush=True)


if __name__ == "__main__":
    main()
