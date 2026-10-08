#!/usr/bin/env python3
"""
Daemon mode validation: large-scale correctness + stability test.

Processes N halos twice (daemon vs subprocess), compares f_esc results,
monitors daemon process memory, and reports timing.

Usage (on compute node via srun or SLURM):
    python validate_daemon.py --snap 121 --n-halos 500

Output: /tmp/daemon_validation_results.json
"""

import os
import sys
import time
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_simpath, COLT_EXE, TABLES_DIR, RMAX_FACTOR
from config import BPASS_FILE, DUST_MODEL, get_ic_path
from run_colt import ColtDaemon, run_colt, ColtSkipError, generate_colt_config
from build_ics import build_ic_for_halo
from merge_catalog import extract_colt_output
from thesan_python.snapshot import SnapReader

# ===========================================================================
# Environment setup (same as pipeline_halo.py)
# ===========================================================================

def make_colt_env():
    """Build COLT environment dict (same as pipeline_halo.py)."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    for key in list(env.keys()):
        if key.startswith(("PMI", "PMIX", "SLURM")):
            del env[key]
    env["OMPI_MCA_pmix"] = "^pmix3x"

    gcc_lib = "/home/software/gcc/11.2.0/lib64"
    ompi_lib = "/orcd/software/core/001/spack/pkg/openmpi/4.1.4/zuyo6jx/lib"
    ompi_deps = [
        "/orcd/software/core/001/spack/pkg/pmix/4.2.2/cbnwo3y/lib",
        "/orcd/software/core/001/spack/pkg/ucx/1.16.0/pmf3myv/lib",
        "/orcd/software/core/001/spack/pkg/hwloc/2.9.1/miyvzyy/lib",
        "/orcd/software/core/001/spack/pkg/libevent/2.1.12/rjddy4q/lib",
    ]
    ld_parts = [gcc_lib, ompi_lib] + [d for d in ompi_deps if os.path.isdir(d)]
    ld = env.get("LD_LIBRARY_PATH", "")
    if ld:
        ld_parts.append(ld)
    env["LD_LIBRARY_PATH"] = ":".join(ld_parts)
    return env


def get_daemon_rss_kb(daemon):
    """Get daemon child process RSS in KB via /proc."""
    if daemon._proc is None or daemon._proc.poll() is not None:
        return 0
    try:
        with open(f"/proc/{daemon._proc.pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])  # in kB
    except Exception:
        return 0


# ===========================================================================
# Single-halo processing (minimal, just IC -> COLT -> extract f_esc)
# ===========================================================================

def process_one(snap, gid, simpath, ics_dir, output_dir, config_dir,
                colt_env, daemon=None, reader=None):
    """
    Process one halo end-to-end. Returns dict with f_esc and timing,
    or None if skipped/failed.
    """
    import shutil
    import h5py

    t0 = time.time()

    # Build IC
    ic_path = get_ic_path(ics_dir, snap, gid)
    if not os.path.exists(ic_path):
        try:
            result_path = build_ic_for_halo(
                simpath=simpath, snap=snap, gid=gid,
                rmax_factor=RMAX_FACTOR, ics_dir=ics_dir, reader=reader)
            if result_path is None:
                return {"status": "skip_no_ic", "gid": gid}
            ic_path = result_path
        except Exception as e:
            return {"status": "fail_ic", "gid": gid, "error": str(e)[:200]}

    t_ic = time.time() - t0

    # Check n_stars > 0 and n_cells > 0
    try:
        with h5py.File(ic_path, "r") as f:
            n_stars = int(f.attrs.get("n_stars", 0))
            n_cells = int(f.attrs.get("n_cells", 0))
            n_particles = n_stars + n_cells
    except Exception:
        n_stars = n_cells = n_particles = 0

    if n_stars == 0 or n_cells == 0:
        os.remove(ic_path)
        return {"status": "skip_no_stars_or_gas", "gid": gid,
                "n_stars": n_stars, "n_cells": n_cells}

    # Run COLT
    halo_output_dir = os.path.join(output_dir, f"tmp_val_g{gid}")
    os.makedirs(halo_output_dir, exist_ok=True)

    try:
        config_path = generate_colt_config(
            snap, gid, ic_path, halo_output_dir, config_dir,
            Lx=0.0, Ly=0.0, Lz=1.0,
            massive=False, dust_to_metal=0.0,
            source_file=BPASS_FILE, dust_model=DUST_MODEL)

        t_colt_start = time.time()

        if daemon is not None and daemon.is_alive:
            daemon.run(config_path)
        else:
            run_colt(config_path, COLT_EXE, verbose=False, env=colt_env)

        t_colt = time.time() - t_colt_start

    except ColtSkipError:
        shutil.rmtree(halo_output_dir, ignore_errors=True)
        os.remove(ic_path)
        return {"status": "skip_colt", "gid": gid}
    except Exception as e:
        shutil.rmtree(halo_output_dir, ignore_errors=True)
        os.remove(ic_path)
        return {"status": "fail_colt", "gid": gid, "error": str(e)[:200]}

    # Extract results
    colt_output = os.path.join(halo_output_dir, f"ion_{snap:03d}_g{gid}.hdf5")
    if not os.path.exists(colt_output):
        shutil.rmtree(halo_output_dir, ignore_errors=True)
        os.remove(ic_path)
        return {"status": "fail_no_output", "gid": gid}

    try:
        data = extract_colt_output(colt_output, ic_path)
    except Exception as e:
        shutil.rmtree(halo_output_dir, ignore_errors=True)
        os.remove(ic_path)
        return {"status": "fail_extract", "gid": gid, "error": str(e)[:200]}

    # Cleanup
    shutil.rmtree(halo_output_dir, ignore_errors=True)
    os.remove(ic_path)
    cfg = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")
    if os.path.exists(cfg):
        os.remove(cfg)

    t_total = time.time() - t0
    return {
        "status": "ok",
        "gid": gid,
        "f_esc": float(data["f_esc"]),
        "f_esc_HI": float(data["f_esc_HI"]),
        "f_esc_HeI": float(data["f_esc_HeI"]),
        "f_esc_HeII": float(data["f_esc_HeII"]),
        "L_int": float(data["L_int"]),
        "Ndot_int": float(data["Ndot_int"]),
        "f_HI": float(data["f_HI"]),
        "f_abs": float(data["f_abs"]),
        "t_ic": t_ic,
        "t_colt": t_colt,
        "t_total": t_total,
        "n_particles": n_particles,
    }


# ===========================================================================
# Main validation
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description="Validate COLT daemon mode")
    parser.add_argument("--snap", type=int, required=True)
    parser.add_argument("--n-halos", type=int, default=500,
                        help="Number of halos to test (default: 500)")
    parser.add_argument("--offset", type=int, default=0,
                        help="Offset into runlist (skip first N GIDs)")
    parser.add_argument("--output", type=str,
                        default="/tmp/daemon_validation_results.json")
    args = parser.parse_args()

    snap = args.snap
    n_halos = args.n_halos
    simpath = get_simpath(snap)

    # Load runlist (only read enough lines, not the full 37M-line file)
    runlist_path = os.path.join(TABLES_DIR, f"runlist_snap{snap:03d}.tsv")
    print(f"[VALIDATE] Loading runlist: {runlist_path}")
    max_lines = args.offset + n_halos * 5  # 5x oversampling for skips
    gids = []
    with open(runlist_path, "r") as f:
        f.readline()  # skip header
        for i, line in enumerate(f):
            if i >= max_lines:
                break
            parts = line.strip().split("\t")
            if parts:
                gids.append(int(parts[0]))
    gids = np.array(gids, dtype=np.int64)
    print(f"[VALIDATE] Loaded {len(gids):,} GIDs (first {max_lines} from runlist)")

    # Take a contiguous block starting from offset
    gids_test = gids[args.offset:args.offset + n_halos * 5].tolist()
    print(f"[VALIDATE] Testing up to {len(gids_test)} GID candidates "
          f"(targeting {n_halos} successful halos)")

    # Setup
    colt_env = make_colt_env()
    ics_dir = f"/dev/shm/daemon_val_ics_{os.getpid()}"
    output_dir = f"/dev/shm/daemon_val_output_{os.getpid()}"
    config_dir = f"/dev/shm/daemon_val_configs_{os.getpid()}"
    os.makedirs(ics_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    # Phase 1: Subprocess mode
    print(f"\n{'='*70}")
    print(f"[PHASE 1] Processing with SUBPROCESS mode")
    print(f"{'='*70}")

    reader = SnapReader(simpath, snap)
    subprocess_results = {}
    ok_gids = []
    skip_count = 0
    fail_count = 0
    t_phase1_start = time.time()

    for i, gid in enumerate(gids_test):
        if len(ok_gids) >= n_halos:
            break

        result = process_one(snap, gid, simpath, ics_dir, output_dir,
                             config_dir, colt_env, daemon=None, reader=reader)

        if result["status"] == "ok":
            subprocess_results[gid] = result
            ok_gids.append(gid)
            print(f"  [{len(ok_gids):4d}/{n_halos}] gid={gid:>12d} "
                  f"f_esc={result['f_esc']:.6f} "
                  f"t_colt={result['t_colt']:.3f}s "
                  f"t_total={result['t_total']:.3f}s "
                  f"n_part={result['n_particles']}")
        elif result["status"].startswith("skip"):
            skip_count += 1
        else:
            fail_count += 1
            print(f"  [FAIL] gid={gid}: {result.get('error', result['status'])}")

    t_phase1 = time.time() - t_phase1_start
    n_ok = len(ok_gids)
    print(f"\n[PHASE 1 DONE] {n_ok} ok, {skip_count} skip, {fail_count} fail "
          f"in {t_phase1:.1f}s")

    if n_ok == 0:
        print("[ERROR] No halos processed successfully. Cannot validate.")
        reader.close()
        return

    # Phase 2: Daemon mode (same GIDs)
    print(f"\n{'='*70}")
    print(f"[PHASE 2] Processing SAME {n_ok} halos with DAEMON mode")
    print(f"{'='*70}")

    daemon = ColtDaemon(colt_exe=COLT_EXE, env=colt_env, timeout=600.0)
    daemon.start()
    print(f"  Daemon started (PID={daemon._proc.pid})")

    daemon_results = {}
    memory_log = []  # (halo_index, rss_kb)
    t_phase2_start = time.time()

    for i, gid in enumerate(ok_gids):
        # Memory check every 50 halos
        if i % 50 == 0:
            rss_kb = get_daemon_rss_kb(daemon)
            memory_log.append({"index": i, "rss_kb": rss_kb,
                               "rss_mb": rss_kb / 1024.0})
            print(f"  [MEM] halo #{i}: daemon RSS = {rss_kb/1024:.1f} MB")

        result = process_one(snap, gid, simpath, ics_dir, output_dir,
                             config_dir, colt_env, daemon=daemon, reader=reader)

        if result["status"] == "ok":
            daemon_results[gid] = result
            if (i + 1) % 50 == 0 or i == n_ok - 1:
                print(f"  [{i+1:4d}/{n_ok}] gid={gid:>12d} "
                      f"f_esc={result['f_esc']:.6f} "
                      f"t_colt={result['t_colt']:.3f}s")
        else:
            daemon_results[gid] = result
            print(f"  [DAEMON FAIL] gid={gid}: {result['status']} "
                  f"{result.get('error', '')}")

    # Final memory
    rss_kb = get_daemon_rss_kb(daemon)
    memory_log.append({"index": n_ok, "rss_kb": rss_kb,
                       "rss_mb": rss_kb / 1024.0})
    print(f"  [MEM] final: daemon RSS = {rss_kb/1024:.1f} MB")

    daemon.stop()
    reader.close()
    t_phase2 = time.time() - t_phase2_start
    print(f"\n[PHASE 2 DONE] {t_phase2:.1f}s")

    # ===========================================================================
    # Phase 3: Compare results
    # ===========================================================================
    print(f"\n{'='*70}")
    print(f"[PHASE 3] Comparing results")
    print(f"{'='*70}")

    COMPARE_FIELDS = [
        "f_esc", "f_esc_HI", "f_esc_HeI", "f_esc_HeII",
        "L_int", "Ndot_int", "f_HI", "f_abs",
    ]

    n_match = 0
    n_mismatch = 0
    n_daemon_fail = 0
    mismatches = []
    timing_sub = []
    timing_daemon = []

    for gid in ok_gids:
        sub = subprocess_results[gid]
        dmn = daemon_results.get(gid)

        if dmn is None or dmn["status"] != "ok":
            n_daemon_fail += 1
            print(f"  [DAEMON_FAIL] gid={gid}: daemon status="
                  f"{dmn['status'] if dmn else 'missing'}")
            continue

        timing_sub.append(sub["t_colt"])
        timing_daemon.append(dmn["t_colt"])

        all_match = True
        for field in COMPARE_FIELDS:
            v_sub = sub[field]
            v_dmn = dmn[field]

            # Exact float comparison (should be identical)
            if v_sub != v_dmn:
                # Check relative difference
                if v_sub == 0 and v_dmn == 0:
                    continue
                denom = max(abs(v_sub), abs(v_dmn), 1e-30)
                rel_diff = abs(v_sub - v_dmn) / denom
                if rel_diff > 1e-10:
                    all_match = False
                    mismatches.append({
                        "gid": gid, "field": field,
                        "subprocess": v_sub, "daemon": v_dmn,
                        "rel_diff": rel_diff,
                    })

        if all_match:
            n_match += 1
        else:
            n_mismatch += 1

    # ===========================================================================
    # Summary
    # ===========================================================================
    print(f"\n{'='*70}")
    print(f"[SUMMARY]")
    print(f"{'='*70}")
    print(f"  Halos tested:      {n_ok}")
    print(f"  Results match:     {n_match}")
    print(f"  Results MISMATCH:  {n_mismatch}")
    print(f"  Daemon failures:   {n_daemon_fail}")

    if mismatches:
        print(f"\n  MISMATCHES (first 20):")
        for mm in mismatches[:20]:
            print(f"    gid={mm['gid']} {mm['field']}: "
                  f"sub={mm['subprocess']:.10e} dmn={mm['daemon']:.10e} "
                  f"rel_diff={mm['rel_diff']:.2e}")

    if timing_sub:
        t_sub_arr = np.array(timing_sub)
        t_dmn_arr = np.array(timing_daemon)
        print(f"\n  Timing (COLT only, {len(timing_sub)} halos):")
        print(f"    Subprocess: mean={t_sub_arr.mean():.3f}s, "
              f"median={np.median(t_sub_arr):.3f}s, "
              f"total={t_sub_arr.sum():.1f}s")
        print(f"    Daemon:     mean={t_dmn_arr.mean():.3f}s, "
              f"median={np.median(t_dmn_arr):.3f}s, "
              f"total={t_dmn_arr.sum():.1f}s")
        speedup = t_sub_arr.sum() / max(t_dmn_arr.sum(), 0.001)
        saved_per = (t_sub_arr.mean() - t_dmn_arr.mean()) * 1000
        print(f"    Speedup:    {speedup:.2f}x ({saved_per:.0f}ms saved/halo)")

    if memory_log:
        rss_values = [m["rss_mb"] for m in memory_log]
        print(f"\n  Memory (daemon RSS):")
        print(f"    Initial: {rss_values[0]:.1f} MB")
        print(f"    Final:   {rss_values[-1]:.1f} MB")
        print(f"    Max:     {max(rss_values):.1f} MB")
        growth = rss_values[-1] - rss_values[0]
        print(f"    Growth:  {growth:+.1f} MB over {n_ok} halos")
        if n_ok > 0:
            print(f"    Rate:    {growth/n_ok*1000:.1f} KB/halo")

    # Verdict
    print(f"\n{'='*70}")
    if n_mismatch == 0 and n_daemon_fail == 0:
        verdict = "PASS"
        print(f"  VERDICT: *** PASS *** All {n_match} halos match exactly.")
    elif n_mismatch == 0 and n_daemon_fail > 0:
        verdict = "PARTIAL_PASS"
        print(f"  VERDICT: PARTIAL PASS - {n_match} match, "
              f"{n_daemon_fail} daemon failures (need investigation)")
    else:
        verdict = "FAIL"
        print(f"  VERDICT: *** FAIL *** {n_mismatch} mismatches detected!")
    print(f"{'='*70}")

    # Save JSON
    output = {
        "verdict": verdict,
        "snap": snap,
        "n_halos_tested": n_ok,
        "n_match": n_match,
        "n_mismatch": n_mismatch,
        "n_daemon_fail": n_daemon_fail,
        "mismatches": mismatches[:100],
        "timing": {
            "phase1_total_s": t_phase1,
            "phase2_total_s": t_phase2,
            "subprocess_mean_s": float(t_sub_arr.mean()) if timing_sub else 0,
            "daemon_mean_s": float(t_dmn_arr.mean()) if timing_daemon else 0,
            "speedup": float(speedup) if timing_sub else 0,
        },
        "memory_log": memory_log,
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Results saved to: {args.output}")

    # Cleanup
    import shutil
    shutil.rmtree(ics_dir, ignore_errors=True)
    shutil.rmtree(output_dir, ignore_errors=True)
    shutil.rmtree(config_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
