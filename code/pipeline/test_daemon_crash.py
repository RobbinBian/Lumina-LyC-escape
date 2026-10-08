#!/usr/bin/env python3
"""Minimal daemon crash reproduction: run 3 halos, print ALL stderr."""
import os, sys, time, subprocess, threading, queue

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import get_simpath, COLT_EXE, TABLES_DIR, RMAX_FACTOR, get_ic_path
from config import BPASS_FILE, DUST_MODEL
from run_colt import generate_colt_config
from build_ics import build_ic_for_halo
from thesan_python.snapshot import SnapReader

SNAP = 121
OFFSET = 100000
N_TEST = 3


def make_colt_env():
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


def main():
    colt_env = make_colt_env()
    simpath = get_simpath(SNAP)
    ics_dir = f"/dev/shm/test_daemon_ics_{os.getpid()}"
    output_dir = f"/dev/shm/test_daemon_out_{os.getpid()}"
    config_dir = f"/dev/shm/test_daemon_cfg_{os.getpid()}"
    os.makedirs(ics_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(config_dir, exist_ok=True)

    # Load GIDs
    runlist_path = os.path.join(TABLES_DIR, f"runlist_snap{SNAP:03d}.tsv")
    gids = []
    with open(runlist_path) as f:
        f.readline()  # header
        for i, line in enumerate(f):
            if i >= OFFSET + N_TEST * 5:
                break
            if i >= OFFSET:
                parts = line.strip().split("\t")
                if parts:
                    gids.append(int(parts[0]))
    print(f"GIDs to test: {gids[:N_TEST]}")

    # Build ICs
    reader = SnapReader(simpath, SNAP)
    ic_paths = []
    config_paths = []
    for gid in gids[:N_TEST]:
        ic = build_ic_for_halo(simpath=simpath, snap=SNAP, gid=gid,
                               rmax_factor=RMAX_FACTOR, ics_dir=ics_dir,
                               reader=reader)
        if ic is None:
            print(f"  SKIP gid={gid}")
            continue
        ic_paths.append(ic)

        halo_out = os.path.join(output_dir, f"g{gid}")
        os.makedirs(halo_out, exist_ok=True)

        cfg = generate_colt_config(SNAP, gid, ic, halo_out, config_dir,
                                   Lx=0.0, Ly=0.0, Lz=1.0,
                                   massive=False, dust_to_metal=0.0,
                                   source_file=BPASS_FILE, dust_model=DUST_MODEL)
        config_paths.append((gid, cfg))
        print(f"  IC + config ready for gid={gid}: {ic}")

    reader.close()

    # Start daemon manually (NOT using ColtDaemon class)
    # so we can print ALL stderr output
    print(f"\n{'='*60}")
    print(f"Starting COLT daemon: {COLT_EXE} --daemon")
    print(f"{'='*60}")

    proc = subprocess.Popen(
        [COLT_EXE, "--daemon"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=colt_env,
    )

    stderr_q = queue.Queue()

    def read_stderr():
        for raw in proc.stderr:
            line = raw.decode("utf-8", errors="replace").rstrip("\n\r")
            stderr_q.put(line)
        stderr_q.put(None)  # EOF

    t = threading.Thread(target=read_stderr, daemon=True)
    t.start()

    def drain_and_wait(label, timeout=120):
        """Read all stderr lines until we see a protocol line or timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                line = stderr_q.get(timeout=1.0)
            except:
                if proc.poll() is not None:
                    print(f"  [{label}] PROCESS DIED! returncode={proc.returncode}")
                    # Drain remaining
                    while not stderr_q.empty():
                        rem = stderr_q.get_nowait()
                        if rem:
                            print(f"  [{label}] stderr: {rem}")
                    return f"DIED:{proc.returncode}"
                continue

            if line is None:
                print(f"  [{label}] stderr EOF (process dead)")
                return "EOF"

            # Print ALL lines
            if line in ("READY", "DONE") or line.startswith("ERROR:"):
                print(f"  [{label}] PROTOCOL: {line}")
                return line
            else:
                # Print every line from daemon stderr
                print(f"  [{label}] {line}")

        print(f"  [{label}] TIMEOUT after {timeout}s")
        return "TIMEOUT"

    # Wait for READY
    result = drain_and_wait("STARTUP", timeout=30)
    if result != "READY":
        print(f"DAEMON FAILED TO START: {result}")
        proc.kill()
        return

    print(f"Daemon ready (PID={proc.pid})")

    # Process each halo
    for i, (gid, cfg) in enumerate(config_paths):
        print(f"\n--- Halo {i+1}/{len(config_paths)}: gid={gid} ---")
        print(f"  Sending config: {cfg}")

        proc.stdin.write((cfg + "\n").encode())
        proc.stdin.flush()

        result = drain_and_wait(f"HALO_{i+1}_gid{gid}", timeout=120)
        print(f"  Result: {result}")

        if result not in ("DONE",) and not result.startswith("ERROR:"):
            print(f"  DAEMON CRASHED! Stopping test.")
            break

    # Cleanup
    print(f"\n{'='*60}")
    print("Sending EXIT...")
    try:
        proc.stdin.write(b"EXIT\n")
        proc.stdin.flush()
    except:
        pass
    proc.wait(timeout=10)
    print(f"Daemon exited with code {proc.returncode}")

    import shutil
    shutil.rmtree(ics_dir, ignore_errors=True)
    shutil.rmtree(output_dir, ignore_errors=True)
    shutil.rmtree(config_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
