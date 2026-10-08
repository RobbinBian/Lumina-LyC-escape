#!/usr/bin/env python3
"""
Step 3: Run COLT radiative transfer on IC files

Reads runlist with angular momentum data (from Step 1b), generates
per-halo COLT config files with mu_north/camera_north orientation,
and runs COLT.

Can be run as a SLURM array job for parallel processing.

Usage:
    # Single halo:
    python run_colt.py --snap 127 --gid 0

    # Range of halos (for array jobs):
    python run_colt.py --snap 127 --start-idx 0 --end-idx 100

    # As SLURM array job:
    sbatch run_colt.slurm
"""

import os
import re
import sys
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from pipeline.config import (
        OUTPUT_DIR, CONFIG_DIR, TABLES_DIR,
        COLT_EXE, COLT_TEMPLATE,
    )
except ImportError:
    from config import (
        OUTPUT_DIR, CONFIG_DIR, TABLES_DIR,
        COLT_EXE, COLT_TEMPLATE,
    )


def read_runlist_L_from_path(path: str):
    """
    Read runlist with angular momentum data from a specific file path.

    Expects TSV with columns: gid, ic_path, Lx, Ly, Lz[, flag]

    Returns list of dicts: [{gid, ic_path, Lx, Ly, Lz, flag}, ...]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Runlist not found: {path}")

    entries = []
    with open(path, "r") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 5:
                entries.append({
                    "gid": int(parts[0]),
                    "ic_path": parts[1],
                    "Lx": float(parts[2]),
                    "Ly": float(parts[3]),
                    "Lz": float(parts[4]),
                    "flag": parts[5] if len(parts) >= 6 else "ok",
                })
    return entries


def read_runlist_L(snap: int, tables_dir: str):
    """
    Read runlist with angular momentum data.

    Prefers filtered runlist (from step2b) if available, falls back to full _L runlist.
    """
    step3_path = os.path.join(tables_dir, f"runlist_snap{snap:03d}_step3.tsv")
    full_path = os.path.join(tables_dir, f"runlist_snap{snap:03d}_L.tsv")

    if os.path.exists(step3_path):
        print(f"[INFO] Using filtered runlist: {step3_path}")
        return read_runlist_L_from_path(step3_path)
    else:
        print(f"[INFO] Filtered runlist not found, using full runlist: {full_path}")
        return read_runlist_L_from_path(full_path)


def generate_colt_config(snap: int, gid: int, ic_file: str, output_dir: str,
                         config_dir: str, Lx: float = 0.0, Ly: float = 0.0,
                         Lz: float = 1.0, massive: bool = False,
                         dust_to_metal: float = 0.0,
                         source_file: str = None, dust_model: str = None) -> str:
    """Generate COLT config file for a halo.

    Parameters
    ----------
    massive : bool
        If True, enable full output: output_mu, output_radial_avg, output_map,
        with mu_north set to [Lx, Ly, Lz].
    dust_to_metal : float
        Dust-to-metal ratio (0 = dust-free).
    source_file, dust_model : str, optional
        Override template paths (useful for /dev/shm caching).
    """
    output_base = f"ion_{snap:03d}_g{gid}"
    config_path = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")

    with open(COLT_TEMPLATE, "r") as f:
        lines = f.readlines()

    # Key-value replacements (applied to both commented and uncommented lines)
    replacements = {
        "init_file": ic_file,
        "output_dir": output_dir,
        "output_base": output_base,
        "dust_to_metal": dust_to_metal,
    }
    if source_file is not None:
        replacements["source_file_Z_age"] = source_file
        # COLT creates this HDF5 table with truncation, without locking.
        # Workers must never read a table another worker is still writing.
        replacements["cached_source_file_Z_age"] = os.path.join(
            os.path.dirname(source_file), f"spec_Z_age_cache_{os.getpid()}.hdf5")
    if dust_model is not None:
        replacements["dust_model"] = dust_model

    # Massive halos: enable full output
    if massive:
        replacements["output_mu"] = "true"
        replacements["n_mu"] = 100
        replacements["output_mu2"] = "true"
        replacements["mu_north"] = f"[{Lx}, {Ly}, {Lz}]"
        replacements["output_radial_avg"] = "true"
        replacements["radial_avg_radius_bbox"] = 0.75
        replacements["n_radial_avg_pixels"] = 100
        replacements["output_map"] = "true"
        replacements["n_side_map"] = 10

    out_lines = []
    for line in lines:
        matched = False
        for key, val in replacements.items():
            if re.match(rf"^#?\s*{key}\s*:", line):
                out_lines.append(f"{key}: {val}\n")
                matched = True
                break
        if not matched:
            out_lines.append(line)

    config_content = "".join(out_lines)

    with open(config_path, "w") as f:
        f.write(config_content)

    return config_path


class ColtSkipError(RuntimeError):
    """Raised when COLT fails due to a known-skip condition (e.g. zero photon rate).

    These halos should be marked as 'skip' (f_esc=0) rather than 'fail'.
    """
    pass


# COLT stderr patterns that indicate a skip (not a genuine crash)
_COLT_SKIP_PATTERNS = [
    "Total stellar photon rate must be positive",
]


def run_colt(config_path: str, colt_exe: str = COLT_EXE,
             verbose: bool = True, env: dict = None,
             mpi_ranks: int = 0):
    """Run COLT with the given config file.

    Parameters
    ----------
    mpi_ranks : int
        If > 1, launch via ``mpirun -np <mpi_ranks> --bind-to none``.
        OMP_NUM_THREADS in *env* should already be set to total_cpus / mpi_ranks
        so that ranks × threads = total_cpus.

    Raises
    ------
    ColtSkipError
        If COLT fails due to a known-skip condition (zero photon rate, etc.)
    RuntimeError
        If COLT fails for other reasons.
    """
    if not os.path.exists(colt_exe):
        raise FileNotFoundError(f"COLT executable not found: {colt_exe}")

    if mpi_ranks > 1:
        # Use module-loaded OpenMPI mpirun (not conda's MPICH)
        mpirun = (env or os.environ).get("OMPI_MPIRUN", "mpirun")
        cmd = [mpirun, "-np", str(mpi_ranks),
               "--bind-to", "none", "--oversubscribe",
               colt_exe, config_path]
    else:
        cmd = [colt_exe, config_path]

    if verbose:
        print(f"[RUN] {' '.join(cmd)}")

    result = subprocess.run(cmd, env=env, stderr=subprocess.PIPE)

    if result.returncode != 0:
        stderr_text = result.stderr.decode("utf-8", errors="replace") if result.stderr else ""
        # Check if this is a known-skip condition
        for pattern in _COLT_SKIP_PATTERNS:
            if pattern in stderr_text:
                raise ColtSkipError(f"COLT skip: {pattern}")
        raise RuntimeError(f"COLT failed with return code {result.returncode}: {stderr_text[:500]}")

    return result


class ColtDaemon:
    """Persistent COLT daemon process — eliminates MPI_Init overhead per halo.

    The daemon keeps a single COLT process alive and dispatches jobs via
    stdin (config paths) / stderr (protocol: READY, DONE, ERROR:msg).

    Usage:
        daemon = ColtDaemon(colt_exe, env=env)
        daemon.start()
        result = daemon.run(config_path)  # "DONE" or raises
        daemon.stop()

    Or as context manager:
        with ColtDaemon(colt_exe, env=env) as daemon:
            daemon.run(config_path)
    """

    def __init__(self, colt_exe: str = COLT_EXE, env: dict = None,
                 timeout: float = 600.0):
        self.colt_exe = colt_exe
        self.env = env
        self.timeout = timeout
        self._proc = None

    def start(self):
        """Start the daemon process and wait for READY."""
        import threading
        import queue

        self._proc = subprocess.Popen(
            [self.colt_exe, "--daemon"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,  # unused (MPI redirects cout to stderr)
            stderr=subprocess.PIPE,
            env=self.env,
        )
        # Read stderr in a background thread to avoid blocking
        self._stderr_queue = queue.Queue()
        self._stderr_thread = threading.Thread(
            target=self._read_stderr, daemon=True)
        self._stderr_thread.start()

        # Wait for READY
        status = self._wait_protocol(timeout=30.0)
        if status != "READY":
            self.stop()
            raise RuntimeError(f"COLT daemon failed to start: got '{status}'")

    def _read_stderr(self):
        """Background thread: read stderr lines into queue."""
        for raw_line in self._proc.stderr:
            line = raw_line.decode("utf-8", errors="replace").rstrip("\n\r")
            self._stderr_queue.put(line)
        self._stderr_queue.put(None)  # Sentinel for EOF

    def _wait_protocol(self, timeout: float = None):
        """Wait for next protocol line (READY/DONE/ERROR:...) from stderr.

        Skips non-protocol lines (verbose COLT output).
        """
        import time
        deadline = time.time() + (timeout or self.timeout)
        while time.time() < deadline:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            try:
                line = self._stderr_queue.get(timeout=min(remaining, 1.0))
            except Exception:  # queue.Empty
                # Check if process died
                if self._proc.poll() is not None:
                    return f"ERROR:daemon exited with code {self._proc.returncode}"
                continue
            if line is None:
                return "ERROR:daemon stderr closed unexpectedly"
            # Protocol lines start with READY, DONE, or ERROR:
            if line in ("READY", "DONE") or line.startswith("ERROR:"):
                return line
            # Otherwise it's verbose output — skip
        return "ERROR:timeout waiting for daemon response"

    def run(self, config_path: str):
        """Submit a config to the daemon and wait for completion.

        Returns "DONE" on success.
        Raises ColtSkipError for known-skip patterns.
        Raises RuntimeError for other errors.
        """
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("COLT daemon is not running")

        # Send config path
        self._proc.stdin.write((config_path + "\n").encode())
        self._proc.stdin.flush()

        # Wait for result
        result = self._wait_protocol()
        if result == "DONE":
            return result
        elif result.startswith("ERROR:"):
            msg = result[6:]
            # Check skip patterns
            for pattern in _COLT_SKIP_PATTERNS:
                if pattern in msg:
                    raise ColtSkipError(f"COLT skip: {pattern}")
            raise RuntimeError(f"COLT daemon error: {msg}")
        else:
            raise RuntimeError(f"Unexpected daemon response: {result}")

    def stop(self):
        """Gracefully stop the daemon."""
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.write(b"EXIT\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
                self._proc.wait()
        self._proc = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    @property
    def is_alive(self):
        return self._proc is not None and self._proc.poll() is None


def process_halo(snap: int, entry: dict, output_dir: str,
                 config_dir: str, colt_exe: str, verbose: bool = True,
                 env: dict = None):
    """Process a single halo: generate config and run COLT."""
    gid = entry["gid"]
    ic_file = entry["ic_path"]
    Lx, Ly, Lz = entry["Lx"], entry["Ly"], entry["Lz"]
    flag = entry.get("flag", "ok")

    if flag not in ("ok", "stable_plateau"):
        print(f"[WARN] gid={gid}: L_flag={flag}, using fallback L=[{Lx},{Ly},{Lz}]")

    # Check for IC file
    if not os.path.exists(ic_file):
        print(f"[SKIP] IC file not found: {ic_file}")
        return None

    # Check if output already exists
    output_file = os.path.join(output_dir, f"ion_{snap:03d}_g{gid}.hdf5")
    if os.path.exists(output_file):
        print(f"[SKIP] Output already exists: {output_file}")
        return output_file

    # Generate config with angular momentum orientation
    config_path = generate_colt_config(
        snap, gid, ic_file, output_dir, config_dir, Lx, Ly, Lz)
    if verbose:
        print(f"[CONFIG] {config_path}")
        print(f"[L_hat] [{Lx:.6f}, {Ly:.6f}, {Lz:.6f}]")

    # Run COLT
    run_colt(config_path, colt_exe, verbose=verbose, env=env)

    # Verify output
    if os.path.exists(output_file):
        print(f"[OK] {output_file}")
        return output_file
    else:
        raise RuntimeError(f"COLT completed but output not found: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Run COLT radiative transfer")
    parser.add_argument("--snap", type=int, required=True, help="Snapshot number")
    parser.add_argument("--gid", type=int, default=None, help="Single halo GID")
    parser.add_argument("--task-id", type=int, default=None,
                        help="Task ID for round-robin assignment (0-indexed)")
    parser.add_argument("--num-tasks", type=int, default=None,
                        help="Total number of tasks for round-robin assignment")
    parser.add_argument("--n-parallel", type=int, default=1,
                        help="Number of parallel COLT processes per task (default: 1)")
    parser.add_argument("--start-idx", type=int, default=None,
                        help="[DEPRECATED] Start index in runlist")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="[DEPRECATED] End index in runlist")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--config-dir", type=str, default=CONFIG_DIR)
    parser.add_argument("--tables-dir", type=str, default=TABLES_DIR)
    parser.add_argument("--colt-exe", type=str, default=COLT_EXE)
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()

    snap = args.snap

    # Read runlist with L data (auto-detects filtered runlist from step2b)
    entries = read_runlist_L(snap, args.tables_dir)
    print(f"[INFO] snap={snap}: {len(entries)} halos in runlist")

    # Determine which halos to process
    if args.gid is not None:
        # Find entry for specific gid
        entries_to_process = [e for e in entries if e["gid"] == args.gid]
        if not entries_to_process:
            print(f"[ERROR] gid={args.gid} not found in runlist")
            sys.exit(1)
        print(f"[INFO] Processing single gid={args.gid}")
    elif args.task_id is not None and args.num_tasks is not None:
        # Round-robin assignment for better load balancing
        entries_to_process = [entries[i] for i in range(len(entries))
                             if i % args.num_tasks == args.task_id]
        print(f"[INFO] Round-robin assignment: task {args.task_id}/{args.num_tasks} "
              f"-> {len(entries_to_process)} halos")
    elif args.start_idx is not None:
        # Legacy sequential assignment
        start_idx = args.start_idx
        end_idx = args.end_idx if args.end_idx is not None else len(entries)
        end_idx = min(end_idx, len(entries))
        entries_to_process = entries[start_idx:end_idx]
        print(f"[INFO] Sequential assignment: indices {start_idx} to {end_idx} "
              f"({len(entries_to_process)} halos)")
    else:
        # Process all halos
        entries_to_process = entries
        print(f"[INFO] Processing all {len(entries_to_process)} halos")

    # Pre-create output directories once
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.config_dir, exist_ok=True)
    # spec_Z_age cache dir (must match cached_source_file_Z_age dirname in template)
    os.makedirs("/dev/shm/colt_cache", exist_ok=True)

    # Build environment for COLT subprocesses with adjusted OMP threads
    total_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 64))
    n_parallel = args.n_parallel
    omp_per_colt = max(1, total_cpus // n_parallel)

    colt_env = os.environ.copy()
    colt_env["OMP_NUM_THREADS"] = str(omp_per_colt)
    colt_env["OMPI_MCA_pmix"] = "^pmix3x"

    if n_parallel > 1:
        print(f"[INFO] Parallel COLT: {n_parallel} processes, "
              f"{omp_per_colt} OMP threads each (total CPUs: {total_cpus})")
    else:
        print(f"[INFO] Sequential COLT: {omp_per_colt} OMP threads")

    # Process halos
    n_ok = 0
    n_skip = 0
    n_fail = 0

    n_total = len(entries_to_process)

    if n_parallel <= 1:
        # Sequential mode (backward compatible)
        for i, entry in enumerate(entries_to_process):
            gid = entry["gid"]
            pct = 100.0 * (i + 1) / n_total
            print(f"\n[{i+1}/{n_total} ({pct:.1f}%)] gid={gid}", flush=True)

            try:
                result = process_halo(
                    snap=snap,
                    entry=entry,
                    output_dir=args.output_dir,
                    config_dir=args.config_dir,
                    colt_exe=args.colt_exe,
                    verbose=args.verbose,
                    env=colt_env,
                )

                if result is None:
                    n_skip += 1
                else:
                    n_ok += 1

            except Exception as e:
                n_fail += 1
                print(f"[FAIL] gid={gid}: {e}")
                if args.verbose:
                    import traceback
                    traceback.print_exc()
    else:
        # Parallel mode: run N_PARALLEL COLT processes concurrently
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def _run_one(entry):
            """Wrapper for ThreadPoolExecutor."""
            return entry["gid"], process_halo(
                snap=snap,
                entry=entry,
                output_dir=args.output_dir,
                config_dir=args.config_dir,
                colt_exe=args.colt_exe,
                verbose=args.verbose,
                env=colt_env,
            )

        with ThreadPoolExecutor(max_workers=n_parallel) as executor:
            futures = {executor.submit(_run_one, e): e for e in entries_to_process}
            done_count = 0

            for future in as_completed(futures):
                done_count += 1
                entry = futures[future]
                gid = entry["gid"]
                pct = 100.0 * done_count / n_total
                try:
                    _, result = future.result()
                    if result is None:
                        n_skip += 1
                        print(f"[{done_count}/{n_total} ({pct:.1f}%)] gid={gid} SKIP", flush=True)
                    else:
                        n_ok += 1
                        print(f"[{done_count}/{n_total} ({pct:.1f}%)] gid={gid} OK", flush=True)
                except Exception as e:
                    n_fail += 1
                    print(f"[FAIL] gid={gid}: {e}")
                    if args.verbose:
                        import traceback
                        traceback.print_exc()

    # L flag summary
    from collections import Counter
    flag_counts = Counter(e.get("flag", "ok") for e in entries_to_process)
    n_bad_L = sum(v for k, v in flag_counts.items() if k not in ("ok", "stable_plateau"))
    if n_bad_L > 0:
        print(f"\n[WARN] {n_bad_L} halos had unreliable L (fallback direction):")
        for flag, count in flag_counts.most_common():
            if flag not in ("ok", "stable_plateau"):
                print(f"  {flag}: {count}")

    print(f"\n[DONE] snap={snap}: ok={n_ok}, skip={n_skip}, fail={n_fail}")


if __name__ == "__main__":
    main()
