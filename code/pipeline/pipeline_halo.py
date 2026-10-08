#!/usr/bin/env python3
"""
Streaming per-halo pipeline: build IC -> compute L -> run COLT -> extract -> cleanup

Processes each halo end-to-end, deleting intermediate files (IC, COLT output)
after extracting results into a partial catalog.

Supports parallel processing within each task via --n-parallel (multiprocessing.Pool).
Supports --existing-only mode to only process halos with existing IC files.

Each SLURM task writes its own partial catalog HDF5 and done log.
A final merge step combines partial catalogs into ion_{snap}.hdf5.

Usage:
    # Single halo (both DTM configs):
    python pipeline_halo.py --snap 121 --gid 42 --dtm both

    # SLURM array job, both DTM+dustfree in one submission:
    python pipeline_halo.py --snap 121 --task-id 0 --num-tasks 4460 --dtm both

    # Only process halos with existing IC files (when disk is full):
    python pipeline_halo.py --snap 121 --task-id 0 --num-tasks 4460 --existing-only

    # Merge partial catalogs after all tasks complete:
    python pipeline_halo.py --snap 121 --merge --dtm both    # merges dtm + dustfree
    python pipeline_halo.py --snap 121 --merge --dtm auto    # merges dtm only

    # Build public release catalog (after merge):
    python make_public_catalog.py --snap 121
"""

import os
import sys
import glob as glob_mod
import argparse
import traceback
import shutil
import subprocess
import threading
import time

# Ensure HDF5 doesn't use file locking
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import hdf5plugin  # noqa: F401
import h5py

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from pipeline.config import (
        SIMPATH, ICS_DIR, OUTPUT_DIR, CATALOGS_DIR, TABLES_DIR,
        CONFIG_DIR, LOGS_DIR,
        COLT_EXE, COLT_TEMPLATE,
        RMAX_FACTOR, BIN_EDGES_EV,
        MASSIVE_MSTAR_THRESHOLD, MIN_STARS,
        BPASS_FILE, DUST_MODEL,
        dtm_formula, get_dtm_label,
        get_catalogs_subdir, get_done_log_dir, get_simpath, get_ic_path,
    )
except ImportError:
    from config import (
        SIMPATH, ICS_DIR, OUTPUT_DIR, CATALOGS_DIR, TABLES_DIR,
        CONFIG_DIR, LOGS_DIR,
        COLT_EXE, COLT_TEMPLATE,
        RMAX_FACTOR, BIN_EDGES_EV,
        MASSIVE_MSTAR_THRESHOLD, MIN_STARS,
        BPASS_FILE, DUST_MODEL,
        dtm_formula, get_dtm_label,
        get_catalogs_subdir, get_done_log_dir, get_simpath, get_ic_path,
    )

# Import worker functions from existing pipeline modules
from build_ics import build_ic_for_halo, _has_stars_in_emission_sphere
from compute_L import compute_L_for_halo
from run_colt import generate_colt_config, run_colt, ColtSkipError, ColtDaemon
from merge_catalog import extract_colt_output, get_halo_properties, get_simulation_attrs

# Persistent HDF5 reader for I/O optimization
from thesan_python.snapshot import SnapReader
from thesan_python.colt_thesan import _get_cosmology_and_units


# A pipeline owns its cache; sibling Slurm tasks must not copy or remove it.
SHM_CACHE_DIR = f"/dev/shm/colt_cache_{os.getpid()}"

# Empty array sentinel for _gid_in_sorted default argument
_EMPTY_ARR = np.array([], dtype=np.int64)


# =============================================================================
# /dev/shm caching for BPASS & dust model files
# =============================================================================

def cache_to_shm(src_path):
    """Copy a file to /dev/shm cache. Returns the cached path.

    Also registers a per-PID lock so cleanup_shm() knows other tasks are
    still using the cache.
    """
    os.makedirs(SHM_CACHE_DIR, exist_ok=True)
    dst_path = os.path.join(SHM_CACHE_DIR, os.path.basename(src_path))
    if not os.path.exists(dst_path):
        shutil.copy2(src_path, dst_path)
        print(f"[SHM] Cached {src_path} -> {dst_path}")
    else:
        print(f"[SHM] Already cached: {dst_path}")
    # Register lock for this PID
    lock_dir = os.path.join(SHM_CACHE_DIR, ".locks")
    os.makedirs(lock_dir, exist_ok=True)
    pid_file = os.path.join(lock_dir, f"pid_{os.getpid()}")
    if not os.path.exists(pid_file):
        with open(pid_file, "w") as f:
            f.write(str(os.getpid()))
    return dst_path


def cleanup_shm():
    """Remove /dev/shm cache directory.

    NOTE: Multiple SLURM tasks on the same node share /dev/shm.  Do NOT
    remove the cache while sibling tasks may still be running — they will
    crash when COLT tries to open the cached BPASS / dust-model file.
    We therefore only clean up if no other pipeline tasks are running on
    this node (checked via a simple lock-file count).
    """
    lock_dir = os.path.join(SHM_CACHE_DIR, ".locks")
    pid_file = os.path.join(lock_dir, f"pid_{os.getpid()}")
    # Remove our own lock
    try:
        os.remove(pid_file)
    except OSError:
        pass
    # Count remaining locks (other tasks still running)
    try:
        remaining = [f for f in os.listdir(lock_dir) if f.startswith("pid_")]
    except OSError:
        remaining = []
    if not remaining:
        if os.path.exists(SHM_CACHE_DIR):
            shutil.rmtree(SHM_CACHE_DIR, ignore_errors=True)
            print(f"[SHM] Cleaned up {SHM_CACHE_DIR}")
    else:
        print(f"[SHM] Skipping cleanup: {len(remaining)} sibling tasks still running")


# =============================================================================
# Runlist reading
# =============================================================================

def read_runlist(snap, tables_dir):
    """Read step1 runlist, return list of gids passing MIN_STARS filter.

    Prefers binary .npy file for fast loading (~0.1s vs ~60s for 37M-entry TSV).
    Generate .npy with: np.save(npy_path, np.array(gids, dtype=np.int64))
    """
    # Fast path: pre-computed numpy binary (avoids 827MB TSV Lustre contention)
    npy_path = os.path.join(tables_dir, f"runlist_snap{snap:03d}.npy")
    if os.path.exists(npy_path):
        gids = np.load(npy_path).tolist()
        print(f"[INFO] Runlist: loaded {len(gids):,} GIDs from .npy (fast path)")
        return gids

    # Slow path: parse TSV line-by-line
    path = os.path.join(tables_dir, f"runlist_snap{snap:03d}.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Runlist not found: {path}")
    gids = []
    n_filtered = 0
    with open(path, "r") as f:
        f.readline()  # skip header
        for line in f:
            parts = line.strip().split("\t")
            if parts:
                try:
                    gid = int(parts[0])
                    n_stars = int(parts[2]) if len(parts) > 2 else 0
                    if n_stars >= MIN_STARS:
                        gids.append(gid)
                    else:
                        n_filtered += 1
                except ValueError:
                    continue
    if n_filtered > 0:
        print(f"[INFO] Runlist: filtered {n_filtered:,} halos with n_stars < {MIN_STARS}")
    return gids


# =============================================================================
# Done log (per-task)
# =============================================================================

def load_done_gids(snap, tables_dir, fail_retry_limit=3):
    """Load all done gids from all per-task done logs (legacy, uses default dir)."""
    done_dir = os.path.join(tables_dir, "done_logs_pipeline")
    return load_done_gids_from_dir(done_dir, snap, fail_retry_limit=fail_retry_limit)


def load_done_gids_from_dir(done_dir, snap, fail_retry_limit=3, retry_skip=False):
    """Load all done gids from a specific done-log directory.

    A gid is considered done (and filtered out from processing) if any of:
      - it has any 'ok' entry, OR
      - it has any 'skip' entry (prescreen criteria are deterministic in
        production code; retrying skip burns compute without ever changing
        the outcome). Pass retry_skip=True to restore the old retry-skip
        behavior (useful if prescreen criteria changed mid-run).
      - it has any 'fail' entry classified as structural (deterministic crash:
        colt non-killed exit, output_missing, extract_fail) — same input
        always crashes the same way, no point retrying.
      - it has been logged 'fail' (environmental: yaml_badfile, errno:*, kill
        signals -9/-15, unknown legacy fails with no reason) >= fail_retry_limit
        times — gives transient/env-bug-related fails a few chances.
    """
    done_gids = set()
    env_fail_counts = {}
    struct_fail_gids = set()
    for f in glob_mod.glob(os.path.join(done_dir, f"done_snap{snap:03d}_*.tsv")):
        with open(f, "r") as fh:
            fh.readline()  # skip header
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                try:
                    gid = int(parts[0])
                except ValueError:
                    continue
                status = parts[1]
                reason = parts[2] if len(parts) >= 3 else ""
                if status == "ok":
                    done_gids.add(gid)
                elif status == "skip" and not retry_skip:
                    done_gids.add(gid)
                elif status == "fail":
                    if _is_structural_reason(reason):
                        struct_fail_gids.add(gid)
                    else:
                        env_fail_counts[gid] = env_fail_counts.get(gid, 0) + 1
    # Structural fails: 1 strike → done (deterministic crash)
    new_struct = struct_fail_gids - done_gids
    if new_struct:
        done_gids.update(new_struct)
        print(f"[INFO] {len(new_struct)} gids with a structural fail "
              f"treated as done (deterministic crash, no retry)", flush=True)
    # Environmental/legacy fails: retry up to limit
    if env_fail_counts and fail_retry_limit > 0:
        give_up = [g for g, n in env_fail_counts.items()
                   if n >= fail_retry_limit and g not in done_gids]
        if give_up:
            done_gids.update(give_up)
            print(f"[INFO] {len(give_up)} gids with >={fail_retry_limit} "
                  f"environmental fails treated as done", flush=True)
    return done_gids


def load_done_gids_arr(done_dir, snap, fail_retry_limit=3, retry_skip=False):
    """Memory-efficient numpy version of load_done_gids_from_dir.
    Returns sorted unique int64 array of done gids (ok + skip + structural fail
    + env fails >= fail_retry_limit). See load_done_gids_from_dir for semantics."""
    chunks = []
    env_fail_counts = {}
    struct_fails = []
    for f in glob_mod.glob(os.path.join(done_dir, f"done_snap{snap:03d}_*.tsv")):
        chunk = []
        with open(f, "r") as fh:
            fh.readline()  # skip header
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                try:
                    gid = int(parts[0])
                except ValueError:
                    continue
                status = parts[1]
                reason = parts[2] if len(parts) >= 3 else ""
                if status == "ok" or (status == "skip" and not retry_skip):
                    chunk.append(gid)
                elif status == "fail":
                    if _is_structural_reason(reason):
                        struct_fails.append(gid)
                    else:
                        env_fail_counts[gid] = env_fail_counts.get(gid, 0) + 1
        if chunk:
            chunks.append(np.array(chunk, dtype=np.int64))
    if struct_fails:
        chunks.append(np.array(struct_fails, dtype=np.int64))
    if env_fail_counts and fail_retry_limit > 0:
        give_up = [g for g, n in env_fail_counts.items() if n >= fail_retry_limit]
        if give_up:
            chunks.append(np.array(give_up, dtype=np.int64))
    if chunks:
        return np.unique(np.concatenate(chunks))
    return np.array([], dtype=np.int64)


def load_partial_gids(partial_dir):
    """Load sorted unique GIDs from all partial catalog files in a directory.

    Returns a sorted numpy int64 array suitable for binary search
    (np.searchsorted).  Memory usage: ~8 bytes per unique GID (~16-24 MB
    for typical runs with 2-3M unique halos).
    """
    arrays = []
    for f in sorted(glob_mod.glob(os.path.join(partial_dir, "partial_*.hdf5"))):
        try:
            with h5py.File(f, "r") as hf:
                if "gid" in hf:
                    arrays.append(hf["gid"][:])
        except Exception:
            pass
    if arrays:
        return np.unique(np.concatenate(arrays))
    return np.array([], dtype=np.int64)


def _gid_in_sorted(gid, arr):
    """O(log n) check if gid exists in a sorted numpy array."""
    if len(arr) == 0:
        return False
    idx = np.searchsorted(arr, gid)
    return idx < len(arr) and arr[idx] == gid


# ---- Multiprocessing worker state (module-level for fork inheritance) ----
# Set by main process before Pool creation; inherited by workers via fork COW.
_mp_state = {}


def _mp_worker_init(simpath, snap_num, use_daemon, colt_exe, colt_env):
    """Called once per worker process to create independent HDF5 handles."""
    _mp_state['reader'] = SnapReader(simpath, snap_num)
    _mp_state['daemon'] = None
    if use_daemon:
        try:
            d = ColtDaemon(colt_exe=colt_exe, env=colt_env, timeout=600.0)
            d.start()
            _mp_state['daemon'] = d
        except Exception:
            pass


def _mp_process_halo(gid):
    """Worker: process one halo, return (gid, {label: (status, data)}, reason).

    `reason` is the classified fail reason recorded by process_one_halo /
    process_one_halo_multi_dtm into the worker-process-local _fail_reasons
    dict; we pop it here so the main process can write it to the done-log
    (the dict can't cross process boundaries with multiprocessing.Pool).
    """
    reader = _mp_state['reader']
    daemon = _mp_state['daemon']
    common_kwargs = _mp_state['common_kwargs']
    dtm_configs = _mp_state['dtm_configs']
    dtm_mode = _mp_state['dtm_mode']
    partial_gids = _mp_state.get('partial_gids', {})

    try:
        if dtm_mode == "both":
            labels_needed = [
                (v, l) for v, l in dtm_configs
                if not _gid_in_sorted(gid, partial_gids.get(l, _EMPTY_ARR))
            ]
            if not labels_needed:
                label_results = {l: ("skip", None) for _, l in dtm_configs}
            elif len(labels_needed) < len(dtm_configs):
                label_results = process_one_halo_multi_dtm(
                    gid=gid, dtm_configs=labels_needed,
                    reader=reader, daemon=daemon, **common_kwargs)
                for _, l in dtm_configs:
                    if l not in label_results:
                        label_results[l] = ("existing", None)
            else:
                label_results = process_one_halo_multi_dtm(
                    gid=gid, dtm_configs=dtm_configs,
                    reader=reader, daemon=daemon, **common_kwargs)
        else:
            dtm_val, dtm_label = dtm_configs[0]
            status, data = process_one_halo(
                gid=gid, dust_to_metal=dtm_val,
                reader=reader, daemon=daemon, **common_kwargs)
            label_results = {dtm_label: (status, data)}
    except Exception as e:
        _record_fail_reason(gid, _classify_fail_reason(e))
        dtm_labels_list = [l for _, l in dtm_configs]
        label_results = {label: ("fail", None) for label in dtm_labels_list}
        print(f"  [UNEXPECTED] gid={gid}: {e}")
        traceback.print_exc()

    # Drain the worker-local _fail_reasons entry for this gid so the main
    # process can write it to the done-log; this dict can't cross process
    # boundaries with multiprocessing.Pool.
    reason = _pop_fail_reason(gid)
    return (gid, label_results, reason)


# =============================================================================
# Failure-reason tracking: classify exceptions into short codes so done-log
# entries carry "why it failed", enabling structural-vs-environmental fail
# distinction in load_done_gids_from_dir (instead of pure count heuristic).
# =============================================================================

_fail_reasons = {}                         # gid -> reason str (set in except, popped at write)
_fail_reasons_lock = threading.Lock()

# Reasons that mean "this halo deterministically crashes COLT" — same input,
# same crash, every run. Don't retry. SIGKILL/-9 and SIGTERM/-15 are EXCLUDED
# (those are external kills: OOM, time-limit, user scancel — environmental).
_STRUCTURAL_REASON_CODES = frozenset([
    "output_missing",     # COLT exited 0 but produced no output (corrupt halo data)
    "extract_fail",       # Output exists but extract_colt_output crashed
])
# Plus any colt_rc:N where N != -9, -15 (SIGKILL/SIGTERM are environmental)
_ENV_RC = frozenset(["-9", "-15"])

def _classify_fail_reason(exc):
    """Map a caught exception to a short reason code stored in done-log."""
    if isinstance(exc, FileNotFoundError):
        return f"errno:{exc.errno or 2}"
    msg = str(exc)
    if "YAML::BadFile" in msg or "bad file" in msg.lower():
        return "yaml_badfile"
    import re
    m = re.search(r"return code (-?\d+)", msg)
    if m:
        return f"colt_rc:{m.group(1)}"
    return type(exc).__name__

def _is_structural_reason(reason):
    """Whether a fail reason indicates a deterministic crash (don't retry)."""
    if not reason:
        return False
    if reason in _STRUCTURAL_REASON_CODES:
        return True
    if reason.startswith("colt_rc:"):
        return reason.split(":", 1)[1] not in _ENV_RC
    if reason == "output_missing" or reason == "extract_fail":
        return True
    return False

def _record_fail_reason(gid, reason):
    with _fail_reasons_lock:
        _fail_reasons[gid] = reason

def _pop_fail_reason(gid):
    with _fail_reasons_lock:
        return _fail_reasons.pop(gid, "")


class DoneLog:
    """Thread-safe per-task done log writer.

    Format: gid<tab>status[<tab>reason]\\n
    The reason column was added 2026-05-28. Legacy 2-col entries are still
    supported by readers; new fail entries record a short reason (errno:N,
    colt_rc:N, yaml_badfile, ...) to enable structural-vs-environmental
    classification in load_done_gids_from_dir."""

    def __init__(self, snap, task_id, tables_dir=None, done_dir=None, array_job=None):
        if done_dir is None:
            done_dir = os.path.join(tables_dir, "done_logs_pipeline")
        os.makedirs(done_dir, exist_ok=True)
        # Including the SLURM array job ID in the filename prevents collisions
        # between concurrent or sequential array submissions reusing the same
        # effective task_id (which would otherwise share / overwrite each
        # other's done-log file).
        if array_job:
            suffix = f"{array_job}_{task_id:04d}"
        else:
            suffix = f"{task_id:04d}"
        self.path = os.path.join(done_dir, f"done_snap{snap:03d}_{suffix}.tsv")
        if not os.path.exists(self.path):
            with open(self.path, "w") as f:
                f.write("gid\tstatus\treason\n")
        self._fp = open(self.path, "a")
        self._lock = threading.Lock()

    def write(self, gid, status, reason=""):
        with self._lock:
            if reason:
                self._fp.write(f"{gid}\t{status}\t{reason}\n")
            else:
                self._fp.write(f"{gid}\t{status}\n")
            self._fp.flush()

    def close(self):
        self._fp.close()


# =============================================================================
# IC file lookup
# =============================================================================

def find_existing_ic(snap, gid, ics_dir):
    """Find existing IC file in snap subdir. Returns path or None."""
    ic_path = get_ic_path(ics_dir, snap, gid)
    return ic_path if os.path.exists(ic_path) else None


def _try_remove_ic(ic_path, ics_dir):
    """Delete IC file only if it's in the managed ics_dir. Silently skip legacy pool files."""
    if os.path.exists(ic_path) and os.path.abspath(ic_path).startswith(
            os.path.abspath(ics_dir) + os.sep):
        try:
            os.remove(ic_path)
        except OSError:
            pass


# =============================================================================
# Per-halo streaming pipeline
# =============================================================================

def _run_colt_step(snap, gid, ic_path, output_dir, config_dir,
                   colt_exe, colt_env, dust_model, source_file,
                   massive_colt_sem, massive_colt_env, massive_mpi_ranks,
                   dust_to_metal, verbose,
                   massive, Lx, Ly, Lz, L_flag, n_particles,
                   manage_output_dir=True, daemon=None):
    """
    Run COLT + extract results for one DTM config.
    Does NOT delete IC — caller is responsible.
    Returns (status, result_dict): status is 'ok' or 'fail'.

    manage_output_dir: if False, caller manages the output directory lifecycle.
        The function will still makedirs (idempotent) but won't rmtree on
        entry or on success.  On failure it still cleans up for safety.
    """
    # Include PID to prevent cross-task race conditions during work-stealing
    halo_output_dir = os.path.join(output_dir, f"tmp_g{gid}_{os.getpid()}")
    if manage_output_dir:
        # Remove any stale dir from a previous preempted run before starting fresh
        shutil.rmtree(halo_output_dir, ignore_errors=True)
    os.makedirs(halo_output_dir, exist_ok=True)

    try:
        config_path = generate_colt_config(
            snap, gid, ic_path, halo_output_dir, config_dir, Lx, Ly, Lz,
            massive=massive, dust_to_metal=dust_to_metal,
            source_file=source_file, dust_model=dust_model)
        if massive and massive_colt_env is not None:
            omp = massive_colt_env.get("OMP_NUM_THREADS", "?")
            if verbose:
                lbl = f"MPI={massive_mpi_ranks} x OMP={omp}" if massive_mpi_ranks > 1 else f"OMP={omp}"
                print(f"  [COLT] gid={gid}: massive ({lbl})")

            def _run_massive():
                run_colt(config_path, colt_exe, verbose=verbose,
                         env=massive_colt_env, mpi_ranks=massive_mpi_ranks)

            if massive_colt_sem is not None:
                with massive_colt_sem:
                    _run_massive()
            else:
                _run_massive()
        else:
            if daemon is not None and daemon.is_alive:
                daemon.run(config_path)
            else:
                run_colt(config_path, colt_exe, verbose=verbose, env=colt_env)
    except ColtSkipError as e:
        # Known-skip: zero photon rate, etc. → treat as skip (f_esc=0)
        if verbose:
            print(f"  [COLT SKIP] gid={gid}: {e}")
        if manage_output_dir:
            shutil.rmtree(halo_output_dir, ignore_errors=True)
        cfg = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")
        if os.path.exists(cfg):
            os.remove(cfg)
        return "skip", None
    except Exception as e:
        _record_fail_reason(gid, _classify_fail_reason(e))
        if verbose:
            print(f"  [COLT FAIL] gid={gid}: {e}")
        if manage_output_dir:
            shutil.rmtree(halo_output_dir, ignore_errors=True)
        cfg = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")
        if os.path.exists(cfg):
            os.remove(cfg)
        return "fail", None

    # Extract results
    colt_output = os.path.join(halo_output_dir, f"ion_{snap:03d}_g{gid}.hdf5")
    if not os.path.exists(colt_output):
        _record_fail_reason(gid, "output_missing")
        if verbose:
            print(f"  [WARN] COLT output not found: {colt_output}")
        if manage_output_dir:
            shutil.rmtree(halo_output_dir, ignore_errors=True)
        cfg = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")
        if os.path.exists(cfg):
            os.remove(cfg)
        return "fail", None

    try:
        colt_data = extract_colt_output(colt_output, ic_file=ic_path)
        if verbose:
            for bk in ["bin_L", "bin_Ndot", "bin_f_esc", "bin_l_abs", "bin_edges_eV"]:
                if bk in colt_data and isinstance(colt_data[bk], np.ndarray):
                    print(f"  [DEBUG] {bk}: shape={colt_data[bk].shape}")
    except Exception as e:
        _record_fail_reason(gid, "extract_fail")
        if verbose:
            print(f"  [EXTRACT FAIL] gid={gid}: {e}")
        if manage_output_dir:
            shutil.rmtree(halo_output_dir, ignore_errors=True)
        cfg = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")
        if os.path.exists(cfg):
            os.remove(cfg)
        return "fail", None

    # Add L and particle info
    colt_data["Lx"] = Lx
    colt_data["Ly"] = Ly
    colt_data["Lz"] = Lz
    colt_data["L_flag"] = L_flag
    colt_data["n_particles"] = n_particles
    colt_data["_massive"] = massive
    if "radial_avg" in colt_data:
        colt_data["n_radial_avg_pixels"] = len(colt_data["radial_avg"])

    # Cleanup COLT output dir and config
    if manage_output_dir:
        shutil.rmtree(halo_output_dir, ignore_errors=True)
    else:
        # Caller manages the dir; just remove the output file so the next
        # DTM run won't hit H5F_ACC_EXCL on the existing file.
        try:
            os.remove(colt_output)
        except OSError:
            pass
    cfg = os.path.join(config_dir, f"config_{snap:03d}_g{gid}.yaml")
    if os.path.exists(cfg):
        os.remove(cfg)

    if verbose:
        print(f"  [OK] gid={gid} dtm={dust_to_metal:.4f}: f_esc={colt_data.get('f_esc', 0):.4f}")

    return "ok", colt_data


def _build_ic_step(snap, gid, simpath, ics_dir, rmax_factor,
                   existing_only, keep_ics, verbose, reader=None):
    """
    Build or find IC for a halo.
    Returns (ic_path, status) where status is None (success), 'skip', or 'fail'.
    Also returns (m_stars_msun, n_particles) read from the IC.
    """
    if existing_only:
        ic_path = find_existing_ic(snap, gid, ics_dir)
        if ic_path is None:
            return None, "skip", 0.0, 0
        if not _has_stars_in_emission_sphere(ic_path):
            if verbose:
                print(f"  [SKIP] No stars in emission sphere, deleting: {ic_path}")
            if not keep_ics:
                _try_remove_ic(ic_path, ics_dir)
            return None, "skip", 0.0, 0
    else:
        ic_path = find_existing_ic(snap, gid, ics_dir)
        if ic_path is None:
            try:
                result_path = build_ic_for_halo(
                    simpath, snap, gid, ics_dir, rmax_factor,
                    verbose=verbose, reader=reader)
            except Exception as e:
                if verbose:
                    print(f"  [BUILD_IC FAIL] gid={gid}: {e}")
                return None, "fail", 0.0, 0
            if result_path is None:
                return None, "skip", 0.0, 0
            ic_path = result_path

    # Read particle count and stellar mass from IC
    try:
        with h5py.File(ic_path, "r") as f:
            n_particles = int(f.attrs.get("n_gas", 0)) + int(f.attrs.get("n_stars", 0))
            if "m_star" in f and "r_star" in f:
                r_box = float(f.attrs["r_box"])
                r200 = r_box / rmax_factor
                r_star = f["r_star"][:]
                dist = np.linalg.norm(r_star, axis=1)
                mask = dist <= r200
                m_stars_msun = float(np.sum(f["m_star"][:][mask]))
            else:
                m_stars_msun = 0.0
    except Exception as _ic_exc:
        if verbose:
            print(f"  [IC_READ_WARN] gid={gid}: {_ic_exc}")
        n_particles = 0
        m_stars_msun = 0.0

    return ic_path, None, m_stars_msun, n_particles


def process_one_halo(snap, gid, simpath, ics_dir, output_dir, config_dir,
                     colt_exe, rmax_factor, basepath, colt_env,
                     existing_only=False, verbose=True,
                     source_file=None, dust_model=None,
                     massive_colt_sem=None, massive_colt_env=None,
                     massive_mpi_ranks=0,
                     dust_to_metal=0.0, keep_ics=False, reader=None,
                     force_detailed_output=False,
                     daemon=None):
    """
    Full pipeline for a single halo (single DTM config):
      1. Build IC (or find existing)
      2. Compute angular momentum L
      3. Run COLT
      4. Extract results
      5. Delete intermediates (COLT output; IC only if not keep_ics)

    Returns:
        (status, result_dict) where status is 'ok', 'skip', or 'fail'
    """
    # --- Step 1: Get IC ---
    ic_path, ic_status, m_stars_msun, n_particles = _build_ic_step(
        snap, gid, simpath, ics_dir, rmax_factor, existing_only, keep_ics, verbose,
        reader=reader)
    if ic_status is not None:
        return ic_status, None

    # --- Step 2: Determine full-output flag; compute L when physically massive ---
    massive = m_stars_msun >= MASSIVE_MSTAR_THRESHOLD
    detailed_output = massive or force_detailed_output
    if massive:
        if verbose:
            print(f"  [MASSIVE] gid={gid}: M_star={m_stars_msun:.2e} Msun -> computing L + full bin output")
        Lx, Ly, Lz, L_flag = compute_L_for_halo(gid, snap, simpath)
    elif force_detailed_output:
        if verbose:
            print(f"  [DETAIL] gid={gid}: forced map/mu output for supplement sample")
        Lx, Ly, Lz, L_flag = 0.0, 0.0, 1.0, "forced_detailed"
    else:
        Lx, Ly, Lz, L_flag = 0.0, 0.0, 1.0, "skipped"

    # --- Steps 3-4: Run COLT + extract ---
    status, colt_data = _run_colt_step(
        snap=snap, gid=gid, ic_path=ic_path,
        output_dir=output_dir, config_dir=config_dir,
        colt_exe=colt_exe, colt_env=colt_env,
        dust_model=dust_model, source_file=source_file,
        massive_colt_sem=massive_colt_sem,
        massive_colt_env=massive_colt_env,
        massive_mpi_ranks=massive_mpi_ranks,
        dust_to_metal=dust_to_metal, verbose=verbose,
        massive=detailed_output, Lx=Lx, Ly=Ly, Lz=Lz,
        L_flag=L_flag, n_particles=n_particles,
        daemon=daemon,
    )

    # --- Step 5: Delete IC ---
    if not keep_ics:
        _try_remove_ic(ic_path, ics_dir)

    return status, colt_data


def process_one_halo_multi_dtm(snap, gid, simpath, ics_dir, output_dir, config_dir,
                                colt_exe, rmax_factor, basepath, colt_env,
                                dtm_configs,
                                existing_only=False, verbose=True,
                                source_file=None, dust_model=None,
                                massive_colt_sem=None, massive_colt_env=None,
                                massive_mpi_ranks=0, keep_ics=False, reader=None,
                                force_detailed_output=False,
                                daemon=None):
    """
    Build IC once, then run COLT for each (dtm_val, dtm_label) in dtm_configs.
    IC is deleted after all COLT runs complete (unless keep_ics).

    Returns:
        dict {dtm_label: (status, result_dict)}
        If IC fails/skips, all labels get that status.
    """
    # --- Step 1: Get IC ---
    ic_path, ic_status, m_stars_msun, n_particles = _build_ic_step(
        snap, gid, simpath, ics_dir, rmax_factor, existing_only, keep_ics, verbose,
        reader=reader)
    if ic_status is not None:
        return {label: (ic_status, None) for _, label in dtm_configs}

    # --- Step 2: Determine full-output flag; compute L once (shared across DTM runs) ---
    massive = m_stars_msun >= MASSIVE_MSTAR_THRESHOLD
    detailed_output = massive or force_detailed_output
    if massive:
        if verbose:
            print(f"  [MASSIVE] gid={gid}: M_star={m_stars_msun:.2e} Msun -> computing L + full bin output")
        Lx, Ly, Lz, L_flag = compute_L_for_halo(gid, snap, simpath)
    elif force_detailed_output:
        if verbose:
            print(f"  [DETAIL] gid={gid}: forced map/mu output for supplement sample")
        Lx, Ly, Lz, L_flag = 0.0, 0.0, 1.0, "forced_detailed"
    else:
        Lx, Ly, Lz, L_flag = 0.0, 0.0, 1.0, "skipped"

    # --- Step 3: Run COLT for each DTM config sequentially ---
    # Create the output dir once and reuse across DTM runs to avoid rapid
    # rmtree→makedirs cycles that trigger Lustre/GPFS metadata contention
    # when hundreds of tasks run concurrently.
    # Include PID to prevent race conditions: work-stealing can cause multiple
    # tasks to process the same GID concurrently, and without PID the second
    # task's rmtree deletes the directory while the first task's COLT is running.
    halo_output_dir = os.path.join(output_dir, f"tmp_g{gid}_{os.getpid()}")
    shutil.rmtree(halo_output_dir, ignore_errors=True)
    os.makedirs(halo_output_dir, exist_ok=True)

    results_by_label = {}
    for dtm_val, dtm_label in dtm_configs:
        if verbose:
            print(f"  [DTM] gid={gid}: running dtm={dtm_val:.4f} ({dtm_label})")
        status, data = _run_colt_step(
            snap=snap, gid=gid, ic_path=ic_path,
            output_dir=output_dir, config_dir=config_dir,
            colt_exe=colt_exe, colt_env=colt_env,
            dust_model=dust_model, source_file=source_file,
            massive_colt_sem=massive_colt_sem,
            massive_colt_env=massive_colt_env,
            massive_mpi_ranks=massive_mpi_ranks,
            dust_to_metal=dtm_val, verbose=verbose,
            massive=detailed_output, Lx=Lx, Ly=Ly, Lz=Lz,
            L_flag=L_flag, n_particles=n_particles,
            manage_output_dir=False,
            daemon=daemon,
        )
        results_by_label[dtm_label] = (status, data)

    # Final cleanup of output dir
    shutil.rmtree(halo_output_dir, ignore_errors=True)

    # --- Step 4: Delete IC after all runs ---
    if not keep_ics:
        _try_remove_ic(ic_path, ics_dir)

    return results_by_label


# =============================================================================
# Partial catalog writer
# =============================================================================

def write_partial_catalog(snap, task_id, results, partial_dir, batch_idx=0):
    """
    Write per-task partial catalog HDF5.

    results: list of (gid, colt_data_dict)
    partial_dir: directory for partial catalog files (already includes DTM label)
    batch_idx: incrementing counter to avoid overwriting previous checkpoints
    """
    if not results:
        return
    os.makedirs(partial_dir, exist_ok=True)

    out_path = os.path.join(partial_dir, f"partial_{task_id:04d}_{batch_idx:06d}.hdf5")

    N = len(results)
    gids = np.array([r[0] for r in results], dtype=np.int64)

    # --- Scalar per-halo fields (all halos) ---
    SCALAR_FIELDS = [
        "L_int", "Ndot_int", "f_esc", "f_esc_HI", "f_esc_HeI", "f_esc_HeII",
        "f_abs", "l_abs", "f_HI", "f_HeI", "f_HeII", "f_src",
    ]
    scalar_arrays = {key: np.zeros(N) for key in SCALAR_FIELDS}
    SCALAR_FIELDS += ["n_radial_avg_pixels"]
    scalar_arrays["n_radial_avg_pixels"] = np.zeros(N, dtype=np.int32)

    # --- Massive halos only: full 31-bin + radial_avg + mu + map ---
    MASSIVE_ARRAY_DIM = {
        "bin_L": 31, "bin_Ndot": 31, "bin_f_esc": 31, "bin_f_abs": 31, "bin_f_src": 31,
        "bin_l_abs": 31, "radial_avg": 100,
    }
    # Variable-length massive fields (mu, mu2, map) — stored separately
    MASSIVE_VAR_FIELDS = ["mu", "mu2", "map"]

    # L_hat and L_flag (all halos)
    L_hat = np.zeros((N, 3))
    L_flag_list = []

    # Massive halos: collect 31-bin + radial_avg + conv with separate gid index
    massive_gid_list = []
    massive_data_list = []  # list of dicts {field: array}

    # Fill arrays
    for i, (gid, data) in enumerate(results):
        for key in SCALAR_FIELDS:
            scalar_arrays[key][i] = data.get(key, 0.0)
        L_hat[i] = [data.get("Lx", 0.0), data.get("Ly", 0.0), data.get("Lz", 0.0)]
        L_flag_list.append(data.get("L_flag", ""))

        # Massive halos get full 31-bin + radial_avg + mu + map
        if data.get("_massive", False):
            entry = {}
            for key, dim in MASSIVE_ARRAY_DIM.items():
                if key in data and isinstance(data[key], np.ndarray):
                    entry[key] = data[key]
            for key in MASSIVE_VAR_FIELDS:
                if key in data and isinstance(data[key], np.ndarray):
                    entry[key] = data[key]
            if entry:
                massive_gid_list.append(gid)
                massive_data_list.append(entry)

    # bin_edges_eV: same for all halos, store once from first halo that has it
    bin_edges_eV = None
    for i, (gid, data) in enumerate(results):
        if bin_edges_eV is None and "bin_edges_eV" in data:
            bin_edges_eV = data["bin_edges_eV"]
            break

    # Dust data (same for all halos, store once from first halo that has it)
    dust_data = {}
    dust_attrs = {}
    for i, (gid, data) in enumerate(results):
        if not dust_data:
            for key in ["dust_kappa", "dust_albedo", "dust_cosine"]:
                if key in data:
                    dust_data[key] = data[key]
            for key in ["dust_attr_dust_to_metal", "dust_attr_f_dust", "dust_attr_f_ion",
                         "dust_attr_helium_fraction", "dust_attr_hydrogen_fraction",
                         "dust_attr_T_sputter"]:
                if key in data:
                    dust_attrs[key] = data[key]
        if dust_data:
            break

    # Stars data (variable-length per halo, stored in separate group)
    stars_gid_list = []
    stars_data_list = []
    for i, (gid, data) in enumerate(results):
        stars = data.get("_stars", {})
        if stars:
            stars_gid_list.append(gid)
            stars_data_list.append(stars)

    with h5py.File(out_path, "w") as f:
        f.create_dataset("gid", data=gids)

        # Scalar fields (all halos)
        for key in SCALAR_FIELDS:
            f.create_dataset(key, data=scalar_arrays[key])

        # L_hat and L_flag (all halos)
        f.create_dataset("L_hat", data=L_hat)
        dt = h5py.string_dtype()
        f.create_dataset("L_flag", data=np.array(L_flag_list, dtype=object), dtype=dt)

        # bin_edges_eV: same for all halos, stored once
        if bin_edges_eV is not None:
            f.create_dataset("bin_edges_eV", data=bin_edges_eV)

        # Massive halos: 31-bin + radial_avg + mu + map (separate gid index)
        if massive_gid_list:
            n_massive = len(massive_gid_list)
            f.create_dataset("massive_gid", data=np.array(massive_gid_list, dtype=np.int64))
            # Fixed-size arrays (31-bin, radial_avg)
            for field, dim in MASSIVE_ARRAY_DIM.items():
                arr = np.zeros((n_massive, dim))
                for j, entry in enumerate(massive_data_list):
                    if field in entry:
                        val = np.asarray(entry[field])
                        if val.shape == (dim,):
                            arr[j] = val
                        else:
                            print(f"[WARN] massive field '{field}': expected shape ({dim},), got {val.shape} — skipping")
                f.create_dataset(field, data=arr)
            # Variable-length arrays (mu, mu2, map) — same size for all halos in a run
            for vfield in MASSIVE_VAR_FIELDS:
                arrays_v = [entry[vfield] for entry in massive_data_list if vfield in entry]
                if arrays_v:
                    stacked = np.stack(arrays_v)  # (n_with_data, dim)
                    f.create_dataset(vfield, data=stacked)

        # Dust model (same for all halos in snapshot, store once)
        if dust_data:
            grp = f.create_group("dust")
            for key, val in dust_data.items():
                grp.create_dataset(key.replace("dust_", ""), data=val)
            for key, val in dust_attrs.items():
                grp.attrs[key.replace("dust_attr_", "")] = val

        # Stars data (flat + offset format for fast merge I/O)
        # Access halo i's data: stars/field[offset[i]:offset[i+1]]
        if stars_data_list:
            stars_grp = f.create_group("stars")
            stars_grp.create_dataset("gid", data=np.array(stars_gid_list, dtype=np.int64))
            star_fields = list(stars_data_list[0].keys())
            nparts = [len(next(iter(sd.values()))) for sd in stars_data_list]
            offsets = np.zeros(len(nparts) + 1, dtype=np.int64)
            np.cumsum(nparts, out=offsets[1:])
            stars_grp.create_dataset("offset", data=offsets)
            for sf in star_fields:
                stars_grp.create_dataset(sf, data=np.concatenate(
                    [sd[sf] for sd in stars_data_list]))
            stars_grp.attrs["format"] = "flat+offset"

    print(f"[PARTIAL] Wrote {N} halos ({len(massive_gid_list)} massive) to {out_path}")


def consolidate_task_partials(partial_dir, task_id):
    """
    Merge all checkpoint partials for one task into a single file.

    Combines partial_{task_id}_{batch_idx}.hdf5 into partial_{task_id}.hdf5,
    then deletes the numbered fragments.  Uses atomic write (tmp -> rename)
    to avoid glob conflicts with merge_partial_catalogs() if interrupted.
    """
    import glob as glob_mod

    pattern = os.path.join(partial_dir, f"partial_{task_id:04d}_*.hdf5")
    fragments = sorted(glob_mod.glob(pattern))

    final_path = os.path.join(partial_dir, f"partial_{task_id:04d}.hdf5")
    existing_consolidated = os.path.exists(final_path)

    if len(fragments) == 0:
        return  # nothing to consolidate
    if len(fragments) == 1 and not existing_consolidated:
        # Single batch file, no existing consolidated — just rename
        os.rename(fragments[0], final_path)
        return

    # Include existing consolidated file in merge if present
    if existing_consolidated:
        fragments = [final_path] + fragments

    tmp_path = final_path + ".tmp"

    # Read all fragments, concatenate, rewrite as single file
    all_gids = []
    all_data = {}  # key -> list of arrays
    all_massive_gids = []
    all_massive_data = {}
    all_stars_gids = []
    all_stars_data = []
    bin_edges_eV = None
    dust_data = None

    SCALAR_FIELDS = [
        "L_int", "Ndot_int", "f_esc", "f_esc_HI", "f_esc_HeI", "f_esc_HeII",
        "f_abs", "l_abs", "f_HI", "f_HeI", "f_HeII", "f_src",
        "n_radial_avg_pixels",
    ]
    MASSIVE_FIELDS = [
        "bin_L", "bin_Ndot", "bin_f_esc", "bin_f_abs", "bin_f_src",
        "bin_l_abs", "radial_avg", "mu", "mu2", "map",
    ]

    for frag in fragments:
        with h5py.File(frag, "r") as f:
            gids = f["gid"][:]
            all_gids.append(gids)
            n = len(gids)

            for ds in SCALAR_FIELDS + ["L_hat"]:
                if ds not in all_data:
                    all_data[ds] = []
                all_data[ds].append(f[ds][:] if ds in f else np.zeros(n))

            if "L_flag" not in all_data:
                all_data["L_flag"] = []
            if "L_flag" in f:
                all_data["L_flag"].extend(
                    [x.decode() if isinstance(x, bytes) else x for x in f["L_flag"][:]])
            else:
                all_data["L_flag"].extend([""] * n)

            if "massive_gid" in f and len(f["massive_gid"]) > 0:
                mg = f["massive_gid"][:]
                all_massive_gids.append(mg)
                for ds in MASSIVE_FIELDS:
                    if ds not in all_massive_data:
                        all_massive_data[ds] = []
                    if ds in f:
                        all_massive_data[ds].append(f[ds][:])

            if "bin_edges_eV" in f and bin_edges_eV is None:
                bin_edges_eV = f["bin_edges_eV"][:]

            if "dust" in f and dust_data is None:
                dust_data = {}
                dg = f["dust"]
                for k in dg.keys():
                    dust_data[k] = dg[k][:]
                dust_data["attrs"] = dict(dg.attrs)

            if "stars" in f and "gid" in f["stars"]:
                sg = f["stars/gid"][:]
                stars_g = f["stars"]
                if "offset" in stars_g:
                    # Flat + offset format
                    offsets = stars_g["offset"][:]
                    star_fields = [k for k in stars_g.keys()
                                   if k not in ("gid", "offset")]
                    for idx in range(len(sg)):
                        s, e = int(offsets[idx]), int(offsets[idx + 1])
                        sdata = {k: stars_g[k][s:e] for k in star_fields}
                        all_stars_gids.append(sg[idx])
                        all_stars_data.append(sdata)
                else:
                    # Legacy per-halo group format
                    for idx in range(len(sg)):
                        if str(idx) not in stars_g:
                            continue
                        sdata = {}
                        grp = stars_g[str(idx)]
                        for k in grp.keys():
                            sdata[k] = grp[k][:]
                        all_stars_gids.append(sg[idx])
                        all_stars_data.append(sdata)

    if not all_gids:
        return

    # Write to temp file first (atomic: tmp -> delete fragments -> rename)
    merged_gids = np.concatenate(all_gids)
    dt = h5py.string_dtype()
    with h5py.File(tmp_path, "w") as f:
        f.create_dataset("gid", data=merged_gids)

        for ds in SCALAR_FIELDS + ["L_hat"]:
            f.create_dataset(ds, data=np.concatenate(all_data[ds]))

        f.create_dataset("L_flag", data=np.array(all_data["L_flag"], dtype=object), dtype=dt)

        if all_massive_gids:
            mg = np.concatenate(all_massive_gids)
            f.create_dataset("massive_gid", data=mg)
            for ds in MASSIVE_FIELDS:
                if ds in all_massive_data and all_massive_data[ds]:
                    f.create_dataset(ds, data=np.concatenate(all_massive_data[ds]))

        if bin_edges_eV is not None:
            f.create_dataset("bin_edges_eV", data=bin_edges_eV)

        if dust_data is not None:
            dg = f.create_group("dust")
            for k, v in dust_data.items():
                if k == "attrs":
                    for ak, av in v.items():
                        dg.attrs[ak] = av
                else:
                    dg.create_dataset(k, data=v)

        if all_stars_gids:
            sg = f.create_group("stars")
            sg.create_dataset("gid", data=np.array(all_stars_gids, dtype=np.int64))
            star_fields = list(all_stars_data[0].keys())
            nparts = [len(next(iter(sd.values()))) for sd in all_stars_data]
            offsets = np.zeros(len(nparts) + 1, dtype=np.int64)
            np.cumsum(nparts, out=offsets[1:])
            sg.create_dataset("offset", data=offsets)
            for sf in star_fields:
                sg.create_dataset(sf, data=np.concatenate(
                    [sd[sf] for sd in all_stars_data]))
            sg.attrs["format"] = "flat+offset"

    # Delete batch fragments (NOT the existing consolidated file — rename
    # will atomically replace it).  If we crash between delete and rename,
    # the .tmp file is still valid and won't be matched by merge's glob.
    for frag in fragments:
        if frag != final_path:
            os.remove(frag)
    os.rename(tmp_path, final_path)  # atomic overwrite of old consolidated

    print(f"[CONSOLIDATE] Merged {len(fragments)} fragments -> {final_path} "
          f"({len(merged_gids)} halos)")


# =============================================================================
# Merge partial catalogs
# =============================================================================

def merge_partial_catalogs(snap, simpath, tables_dir, catalogs_dir, partial_dir=None,
                           dtm_label=None, verbose=True, include_stars=True):
    """Memory-efficient streaming merge of partial catalog HDF5 files.

    Two-pass approach to avoid OOM (old approach needed >64GB):
      Pass 1: Scan gids from all files to build dedup index (~1GB RAM)
      Pass 2: Stream data from each file to output, writing only first-occurrence rows

    Stars data uses flat + offset format for efficient I/O:
      stars/gid, stars/offset, stars/Ndot_esc, stars/Ndot_int, ...
    Access halo i's stars: stars/field[offset[i]:offset[i+1]]

    Peak memory: ~5GB (scalars + massive + stars buffer + index structures).
    """
    if partial_dir is None:
        partial_dir = os.path.join(catalogs_dir, f"partial_snap{snap:03d}")
    pattern = os.path.join(partial_dir, "partial_*.hdf5")
    parts = sorted(glob_mod.glob(pattern))

    if not parts:
        print(f"[ERROR] No partial catalogs found: {pattern}")
        return

    # ── Concurrency guard ─────────────────────────────────────────────────
    # consolidate_task_partials() rewrites partial_{task}_{batch}.hdf5 into
    # partial_{task}.hdf5 and DELETES the fragments. Pass 1 globs the file list
    # once; if a consolidation lands between pass 1 and pass 2, that fragment
    # vanishes and its rows are never written -- with the row count unchanged,
    # so the shrink guard above cannot see it. This is what produced the
    # "[WARN] skipping corrupted file partial_0024_000001.hdf5: [Errno 2]"
    # line in the 2026-07-27 snap102 merge. Only surviving duplicate rows in
    # other partials kept that merge from silently losing data.
    #
    # A merge is only safe once no task for this snap can still be writing.
    if os.environ.get("LYC_ALLOW_CONCURRENT_MERGE") != "1":
        try:
            _q = subprocess.run(
                ["squeue", "-u", os.environ.get("USER", ""), "-h", "-r",
                 "-o", "%i %j %T"],
                capture_output=True, text=True, timeout=60).stdout
            # Match on the zero-padded form too, and require it to look like a
            # snap token rather than any substring: plain str(snap) matches a
            # merge job of its own named e.g. "mg3648".
            _tokens = (f"snap{snap:03d}", f"{snap:03d}", f"s{snap}", f"_{snap}_")
            # Never match this process's own SLURM job: a snap-102 merge
            # submitted as e.g. "mgnewgc102" carries the "102" token in its own
            # name and would refuse itself.
            _self = os.environ.get("SLURM_JOB_ID", "")
            def _fields(ln):
                w = ln.split()
                return (w[0], w[1]) if len(w) >= 3 else ("", "")
            _live = [ln for ln in _q.strip().split("\n")
                     if ln.strip() and "RUNNING" in ln
                     and _fields(ln)[0] not in (_self,)
                     and not (_self and _fields(ln)[0].startswith(_self + "_"))
                     and any(t in _fields(ln)[1] for t in _tokens)]
            # Job names are an unreliable signal on their own: the production
            # launcher names every array job "pipeline", which contains no snap
            # number at all, so the name check above cannot see the very jobs it
            # exists to catch. A partial written in the last few minutes proves a
            # writer is live regardless of what its job is called.
            _recent = []
            try:
                _now = time.time()
                for _p in parts:
                    if _now - os.path.getmtime(_p) < 600:
                        _recent.append(_p)
            except OSError:
                pass
            if _recent and not _live:
                raise RuntimeError(
                    f"REFUSING to merge snap {snap}: {len(_recent)} partial file(s) were "
                    f"modified in the last 10 minutes (e.g. {os.path.basename(_recent[0])}), "
                    f"so a task is probably still writing. Job names alone would have missed "
                    f"this. Wait for the writers to drain, or set "
                    f"LYC_ALLOW_CONCURRENT_MERGE=1 to override."
                )
            if _live:
                raise RuntimeError(
                    f"REFUSING to merge snap {snap}: {len(_live)} job(s) matching this "
                    f"snap are still RUNNING (e.g. {_live[0].split()[0]}). A task that "
                    f"consolidates its partials mid-merge silently drops rows. Wait for "
                    f"them to drain, or set LYC_ALLOW_CONCURRENT_MERGE=1 to override.")
        except (OSError, subprocess.SubprocessError) as _exc:
            print(f"[WARN] Could not check for live jobs ({type(_exc).__name__}); "
                  f"proceeding without the concurrency guard")

    print(f"[INFO] Merging {len(parts)} partial catalog files (streaming mode)...")
    t0 = time.time()

    SCALAR_FIELDS = [
        "L_int", "Ndot_int", "f_esc", "f_esc_HI", "f_esc_HeI", "f_esc_HeII",
        "f_abs", "l_abs", "f_HI", "f_HeI", "f_HeII", "f_src",
        "n_radial_avg_pixels",
    ]
    MASSIVE_ARRAY_FIELDS = [
        "bin_L", "bin_Ndot", "bin_f_esc", "bin_f_abs", "bin_f_src",
        "bin_l_abs",
        "radial_avg",
        "mu", "mu2", "map",
    ]
    all_concat_ds = SCALAR_FIELDS + ["L_hat"]

    # ── Pass 1: Scan gids to build dedup index ──
    print("[INFO] Pass 1: scanning gids from all files...")
    gid_chunks = []
    bin_edges_eV = None
    dust_data = None

    skipped_files = []
    for fi, p in enumerate(parts):
        try:
            with h5py.File(p, "r") as f:
                gid_chunks.append(f["gid"][:])
                if bin_edges_eV is None and "bin_edges_eV" in f:
                    bin_edges_eV = f["bin_edges_eV"][:]
                if dust_data is None and "dust" in f:
                    dust_data = {}
                    for key in f["dust"]:
                        dust_data[key] = f[f"dust/{key}"][:]
                    dust_data["_attrs"] = dict(f["dust"].attrs)
        except (OSError, RuntimeError) as e:
            skipped_files.append((p, str(e)))
            continue
        if verbose and (fi + 1) % 1000 == 0:
            print(f"  Scanned {fi + 1}/{len(parts)} files")
    if skipped_files:
        print(f"[WARN] Skipped {len(skipped_files)} corrupted files")
        for sp, err in skipped_files[:10]:
            print(f"  {os.path.basename(sp)}: {err}")
        # A file that vanished (rather than being genuinely corrupt) is almost
        # always consolidate_task_partials() racing this merge -- its rows still
        # exist, in partial_{task}.hdf5. Dropping them here would silently
        # shrink the catalog, so refuse unless the loss is explicitly accepted.
        _gone = [sp for sp, _ in skipped_files if not os.path.exists(sp)]
        if _gone and os.environ.get("LYC_ALLOW_PARTIAL_LOSS") != "1":
            raise RuntimeError(
                f"Pass 1: {len(_gone)} partial file(s) disappeared mid-scan "
                f"(e.g. {os.path.basename(_gone[0])}). They were most likely "
                f"consolidated into partial_<task>.hdf5 by a still-running task, so "
                f"their halos are NOT lost -- but this merge would omit them. Wait for "
                f"the snap's jobs to drain and re-run the merge (it re-globs and will "
                f"pick up the consolidated files). Set LYC_ALLOW_PARTIAL_LOSS=1 only if "
                f"dropping these halos is intended.")
    # Update parts list to exclude skipped files
    skipped_paths = set(p for p, _ in skipped_files)
    parts = [p for p in parts if p not in skipped_paths]

    row_counts = np.array([len(g) for g in gid_chunks], dtype=np.int64)
    cum_counts = np.zeros(len(parts) + 1, dtype=np.int64)
    np.cumsum(row_counts, out=cum_counts[1:])
    gids_flat = np.concatenate(gid_chunks)
    del gid_chunks  # free ~370MB

    total_rows = len(gids_flat)
    unique_gids, first_idx = np.unique(gids_flat, return_index=True)
    # first_idx[i] = global row of first occurrence of unique_gids[i]
    # unique_gids is already sorted by np.unique
    N = len(unique_gids)
    first_idx_sorted = np.sort(first_idx)  # sorted by global position for file lookups

    t1 = time.time()
    print(f"[INFO] Pass 1 done: {N:,} unique halos from {total_rows:,} rows "
          f"({t1 - t0:.0f}s)")

    # ── Halo properties from simulation ──
    print("[INFO] Reading halo properties from simulation...")
    gid_list = unique_gids.tolist()
    try:
        halo_props = get_halo_properties(simpath, snap, gid_list)
    except Exception as e:
        print(f"[WARN] Could not read halo properties: {e}")
        halo_props = {
            "M_200": np.zeros(N), "R_200": np.zeros(N),
            "M_gas": np.zeros(N), "M_stars": np.zeros(N),
            "SFR_200": np.zeros(N), "subhalo_id": np.full(N, -1, dtype=np.int64),
        }

    try:
        sim_attrs = get_simulation_attrs(simpath, snap)
    except Exception as e:
        print(f"[WARN] Could not read simulation attributes: {e}")
        sim_attrs = {}

    # ── Pass 2: Stream data to output ──
    if dtm_label:
        out_path = os.path.join(catalogs_dir, f"ion_{snap:03d}_{dtm_label}.hdf5")
    else:
        out_path = os.path.join(catalogs_dir, f"ion_{snap:03d}.hdf5")

    # ── Shrink guard ──────────────────────────────────────────────────────
    # h5py.File(out_path, "w") truncates. On 2026-07-29 this destroyed the
    # snap 102 and 106 catalogs: a merge was pointed at a partial directory
    # holding only backfill results, so it rebuilt 18.37M/19.82M-row catalogs
    # down to 16.21M/16.64M. The lost rows were not recoverable -- the partials
    # that held them had already been cleaned, and only an archived done-log
    # made it possible to even identify which halos to recompute.
    #
    # So: never silently replace a catalog with a smaller one. Back it up, and
    # refuse outright if the merge would drop more than SHRINK_TOLERANCE of the
    # existing rows. Set LYC_ALLOW_SHRINK=1 to override deliberately.
    SHRINK_TOLERANCE = 0.01
    if os.path.exists(out_path):
        try:
            with h5py.File(out_path, "r") as fexist:
                existing_rows = int(fexist["gid"].shape[0])
        except Exception as exc:  # unreadable/truncated: treat as no baseline
            print(f"[WARN] Existing {out_path} is unreadable ({type(exc).__name__}); no shrink check")
            existing_rows = None

        if existing_rows is not None:
            delta = N - existing_rows
            print(f"[GUARD] Existing catalog has {existing_rows:,} rows; merge would write {N:,} "
                  f"({delta:+,})")
            if N < existing_rows * (1.0 - SHRINK_TOLERANCE):
                if os.environ.get("LYC_ALLOW_SHRINK") != "1":
                    raise RuntimeError(
                        f"REFUSING to shrink {out_path} from {existing_rows:,} to {N:,} rows "
                        f"({-delta:,} would be lost, {-delta / existing_rows:.1%}). The partial "
                        f"directory {partial_dir} probably holds only a subset of the halos -- "
                        f"append_backfill_partials.py is the tool for adding to an existing "
                        f"catalog. Set LYC_ALLOW_SHRINK=1 only if the shrink is intended."
                    )
                print("[GUARD] LYC_ALLOW_SHRINK=1 set; proceeding with the shrink")
            backup = f"{out_path}.before_merge_bak"
            if not os.path.exists(backup):
                print(f"[GUARD] Backing up existing catalog -> {backup}")
                shutil.copy2(out_path, backup)
            else:
                print(f"[GUARD] Backup already exists, keeping the older one: {backup}")

    print(f"[INFO] Pass 2: streaming to {out_path}...")
    t2 = time.time()

    with h5py.File(out_path, "w") as fout:
        # Simulation attributes
        for key, val in sim_attrs.items():
            fout.attrs[key] = val

        # Static datasets
        fout.create_dataset("gid", data=unique_gids)
        fout.create_dataset("subhalo_id", data=halo_props["subhalo_id"])
        for prop, units in [("M_200", b"1e10 Msun/h"), ("R_200", b"ckpc/h"),
                            ("M_gas", b"1e10 Msun/h"), ("M_stars", b"1e10 Msun/h"),
                            ("SFR_200", b"Msun/yr")]:
            ds = fout.create_dataset(prop, data=halo_props[prop])
            ds.attrs["units"] = units

        # Accumulate all scalar data in memory (~4GB for 30M halos)
        # then write once at end (avoids slow NFS scatter writes)
        mem_arrays = {}
        for ds_name in all_concat_ds:
            if ds_name == "L_hat":
                mem_arrays[ds_name] = np.zeros((N, 3), dtype=np.float64)
            elif ds_name == "n_radial_avg_pixels":
                mem_arrays[ds_name] = np.zeros(N, dtype=np.int32)
            else:
                mem_arrays[ds_name] = np.zeros(N, dtype=np.float64)

        # L_flag: collect in memory
        L_flag_list = [""] * N

        # Massive data: accumulate in memory (~1GB for ~84K halos)
        massive_seen = set()
        massive_gid_list = []
        massive_data = {f: [] for f in MASSIVE_ARRAY_FIELDS}

        # Stars (only when include_stars=True)
        STAR_FIELDS = ["Ndot_esc", "Ndot_int", "Ndot_src",
                       "age_star", "m_init_star", "particle_ids"]
        if include_stars:
            stars_seen = set()
            stars_gid_list = []
            stars_npart_list = []
            star_buf = {sf: [] for sf in STAR_FIELDS}

        # ── Read each partial file into memory ──
        for fi, p in enumerate(parts):
            start = int(cum_counts[fi])
            end = int(cum_counts[fi + 1])
            lo = np.searchsorted(first_idx_sorted, start)
            hi = np.searchsorted(first_idx_sorted, end)
            keeper_global = first_idx_sorted[lo:hi]
            if len(keeper_global) == 0:
                continue

            keeper_local = keeper_global - start
            keeper_gids_arr = gids_flat[keeper_global]
            keeper_out = np.searchsorted(unique_gids, keeper_gids_arr)

            try:
                # driver="core" loads entire file into RAM for fast access.
                # Fall back to default driver for large files to avoid OOM.
                fsize = os.path.getsize(p)
                core_kw = dict(driver="core", backing_store=False) if fsize < 500_000_000 else {}
                f = h5py.File(p, "r", **core_kw)
            except (OSError, RuntimeError) as e:
                # Pass 1 read this file successfully, so a failure here means it
                # changed underneath us -- almost always consolidate_task_partials()
                # deleting a fragment it just folded into partial_<task>.hdf5.
                # Its rows are already allocated in the output arrays; skipping
                # would leave them unwritten while N stays correct, which no
                # row-count check can detect. Fail loudly instead.
                if not os.path.exists(p) and os.environ.get("LYC_ALLOW_PARTIAL_LOSS") != "1":
                    raise RuntimeError(
                        f"Pass 2: {os.path.basename(p)} disappeared after pass 1 read it "
                        f"({e}). Its halos were counted into the {N:,}-row output but "
                        f"would never be written, leaving unfilled rows. A task almost "
                        f"certainly consolidated it mid-merge. Wait for the snap's jobs "
                        f"to drain and re-run the merge. Set LYC_ALLOW_PARTIAL_LOSS=1 to "
                        f"accept the loss.")
                print(f"  [WARN] Pass 2: skipping corrupted file {os.path.basename(p)}: {e}")
                continue
            with f:
                # Scalar + L_hat fields -> memory arrays
                for ds_name in all_concat_ds:
                    if ds_name in f:
                        data = f[ds_name][:]
                        mem_arrays[ds_name][keeper_out] = data[keeper_local]

                # L_flag (string)
                if "L_flag" in f:
                    lflag = f["L_flag"][:]
                    for kl, ko in zip(keeper_local, keeper_out):
                        val = lflag[kl]
                        L_flag_list[ko] = val.decode() if isinstance(val, bytes) else str(val)

                # Massive data (separate gid index, ~84K total)
                if "massive_gid" in f:
                    mg = f["massive_gid"][:]
                    # Clamp to min length across all massive fields
                    n_massive_in_file = len(mg)
                    for field in MASSIVE_ARRAY_FIELDS:
                        if field in f:
                            n_massive_in_file = min(n_massive_in_file, f[field].shape[0])
                    for li in range(n_massive_in_file):
                        gid = int(mg[li])
                        if gid not in massive_seen:
                            massive_seen.add(gid)
                            massive_gid_list.append(gid)
                            for field in MASSIVE_ARRAY_FIELDS:
                                if field in f:
                                    massive_data[field].append(f[field][li])

                # Stars: buffer into flat arrays (supports both formats)
                if include_stars and "stars" in f and "gid" in f["stars"]:
                    sg = f["stars/gid"][:]
                    stars_g = f["stars"]
                    is_flat = "offset" in stars_g
                    if is_flat:
                        offsets_s = stars_g["offset"][:]
                    for li in range(len(sg)):
                        sgid = int(sg[li])
                        if sgid not in stars_seen:
                            stars_seen.add(sgid)
                            if is_flat:
                                s, e = int(offsets_s[li]), int(offsets_s[li + 1])
                                npart = e - s
                                for sf in STAR_FIELDS:
                                    if sf in stars_g:
                                        star_buf[sf].append(stars_g[sf][s:e])
                            else:
                                hgrp = f[f"stars/{li}"]
                                npart = hgrp[STAR_FIELDS[0]].shape[0]
                                for sf in STAR_FIELDS:
                                    if sf in hgrp:
                                        star_buf[sf].append(hgrp[sf][:])
                            stars_gid_list.append(sgid)
                            stars_npart_list.append(npart)

            if verbose and (fi + 1) % 500 == 0:
                elapsed = time.time() - t2
                rate = (fi + 1) / elapsed
                eta = (len(parts) - fi - 1) / rate
                n_star_so_far = len(stars_gid_list) if include_stars else 0
                print(f"  Pass 2: {fi + 1}/{len(parts)} files "
                      f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining, "
                      f"{n_star_so_far:,} star halos)")

        # ── Write all datasets to HDF5 (one write per dataset) ──
        print(f"  Writing datasets to {out_path}...")

        # Scalar arrays
        for ds_name in all_concat_ds:
            fout.create_dataset(ds_name, data=mem_arrays[ds_name])
        del mem_arrays  # free memory

        # L_flag
        dt = h5py.string_dtype()
        fout.create_dataset("L_flag", data=np.array(L_flag_list, dtype=object), dtype=dt)
        del L_flag_list

        # Massive data (sorted by gid)
        if massive_gid_list:
            mg_arr = np.array(massive_gid_list, dtype=np.int64)
            m_order = np.argsort(mg_arr)
            fout.create_dataset("massive_gid", data=mg_arr[m_order])
            for field in MASSIVE_ARRAY_FIELDS:
                if massive_data[field]:
                    arr = np.stack(massive_data[field])
                    fout.create_dataset(field, data=arr[m_order])

        # bin_edges_eV
        if bin_edges_eV is not None:
            fout.create_dataset("bin_edges_eV", data=bin_edges_eV)

        # Dust model
        if dust_data is not None:
            grp = fout.create_group("dust")
            for key, val in dust_data.items():
                if key == "_attrs":
                    continue
                grp.create_dataset(key, data=val)
            if "_attrs" in dust_data:
                for key, val in dust_data["_attrs"].items():
                    grp.attrs[key] = val

        # Stars: concatenate and write
        if include_stars and stars_gid_list:
            stars_grp = fout.create_group("stars")
            stars_grp.create_dataset("gid",
                data=np.array(stars_gid_list, dtype=np.int64))
            offsets = np.zeros(len(stars_npart_list) + 1, dtype=np.int64)
            np.cumsum(stars_npart_list, out=offsets[1:])
            stars_grp.create_dataset("offset", data=offsets)
            for sf in STAR_FIELDS:
                if star_buf[sf]:
                    stars_grp.create_dataset(sf, data=np.concatenate(star_buf[sf]))
            stars_grp.attrs["format"] = "flat+offset"
            stars_grp.attrs["description"] = (
                b"Flat format: stars/field[offset[i]:offset[i+1]] "
                b"gives data for halo stars/gid[i]")

        # Units / descriptions
        fout["L_int"].attrs["units"] = b"erg/s"
        fout["Ndot_int"].attrs["units"] = b"photons/s"
        fout["l_abs"].attrs["units"] = b"cm"
        fout["f_esc_HI"].attrs["description"] = b"Ndot-weighted f_esc in HI band (13.6-24.59 eV)"
        fout["f_esc_HeI"].attrs["description"] = b"Ndot-weighted f_esc in HeI band (24.59-54.42 eV)"
        fout["f_esc_HeII"].attrs["description"] = b"Ndot-weighted f_esc in HeII band (>54.42 eV)"
        if "radial_avg" in fout:
            fout["radial_avg"].attrs["description"] = b"Angle-averaged radial surface brightness"

    t3 = time.time()
    n_massive = len(massive_gid_list)
    n_stars = len(stars_gid_list) if include_stars else 0
    print(f"[DONE] Wrote catalog: {out_path} ({N:,} halos, {n_massive:,} massive, "
          f"{n_stars:,} with stars) in {t3 - t0:.0f}s")
    print(f"[INFO] Partial files kept in {partial_dir} (delete manually after verification)")

    return out_path


# =============================================================================
# Redshift helper
# =============================================================================

def get_redshift(simpath, snap):
    """Read redshift from group catalog header."""
    fof_path = os.path.join(simpath, f"fof_subhalo_tab_{snap:03d}.hdf5")
    if not os.path.exists(fof_path):
        raise FileNotFoundError(f"FOF catalog not found: {fof_path}")
    with h5py.File(fof_path, "r") as f:
        return float(f["Header"].attrs["Redshift"])


def resolve_dtm(dtm_arg, simpath, snap):
    """Resolve --dtm argument.

    Returns (mode, dtm_configs) where:
      mode: 'single' or 'both'
      dtm_configs: list of (dtm_val, dtm_label) tuples

    dtm_arg options:
      'auto'  -> single: formula DTM
      '0'     -> single: dust-free
      'both'  -> both: formula DTM + dust-free
      float   -> single: explicit value
    """
    if dtm_arg == "both":
        z = get_redshift(simpath, snap)
        dtm_val = dtm_formula(z)
        print(f"[INFO] DTM=both: z={z:.4f}, dtm={dtm_val:.6f} + dustfree=0.0")
        return "both", [(dtm_val, "dtm"), (0.0, "dustfree")]
    elif dtm_arg == "auto":
        z = get_redshift(simpath, snap)
        dtm_val = dtm_formula(z)
        print(f"[INFO] DTM auto: z={z:.4f}, DTM = 0.9*(z/2)^(-1.92) = {dtm_val:.6f}")
        return "single", [(dtm_val, "dtm")]
    else:
        dtm_val = float(dtm_arg)
        label = get_dtm_label(dtm_val)
        print(f"[INFO] DTM = {dtm_val} (label: {label})")
        return "single", [(dtm_val, label)]


# =============================================================================
# Batch I/O pre-screening
# =============================================================================

# Default batch size for pre-screening. Within each batch, star data is read
# in ONE contiguous HDF5 slice instead of N per-halo reads.
PRESCREEN_BATCH_SIZE = 1000


def batch_prescreen_stars(reader, gids_batch, cosmo, rmax_factor):
    """
    Batch pre-screen GIDs to identify which have valid stars in the emission
    sphere (R200), using batch HDF5 reads instead of per-halo I/O.

    Replicates the exact skip logic from build_colt_ic:
      1. Star count > 0 in FoF group
      2. At least one star within rmax (= rmax_factor * R200) with a_form > 0
      3. At least one such star within R200 (emission sphere)

    Parameters
    ----------
    reader : SnapReader
        Persistent HDF5 reader with open gc_fh and snap_fh.
    gids_batch : list of int
        GIDs to pre-screen (ideally contiguous in the runlist for I/O efficiency).
    cosmo : dict
        Cosmology from _get_cosmology_and_units.
    rmax_factor : float
        rmax = rmax_factor * R200.

    Returns
    -------
    candidate_gids : list of int
        GIDs that pass all checks (need full IC building + COLT).
    skip_gids : list of int
        GIDs that can be skipped (no valid stars in emission sphere).
    """
    if not gids_batch:
        return [], []

    a = cosmo["a"]
    h = cosmo["h"]
    box_code = cosmo["box_code"]
    box_phys_kpc = cosmo["box_phys_kpc"]

    gids_arr = np.asarray(gids_batch, dtype=np.int64)
    gid_min = int(gids_arr.min())
    gid_max = int(gids_arr.max())

    # --- Batch FOF catalog read (one slice covers the full GID range) ---
    gc = reader.gc_fh
    fof_slice = slice(gid_min, gid_max + 1)
    star_lens_all = gc["Group/GroupLenType"][fof_slice, 4]       # (n_range,)
    star_offsets_all = gc["Group/GroupOffsetType"][fof_slice, 4]  # (n_range,)
    group_pos_all = gc["Group/GroupPos"][fof_slice]               # (n_range, 3)
    group_r200_all = gc["Group/Group_R_Crit200"][fof_slice]       # (n_range,)

    # Local indices into the FOF slice
    local_idx = gids_arr - gid_min

    star_counts = star_lens_all[local_idx]
    has_stars_mask = star_counts > 0

    # Fast path: if no halos have stars at all, skip them all
    if not np.any(has_stars_mask):
        return [], gids_batch if isinstance(gids_batch, list) else gids_batch.tolist()

    # --- Determine star coordinate read range ---
    # Only consider halos that have stars for the batch star read
    stars_idx = local_idx[has_stars_mask]
    offsets_with_stars = star_offsets_all[stars_idx]
    lens_with_stars = star_lens_all[stars_idx]

    offset_min = int(offsets_with_stars.min())
    offset_max = int((offsets_with_stars + lens_with_stars).max())
    total_star_particles = offset_max - offset_min

    # Safety: if the batch spans an extremely large star range (>50M particles),
    # fall back to per-halo processing (this should never happen for BLOCK_SIZE=1000
    # since typical blocks have ~10K-100K total stars).
    if total_star_particles > 50_000_000:
        # Return all as candidates — let per-halo logic handle them
        return gids_batch if isinstance(gids_batch, list) else gids_batch.tolist(), []

    # --- Batch star coordinate + formation time read (ONE HDF5 slice) ---
    snap_fh = reader.snap_fh
    star_slice = slice(offset_min, offset_max)
    int_coords = snap_fh["PartType4/IntCoordinates"][star_slice]           # (N, 3) int32
    a_form_all = snap_fh["PartType4/GFM_StellarFormationTime"][star_slice]  # (N,) float32

    # Convert IntCoordinates to physical kpc (same as SnapReader.load_halo_fields)
    star_pos_phys = int_coords.astype(np.float64) * (reader.int_scale * reader.a_over_h)

    # --- Per-halo in-memory check ---
    candidates = []
    skips = []

    for i in range(len(gids_arr)):
        gid = int(gids_arr[i])

        if not has_stars_mask[i]:
            skips.append(gid)
            continue

        li = local_idx[i]
        offset = int(star_offsets_all[li])
        count = int(star_lens_all[li])

        # Index into the batch-read arrays
        local_start = offset - offset_min
        local_end = local_start + count
        halo_star_pos = star_pos_phys[local_start:local_end]   # (count, 3) physical kpc
        halo_a_form = a_form_all[local_start:local_end]        # (count,)

        # Halo center in physical kpc (replicate get_halo_center_and_r200 logic)
        center_phys_kpc = (group_pos_all[li] % box_code) * (a / h)
        r200_phys_kpc = float(group_r200_all[li] * (a / h))
        rmax_phys_kpc = rmax_factor * r200_phys_kpc

        # Minimal image displacement (periodic boundary)
        dr = halo_star_pos - center_phys_kpc
        dr -= box_phys_kpc * np.round(dr / box_phys_kpc)

        # Distance from center
        dist = np.linalg.norm(dr, axis=1)

        # Match _load_star_data filters: within rmax AND not wind particle
        keep = (dist <= rmax_phys_kpc) & (halo_a_form > 0.0)

        if not np.any(keep):
            skips.append(gid)
            continue

        # Match build_colt_ic emission sphere check: at least one star within R200
        # (uses strict < to match: `if not np.any(star_dist < r200_cm)`)
        if not np.any(dist[keep] < r200_phys_kpc):
            skips.append(gid)
            continue

        candidates.append(gid)

    return candidates, skips


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Streaming per-halo pipeline: build IC -> L -> COLT -> extract -> cleanup")
    parser.add_argument("--snap", type=int, required=True, help="Snapshot number")
    parser.add_argument("--gid", type=int, default=None, help="Single halo GID")
    parser.add_argument("--gid-file", type=str, default=None,
                        help="File with list of GIDs (one per line) to process")
    parser.add_argument("--task-id", type=int, default=None,
                        help="Task ID for block-cyclic assignment (0-indexed)")
    parser.add_argument("--num-tasks", type=int, default=None,
                        help="Total number of tasks for block-cyclic assignment")
    parser.add_argument("--n-parallel", type=int, default=1,
                        help="Number of halos to process in parallel (default: 1)")
    parser.add_argument("--prescreen-batch-size", type=int, default=PRESCREEN_BATCH_SIZE,
                        help="Halos per prescreen read; use 1 for sparse recovery lists")
    parser.add_argument("--checkpoint-every", type=int, default=200,
                        help="Successful halos between durable partial-catalog checkpoints")
    parser.add_argument("--dtm", type=str, default="auto",
                        help="Dust-to-metal ratio: 'auto' (formula), '0' (dust-free), "
                             "'both' (formula + dust-free in one job), or float")
    parser.add_argument("--existing-only", action="store_true",
                        help="Only process halos with existing IC files (skip build)")
    parser.add_argument("--keep-ics", action="store_true", default=False,
                        help="Do not delete IC files after COLT (for concurrent DTM+dustfree runs)")
    parser.add_argument("--use-daemon", action="store_true", default=False,
                        help="Use COLT daemon mode (persistent process, ~20%% faster for small halos)")
    parser.add_argument("--force-detailed-output", action="store_true", default=False,
                        help="Force map/mu/radial/bin COLT output for selected halos "
                             "even below MASSIVE_MSTAR_THRESHOLD. Intended for "
                             "stratified Fig. 12 supplement samples, not the main catalog.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="SLURM array size (for work stealing: tasks steal "
                             "remaining halos after finishing their round-robin)")
    parser.add_argument("--merge", action="store_true",
                        help="Merge partial catalogs instead of processing")
    parser.add_argument("--no-stars", action="store_true", default=False,
                        help="Skip stars data in merge (scalars only, much faster)")
    parser.add_argument("--simpath", type=str, default=None,
                        help="Simulation data path (default: auto-select based on snap)")
    parser.add_argument("--ics-dir", type=str, default=ICS_DIR)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--config-dir", type=str, default=CONFIG_DIR)
    parser.add_argument("--tables-dir", type=str, default=TABLES_DIR)
    parser.add_argument("--catalogs-dir", type=str, default=CATALOGS_DIR)
    parser.add_argument("--colt-exe", type=str, default=COLT_EXE)
    parser.add_argument("--rmax-factor", type=float, default=RMAX_FACTOR)
    parser.add_argument("--fail-retry-limit", type=int, default=3,
                        help="Treat a gid as done after this many 'fail' entries "
                             "(stops endless retries of structurally-failing halos). "
                             "0 disables the cap (legacy behavior).")
    parser.add_argument("--retry-skip", action="store_true", default=False,
                        help="Retry 'skip' halos (legacy behavior). Default is to "
                             "treat skip as done — prescreen criteria are deterministic, "
                             "so retrying skip is pure compute waste.")
    parser.add_argument("-v", "--verbose", action="store_true", default=True)
    args = parser.parse_args()
    if args.prescreen_batch_size < 1 or args.checkpoint_every < 1:
        parser.error("Prescreen batch size and checkpoint interval must be positive")

    snap = args.snap

    # Auto-select simpath based on snapshot (Lumina: snap<=127 -> z>=5, snap>127 -> z<5)
    if args.simpath is None:
        args.simpath = get_simpath(snap)

    # --- Resolve DTM ---
    dtm_mode, dtm_configs = resolve_dtm(args.dtm, args.simpath, snap)

    # --- Per-DTM paths ---
    # For 'both' mode use a dedicated done-log dir; single mode uses label-specific dir
    if dtm_mode == "both":
        done_log_dir = get_done_log_dir("both", tables_dir=args.tables_dir)
    else:
        done_log_dir = get_done_log_dir(dtm_configs[0][1], tables_dir=args.tables_dir)

    # --- Merge mode ---
    if args.merge:
        for dtm_val, dtm_label in dtm_configs:
            partial_dir = get_catalogs_subdir(snap, dtm_label, catalogs_dir=args.catalogs_dir)
            merge_partial_catalogs(snap, args.simpath, args.tables_dir,
                                   args.catalogs_dir, partial_dir=partial_dir,
                                   dtm_label=dtm_label, verbose=args.verbose,
                                   include_stars=not args.no_stars)
        # Retire the done logs instead of deleting them.
        #
        # These files are the only record of which gids were computed. Deleting
        # them here is what made the snap 102/106 loss unrecoverable: a merge
        # from a partial subset shrank those catalogs, and the done-logs that
        # would have identified the missing halos were removed in the same step.
        # Recovering even the gid list afterwards was only possible because an
        # unrelated archive had happened to copy them first.
        #
        # A fresh run still needs them out of the way (their "done" entries
        # would make every task skip), so move them into a timestamped subdir
        # rather than destroying them.
        logs = sorted(glob_mod.glob(os.path.join(done_log_dir, f"done_snap{snap:03d}_*.tsv")))
        if logs:
            retired = os.path.join(done_log_dir, "merged",
                                   f"snap{snap:03d}_{time.strftime('%Y%m%dT%H%M%S')}")
            os.makedirs(retired, exist_ok=True)
            moved = 0
            for f in logs:
                try:
                    shutil.move(f, os.path.join(retired, os.path.basename(f)))
                    moved += 1
                except OSError as exc:
                    print(f"[WARN] Could not retire {f}: {exc}")
            print(f"[INFO] Retired {moved} done logs -> {retired}")
        else:
            print(f"[INFO] No done logs to retire in {done_log_dir}")
        return

    # --- Read runlist ---
    gids = read_runlist(snap, args.tables_dir)
    print(f"[INFO] snap={snap}: {len(gids)} halos in runlist")

    # --- Select halos for this task ---
    if args.gid_file is not None:
        # Read explicit GID list from file, intersect with runlist
        # .npy fast path: a 18M-gid text file costs minutes of np.loadtxt in
        # EVERY array task (4460 of them). The binary load is ~0.1s.
        if args.gid_file.endswith(".npy"):
            file_arr = np.atleast_1d(np.load(args.gid_file)).astype(np.int64)
        else:
            file_arr = np.atleast_1d(np.loadtxt(args.gid_file, dtype=np.int64))
        # Vectorised intersection, order-preserving (same result as the previous
        # per-element `in set(gids)` loop, without the 18M-iteration Python cost).
        keep = np.isin(file_arr, np.asarray(gids, dtype=np.int64))
        file_gids = file_arr.tolist()
        gids_to_process = file_arr[keep].tolist()
        print(f"[INFO] GID file: {len(file_gids)} in file, "
              f"{len(gids_to_process)} in runlist")
        # Narrow the WHOLE working universe to the gid-file population so
        # Phase 2 work-stealing also stays within it. Without this, Phase 2
        # stole from the full runlist (observed: 7.7M out-of-scope prescreen
        # skips written to the done-log during a 186K-gid backfill run).
        gids = list(gids_to_process)
        # Apply block subdivision if task-id/num-tasks also given
        if args.task_id is not None and args.num_tasks is not None:
            chunk_size = (len(gids_to_process) + args.num_tasks - 1) // args.num_tasks
            start = args.task_id * chunk_size
            end = min(start + chunk_size, len(gids_to_process))
            gids_to_process = gids_to_process[start:end]
            task_id = args.task_id
            print(f"[INFO] Block slice: task {task_id}/{args.num_tasks} "
                  f"-> {len(gids_to_process)} halos (GID-contiguous)")
        else:
            task_id = args.task_id if args.task_id is not None else 0
    elif args.gid is not None:
        gids_to_process = [g for g in gids if g == args.gid]
        if not gids_to_process:
            print(f"[ERROR] gid={args.gid} not found in runlist")
            sys.exit(1)
        task_id = 0
    elif args.task_id is not None and args.num_tasks is not None:
        # Block-cyclic assignment: each task gets every num_tasks-th block.
        # Preserves I/O locality within each block (particles sorted by FoF group)
        # while distributing massive (early-GID) and tiny (late-GID) halos across
        # all tasks for load balance.  Block size 1000 ≈ 2-3 HDF5 chunks.
        BLOCK_SIZE = 1000
        n_blocks = (len(gids) + BLOCK_SIZE - 1) // BLOCK_SIZE
        gids_to_process = []
        for b in range(args.task_id, n_blocks, args.num_tasks):
            block_start = b * BLOCK_SIZE
            block_end = min(block_start + BLOCK_SIZE, len(gids))
            gids_to_process.extend(gids[block_start:block_end])
        task_id = args.task_id
        print(f"[INFO] Block-cyclic assignment: task {task_id}/{args.num_tasks} "
              f"-> {len(gids_to_process)} halos ({n_blocks} blocks of {BLOCK_SIZE})")
    else:
        gids_to_process = gids
        task_id = 0

    # --- Filter out already-done halos ---
    done_gids = load_done_gids_from_dir(done_log_dir, snap,
                                         fail_retry_limit=args.fail_retry_limit,
                                         retry_skip=args.retry_skip)
    if done_gids:
        n_before = len(gids_to_process)
        gids_to_process = [g for g in gids_to_process if g not in done_gids]
        print(f"[INFO] Done logs: {len(done_gids)} already processed, "
              f"{n_before} -> {len(gids_to_process)} remaining")

    if not gids_to_process:
        if not (args.batch_size and args.task_id is not None
                and args.num_tasks is not None and args.batch_size > 0):
            print("[DONE] All halos already processed")
            return
        print("[INFO] Phase 1: all assigned halos already processed, proceeding to Phase 2 stealing")

    # --- Setup ---
    os.makedirs(args.output_dir, exist_ok=True)

    # Clean up stale COLT output dirs from previous preempted/killed runs.
    # SIGKILL (OOM, SLURM force-kill) skips Python cleanup, leaving orphan dirs.
    # A crashed run can leave a directory NFS-locked such that rmtree() blocks
    # forever (observed 2026-07-27: 7 of 2002 stale dirs never returned from
    # rm -rf even after 30s, on both a compute node and the login node -- a
    # server-side stuck lock, not a Python or node issue). Every task walks
    # this SAME glob at startup, so one such entry silently hung every task
    # in the campaign, on every node, regardless of SAVE_EVERY or node health.
    # Rename first -- proven fast even on a locked target, since it only
    # rewrites the parent directory entry -- so a stuck entry drops out of
    # the tmp_g* pattern immediately; only then attempt the real delete,
    # bounded by a hard timeout so an unclearable lock can never block
    # startup again.
    for _stale in glob_mod.glob(os.path.join(args.output_dir, "tmp_g*")):
        try:
            if time.time() - os.path.getmtime(_stale) <= 3600:  # <1h old = still in use
                continue
            _quarantined = os.path.join(
                os.path.dirname(_stale), "QUARANTINE_" + os.path.basename(_stale))
            os.rename(_stale, _quarantined)
            subprocess.run(["timeout", "10", "rm", "-rf", _quarantined], check=False)
        except OSError:
            pass

    # Use per-task config dir on local /tmp to avoid Lustre metadata contention
    # when 446 tasks write YAML configs to the same shared directory simultaneously.
    task_id = args.task_id if args.task_id is not None else os.getpid()
    # Node-local dirs (/tmp, /dev/shm) must be unique per array *submission*, not
    # just per effective task_id: two concurrent array jobs with overlapping
    # TASK_ID_OFFSET produce the same task_id and, if scheduled on the same node,
    # clobber each other's config files (and one's end-of-run rmtree deletes the
    # other's dir mid-run) -> mass "[Errno 2] No such file" COLT launch failures.
    _array_job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    node_tag = f"{_array_job}_{task_id}" if _array_job else str(task_id)
    args.config_dir = os.path.join("/tmp", f"colt_configs_{node_tag}")
    os.makedirs(args.config_dir, exist_ok=True)

    # IC files on /dev/shm: eliminates Lustre MDT contention from 446 tasks
    # doing concurrent create/read/delete of transient IC files.
    # Each IC is <1 MB (typical: 10-100 KB); /dev/shm has ~189 GB available.
    # Falls back to original Lustre dir if /dev/shm is unavailable.
    # NOTE: existing_only mode needs ICs from Lustre (previous runs), so skip shm.
    shm_ics_dir = f"/dev/shm/lyc_ics_{node_tag}"
    if os.path.isdir("/dev/shm") and not args.existing_only:
        os.makedirs(shm_ics_dir, exist_ok=True)
        args.ics_dir = shm_ics_dir
    else:
        os.makedirs(args.ics_dir, exist_ok=True)

    # Cache BPASS and dust model files to /dev/shm to avoid repeated disk I/O
    shm_source_file = cache_to_shm(BPASS_FILE)
    shm_dust_model = cache_to_shm(DUST_MODEL)

    # COLT environment: split CPUs among parallel COLT processes
    total_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    n_parallel = args.n_parallel
    omp_per_colt = max(1, total_cpus // n_parallel)

    colt_env = os.environ.copy()
    colt_env["OMP_NUM_THREADS"] = str(omp_per_colt)
    # Clean ALL SLURM/PMI vars so OpenMPI doesn't try SLURM integration
    # (COLT runs as subprocess, not via srun)
    for key in list(colt_env.keys()):
        if key.startswith(("PMI", "PMIX", "SLURM")):
            del colt_env[key]
    colt_env["OMPI_MCA_pmix"] = "^pmix3x"

    # GCC 11.2.0 libstdc++ (COLT needs GLIBCXX_3.4.29; system gcc 8.5 only has 3.4.25)
    gcc_lib = "/home/software/gcc/11.2.0/lib64"
    # OpenMPI 4.1.4 (spack build with SLURM/PMI support)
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

    # Massive halos: no special MPI treatment (benchmark shows MPI adds
    # overhead without speedup due to COLT's atomic contention pattern).
    # Wall time is constant regardless of thread count (2-16), so massive
    # halos just run with the same per-process threads as normal halos.
    massive_mpi_ranks = 0
    massive_colt_env = None
    massive_colt_sem = None

    basepath = args.simpath

    # Done log for this task (DTM-specific directory)
    done_log = DoneLog(snap, task_id, done_dir=done_log_dir, array_job=_array_job)

    # Per-DTM results lists and batch counters (keyed by dtm_label)
    dtm_labels = [label for _, label in dtm_configs]
    results_by_label = {label: [] for label in dtm_labels}
    catalogs_dir_by_label = {label: get_catalogs_subdir(snap, label, catalogs_dir=args.catalogs_dir)
                             for label in dtm_labels}
    # Resume batch_idx from existing partial files to avoid overwriting
    batch_idx_by_label = {}
    for label in dtm_labels:
        existing = glob_mod.glob(os.path.join(catalogs_dir_by_label[label],
                                          f"partial_{task_id:04d}_*.hdf5"))
        if existing:
            max_idx = max(int(f.rsplit("_", 1)[1].split(".")[0]) for f in existing)
            batch_idx_by_label[label] = max_idx + 1
        else:
            batch_idx_by_label[label] = 0

    # Load existing partial catalog GIDs for skip-existing optimization.
    # In DTM=both mode, if a halo already has DTM results (from a previous run
    # where dustfree failed), we skip re-running DTM and only run dustfree.
    # Uses sorted numpy arrays with binary search for O(log n) per lookup.
    partial_gids_by_label = {}
    if dtm_mode == "both":
        for label in dtm_labels:
            pdir = catalogs_dir_by_label[label]
            partial_gids_by_label[label] = load_partial_gids(pdir)
            n_existing = len(partial_gids_by_label[label])
            if n_existing > 0:
                print(f"[INFO] Existing partials for '{label}': {n_existing:,} unique GIDs "
                      f"(will skip re-running this label for those halos)")

    # Counters (thread-safe)
    lock = threading.Lock()
    counters = {"ok": 0, "skip": 0, "fail": 0, "done": 0}

    # GIDs that succeeded ("ok") but whose partial data is still buffered.
    # done-log "ok" is committed for these ONLY after the partials are flushed
    # to disk, so a task death (timeout/preempt) can never mark a halo done
    # with lost or one-sided (dtm-only / dustfree-only) partial data.
    pending_ok_gids = []

    n_total = len(gids_to_process)
    # 2026-07-26: 5000 -> 200. The backfill residuals are the hardest halos
    # (~48/hour), so a task's whole slice (e.g. 4048 gids for snap136 at 45
    # tasks) is both SMALLER than the old threshold and far slower than the 12h
    # SLURM limit: the task never checkpointed, hit the wall, was resubmitted,
    # and redid the same work. Coverage moved +4 gids in 20 hours while COLT ran
    # continuously. A small threshold commits work long before the wall clock.
    SAVE_EVERY = args.checkpoint_every

    print(f"[INFO] Processing {n_total} halos (task {task_id})")
    dtm_info = ", ".join(f"{val:.6f} ({lbl})" for val, lbl in dtm_configs)
    print(f"[INFO] DTM = {dtm_info}")
    print(f"[INFO] Parallel: {n_parallel} COLT processes, {omp_per_colt} OMP threads each")
    print(f"[INFO] Massive halos: same threading as normal halos (MPI disabled)")
    if args.existing_only:
        print(f"[INFO] Mode: existing-only (skip halos without IC files)")
    if args.keep_ics:
        print(f"[INFO] Mode: keep-ics (IC files will NOT be deleted after COLT)")
    if args.use_daemon:
        print(f"[INFO] Mode: daemon (persistent COLT process, ~20% faster per halo)")

    # Per-thread persistent HDF5 readers (SnapReader is NOT thread-safe,
    # so each thread gets its own instance via threading.local).
    _thread_local = threading.local()

    def _get_reader():
        """Lazily create one SnapReader per thread for persistent HDF5 handles."""
        if not hasattr(_thread_local, 'reader'):
            _thread_local.reader = SnapReader(args.simpath, snap)
        return _thread_local.reader

    # Per-thread COLT daemon (persistent process eliminates MPI_Init overhead)
    use_daemon = args.use_daemon
    _all_daemons = []  # track for cleanup

    def _get_daemon():
        """Lazily create one ColtDaemon per thread. Auto-restarts if dead."""
        if not use_daemon:
            return None
        if not hasattr(_thread_local, 'daemon') or not _thread_local.daemon.is_alive:
            d = ColtDaemon(colt_exe=args.colt_exe, env=colt_env, timeout=600.0)
            try:
                d.start()
            except RuntimeError:
                return None  # fallback to subprocess mode
            _thread_local.daemon = d
            with lock:
                _all_daemons.append(d)
        return _thread_local.daemon

    # Common kwargs for process_one_halo / process_one_halo_multi_dtm
    _common_kwargs = dict(
        snap=snap,
        simpath=args.simpath,
        ics_dir=args.ics_dir,
        output_dir=args.output_dir,
        config_dir=args.config_dir,
        colt_exe=args.colt_exe,
        rmax_factor=args.rmax_factor,
        basepath=basepath,
        colt_env=colt_env,
        existing_only=args.existing_only,
        verbose=args.verbose,
        source_file=shm_source_file,
        dust_model=shm_dust_model,
        massive_colt_sem=massive_colt_sem,
        massive_colt_env=massive_colt_env,
        massive_mpi_ranks=massive_mpi_ranks,
        keep_ics=args.keep_ics,
        force_detailed_output=args.force_detailed_output,
    )

    def _flush_and_commit():
        """Flush all label partials to disk, THEN commit done-log 'ok' for the
        buffered gids.  This ordering guarantees a halo is marked done only once
        its data is durable in EVERY label, so a task death (timeout/preempt)
        leaves un-flushed halos to be reprocessed rather than recording a lost
        or one-sided (dtm-only / dustfree-only) 'ok'."""
        if not pending_ok_gids:
            return
        for label in dtm_labels:
            if results_by_label[label]:
                write_partial_catalog(snap, task_id,
                                      list(results_by_label[label]),
                                      catalogs_dir_by_label[label],
                                      batch_idx=batch_idx_by_label[label])
                results_by_label[label].clear()
                batch_idx_by_label[label] += 1
        for g in pending_ok_gids:
            done_log.write(g, "ok")
        pending_ok_gids.clear()

    def _process_and_record(gid):
        """Process one halo and record results (thread-safe)."""
        try:
            # Get per-thread persistent HDF5 reader and optional COLT daemon
            reader = _get_reader()
            daemon = _get_daemon()

            if dtm_mode == "both":
                # Skip-existing optimization: only run labels that don't
                # already have results in partial catalogs.  Avoids re-running
                # DTM when only dustfree failed in a previous attempt.
                labels_needed = [
                    (v, l) for v, l in dtm_configs
                    if not _gid_in_sorted(gid, partial_gids_by_label.get(l, _EMPTY_ARR))
                ]
                if not labels_needed:
                    # All labels already have results (shouldn't normally reach
                    # here since done_log would have filtered it, but possible
                    # if partial exists from work-stealing by another task)
                    label_results = {l: ("skip", None) for _, l in dtm_configs}
                elif len(labels_needed) < len(dtm_configs):
                    # Partial retry: only run missing labels
                    label_results = process_one_halo_multi_dtm(
                        gid=gid, dtm_configs=labels_needed,
                        reader=reader, daemon=daemon, **_common_kwargs)
                    # Mark already-done labels so they don't affect overall status
                    for _, l in dtm_configs:
                        if l not in label_results:
                            label_results[l] = ("existing", None)
                else:
                    # Normal: all labels need processing
                    label_results = process_one_halo_multi_dtm(
                        gid=gid, dtm_configs=dtm_configs,
                        reader=reader, daemon=daemon, **_common_kwargs)
            else:
                dtm_val, dtm_label = dtm_configs[0]
                status, data = process_one_halo(
                    gid=gid, dust_to_metal=dtm_val,
                    reader=reader, daemon=daemon, **_common_kwargs)
                label_results = {dtm_label: (status, data)}
        except Exception as e:
            _record_fail_reason(gid, _classify_fail_reason(e))
            label_results = {label: ("fail", None) for label in dtm_labels}
            print(f"  [UNEXPECTED] gid={gid}: {e}")
            traceback.print_exc()

        with lock:
            # Overall status: ignore "existing" labels (already in partials).
            # ok only if ALL active labels succeeded; fail if any failed.
            active_statuses = [s for s, _ in label_results.values()
                               if s != "existing"]
            if any(s == "fail" for s in active_statuses):
                overall = "fail"
            elif not active_statuses:
                # All labels were "existing" — mark as ok
                overall = "ok"
            elif all(s == "ok" for s in active_statuses):
                overall = "ok"
            else:
                overall = "skip"

            counters[overall] += 1
            counters["done"] += 1
            done_count = counters["done"]

            if overall == "ok":
                # Buffer real data ("existing" labels are already on disk) and
                # defer the done-log "ok" until partials are durably flushed
                # (see _flush_and_commit).
                for label, (status, data) in label_results.items():
                    if status == "ok":
                        results_by_label[label].append((gid, data))
                pending_ok_gids.append(gid)
            else:
                # skip/fail have no partial data to lose -> safe to record now.
                reason = _pop_fail_reason(gid) if overall == "fail" else ""
                done_log.write(gid, overall, reason)

            # Progress
            pct = 100.0 * done_count / n_total
            print(f"[{done_count}/{n_total} ({pct:.1f}%)] gid={gid} {overall} "
                  f"(ok={counters['ok']} skip={counters['skip']} fail={counters['fail']})",
                  flush=True)

            # Checkpoint: flush ALL labels together, then commit deferred "ok".
            if len(pending_ok_gids) >= SAVE_EVERY:
                _flush_and_commit()

    def _record_mp_result(gid, label_results, reason=""):
        """Record worker results in main process (no locking needed).

        `reason` is forwarded from the worker (worker-local _fail_reasons
        dict can't cross process boundaries).
        """
        active_statuses = [s for s, _ in label_results.values()
                           if s != "existing"]
        if any(s == "fail" for s in active_statuses):
            overall = "fail"
        elif not active_statuses:
            overall = "ok"
        elif all(s == "ok" for s in active_statuses):
            overall = "ok"
        else:
            overall = "skip"

        counters[overall] += 1
        counters["done"] += 1
        done_count = counters["done"]

        if overall == "ok":
            for label, (status, data) in label_results.items():
                if status == "ok":
                    results_by_label[label].append((gid, data))
            pending_ok_gids.append(gid)
        else:
            done_log.write(gid, overall, reason if overall == "fail" else "")

        # Progress
        pct = 100.0 * done_count / n_total
        print(f"[{done_count}/{n_total} ({pct:.1f}%)] gid={gid} {overall} "
              f"(ok={counters['ok']} skip={counters['skip']} fail={counters['fail']})",
              flush=True)

        # Checkpoint: flush ALL labels together, then commit deferred "ok".
        if len(pending_ok_gids) >= SAVE_EVERY:
            _flush_and_commit()

    # ---- Batch I/O pre-screening ----
    # Batch-read star metadata from HDF5 to identify halos with no valid stars
    # in the emission sphere (R200). These are recorded as "skip" without
    # incurring per-halo HDF5 open/close overhead (~0.3s each).
    # Skipped for existing_only mode (IC files already on disk).
    if gids_to_process and not args.existing_only:
        prescreen_reader = _get_reader()
        cosmo = _get_cosmology_and_units(args.simpath, snap)
        n_before_prescreen = len(gids_to_process)

        candidate_gids = []
        prescreen_skip_count = 0
        t_prescreen_start = time.time()

        # Process in batches for bounded memory usage
        for batch_start in range(0, len(gids_to_process), args.prescreen_batch_size):
            batch = gids_to_process[batch_start:batch_start + args.prescreen_batch_size]
            try:
                candidates, skips = batch_prescreen_stars(
                    prescreen_reader, batch, cosmo, args.rmax_factor)
            except Exception as e:
                # On any failure (e.g. HDF5 error), fall back to per-halo processing
                print(f"[PRESCREEN WARN] Batch failed ({e}), passing all as candidates")
                candidates = batch
                skips = []

            candidate_gids.extend(candidates)

            # Record skips in done_log and update counters
            for gid in skips:
                done_log.write(gid, "skip")
            prescreen_skip_count += len(skips)

        t_prescreen_elapsed = time.time() - t_prescreen_start

        # Update counters (not under lock since this is main thread, before parallel)
        counters["skip"] += prescreen_skip_count
        counters["done"] += prescreen_skip_count

        gids_to_process = candidate_gids
        print(f"[PRESCREEN] {n_before_prescreen} halos -> {len(candidate_gids)} candidates, "
              f"{prescreen_skip_count} skipped (no stars in R200) in {t_prescreen_elapsed:.1f}s")

    # ---- Create multiprocessing pool (if parallel) ----
    # Multiprocessing eliminates GIL + HDF5 internal lock contention that
    # serialized ThreadPoolExecutor to ~14s/halo IC build time.
    # Each worker process gets independent HDF5 file handles via SnapReader.
    _pool = None
    if n_parallel > 1:
        from multiprocessing import Pool as MPPool
        # Set module-level state inherited by workers via fork COW
        _mp_state.update(
            common_kwargs=_common_kwargs,
            dtm_configs=dtm_configs,
            dtm_mode=dtm_mode,
            partial_gids=partial_gids_by_label,
        )
        _pool = MPPool(n_parallel, initializer=_mp_worker_init,
                       initargs=(args.simpath, snap, use_daemon,
                                 args.colt_exe, colt_env))
        print(f"[INFO] Multiprocessing pool: {n_parallel} worker processes")

    # ---- Phase 1: Process assigned halos ----
    if n_parallel <= 1:
        for gid in gids_to_process:
            _process_and_record(gid)
    else:
        for gid, label_results, reason in _pool.imap_unordered(
                _mp_process_halo, gids_to_process, chunksize=1):
            _record_mp_result(gid, label_results, reason)

    phase1_done = counters["done"]
    print(f"\n[PHASE1] Complete: ok={counters['ok']}, skip={counters['skip']}, "
          f"fail={counters['fail']}")

    # ---- Phase 2: Work stealing ----
    # After finishing assigned halos, steal remaining unprocessed halos.
    # This fills idle time (Phase 1 ~8h, time limit 24h → 16h for stealing).
    # Remaining halos are partitioned by array index to avoid overlap.
    # Uses numpy arrays to keep memory usage low (~300 MB vs ~2.3 GB with Python lists).
    if (args.batch_size and args.task_id is not None
            and args.num_tasks is not None and args.batch_size > 0):
        del done_gids  # free Phase 1 set (~4 GB) before loading Phase 2 done list
        done_arr = load_done_gids_arr(done_log_dir, snap,
                                       fail_retry_limit=args.fail_retry_limit,
                                       retry_skip=args.retry_skip)  # numpy array, ~170 MB
        gids_arr = np.array(gids, dtype=np.int64)
        done_mask = np.isin(gids_arr, done_arr)
        del done_arr
        remaining_idx = np.where(~done_mask)[0]
        del done_mask
        n_remaining = len(remaining_idx)

        if n_remaining > 0:
            # Partition by GID modulo: deterministic regardless of when each task
            # scans done_arr.  Old index-based stride caused ~16% duplicate work
            # because tasks entering Phase 2 at different times saw different
            # remaining arrays, mapping the same GID to multiple tasks.
            array_idx = args.task_id % args.batch_size
            remaining_gids = gids_arr[remaining_idx]
            my_mask = remaining_gids % args.batch_size == array_idx
            steal_gids = remaining_gids[my_mask].tolist()
            del gids_arr, remaining_idx, remaining_gids, my_mask  # free numpy arrays

            if steal_gids:
                n_total += len(steal_gids)
                print(f"[STEAL] {n_remaining} halos remaining globally, "
                      f"this task stealing {len(steal_gids)}")

                # Pre-screen stolen halos (same batch optimization as Phase 1)
                if not args.existing_only:
                    steal_reader = _get_reader()
                    cosmo = _get_cosmology_and_units(args.simpath, snap)  # lru_cached
                    steal_candidates = []
                    steal_skip_count = 0
                    for bs in range(0, len(steal_gids), args.prescreen_batch_size):
                        batch = steal_gids[bs:bs + args.prescreen_batch_size]
                        try:
                            cands, skps = batch_prescreen_stars(
                                steal_reader, batch, cosmo, args.rmax_factor)
                        except Exception:
                            cands, skps = batch, []
                        steal_candidates.extend(cands)
                        for gid in skps:
                            done_log.write(gid, "skip")
                        steal_skip_count += len(skps)
                    counters["skip"] += steal_skip_count
                    counters["done"] += steal_skip_count
                    if steal_skip_count > 0:
                        print(f"[STEAL PRESCREEN] {len(steal_gids)} -> "
                              f"{len(steal_candidates)} candidates, "
                              f"{steal_skip_count} skipped")
                    steal_gids = steal_candidates

                if n_parallel <= 1:
                    for gid in steal_gids:
                        _process_and_record(gid)
                else:
                    for gid, label_results, reason in _pool.imap_unordered(
                            _mp_process_halo, steal_gids, chunksize=1):
                        _record_mp_result(gid, label_results, reason)

                stolen = counters["done"] - phase1_done
                print(f"[STEAL] Processed {stolen} stolen halos")
            else:
                print(f"[STEAL] No halos to steal for array_idx={array_idx}")
        else:
            del gids_arr, remaining_idx
            print(f"[STEAL] All halos already done!")

    # Write remaining results for all DTM labels, then commit deferred "ok".
    _flush_and_commit()

    done_log.close()

    # Consolidate checkpoint fragments into one file per task per DTM label
    for label in dtm_labels:
        try:
            consolidate_task_partials(catalogs_dir_by_label[label], task_id)
        except Exception as e:
            print(f"[WARN] consolidation failed for {label} task {task_id}: {e}")
            print(f"[WARN] partial fragments remain; merge will still work")

    # Close multiprocessing pool (workers' SnapReaders close with their processes)
    if _pool is not None:
        _pool.close()
        _pool.join()

    # Close main-process SnapReader handle (used for prescreen)
    if hasattr(_thread_local, 'reader'):
        try:
            _thread_local.reader.close()
        except Exception:
            pass

    # Stop all COLT daemon processes
    for d in _all_daemons:
        try:
            d.stop()
        except Exception:
            pass

    # Cleanup /dev/shm cached files, IC dir, and per-task config dir
    cleanup_shm()
    if args.ics_dir.startswith("/dev/shm"):
        shutil.rmtree(args.ics_dir, ignore_errors=True)
    shutil.rmtree(args.config_dir, ignore_errors=True)

    print(f"\n[DONE] snap={snap} task={task_id}: "
          f"ok={counters['ok']}, skip={counters['skip']}, fail={counters['fail']}")


if __name__ == "__main__":
    main()
