"""
Escape Fraction Catalog Pipeline - Configuration

This file contains all configurable paths and parameters.
Modify this file when running on a different supercomputer.
"""

import os

# =============================================================================
# PATHS - MODIFY THESE FOR YOUR SUPERCOMPUTER
# =============================================================================

# Lumina simulation data paths.
#
# 2026-07-29: the OFFICIAL location of the final data is the
# Lumina_{above,below}_z_4p75 trees under /orcd/data/mvogelsb/005/Lumina, and
# they are now read directly.  The Flagship_new/output tree reaches the same
# files through symlinks maintained by someone else, and those links cannot be
# trusted:
#   * every snap 080 link is broken -- BOTH snap_080.hdf5 and
#     fof_subhalo_tab_080.hdf5 point into /orcd/data/mvogelsb/001/... paths that
#     do not exist, which is why 080 was previously routed to a dead path so it
#     would fail loudly.
#   * the June 2026 relinking of that tree silently substituted a different
#     FOF+SUBFIND run.  Group indices are mass-ordered and got reshuffled: only
#     ~57% of star-bearing gids are shared with the previous version, and 15.4%
#     of halos land in a different mass bin (measured on snap 036).  Products
#     that mix the two vintages by gid are scrambled; snap 074 was.
#
# The official layout differs from Flagship_new/output, where snapshots and
# group catalogs sat side by side in one directory: upstream splits them into
# snapshots/ and group_files/.  The pipeline has ~9 call sites that build
# os.path.join(simpath, "fof_subhalo_tab_...") and expect the flat layout, so
# SIMPATH points at a flat view we own -- simtree/{above,below}/ -- holding
# symlinks into both official subdirectories.  Rebuild it with
# refresh_simtree.sh whenever upstream adds outputs.
#
# Keeping the view under our control is the point: the previous flat directory
# (Flagship_new/output) was maintained elsewhere and its links silently changed
# under us twice.  Verified that the group catalog's HDF5 virtual datasets, whose
# source paths are relative (./Group/<field>/...), resolve correctly through the
# symlinks -- Group_M_Crit200 reads identically either way.
#
# Gas particle data is stored in split-field format: PartType0/{field}_{snap:03d}.hdf5
# snapshot.py loadSubset handles this transparently via _has_split_fields fallback.
LUMINA_Z_HIGH = "/orcd/data/mvogelsb/005/Lumina/Lumina_above_z_4p75"  # snaps <= 121
LUMINA_Z_LOW  = "/orcd/data/mvogelsb/005/Lumina/Lumina_below_z_4p75"  # snaps  > 121

SIMPATH_Z_HIGH  = "/home/yuanbian/project/LyC/simtree/above"
SIMPATH_Z_LOW   = "/home/yuanbian/project/LyC/simtree/below"
GROUPCAT_Z_HIGH = os.path.join(LUMINA_Z_HIGH, "group_files")
GROUPCAT_Z_LOW  = os.path.join(LUMINA_Z_LOW,  "group_files")

# Retired routing. Every snapshot, 080 included, resolves in the official trees,
# so there is nothing left to special-case. Kept as empty sets because callers
# still reference them; the old per-snapshot exceptions are described above.
_NEW_SUBFIND_SNAPS = set()
_NEW_SUBFIND_V2_SNAPS = set()


def get_simpath(snap: int) -> str:
    """Directory holding snap_{snap:03d}.hdf5 and the PartType*/ split fields.

    Verified present for 024,036,048,057,066,074,080,086,092,097,102,106,111,
    116,121 (above z=4.75) and 126,131,136,141 (below).
    """
    return SIMPATH_Z_HIGH if snap <= 121 else SIMPATH_Z_LOW


def get_groupcat_dir(snap: int) -> str:
    """Directory holding fof_subhalo_tab_{snap:03d}.hdf5."""
    return GROUPCAT_Z_HIGH if snap <= 121 else GROUPCAT_Z_LOW


def get_groupcat_path(snap: int) -> str:
    """Full path to the FOF+SUBFIND group catalog for a snapshot.

    The tab file is a thin HDF5 virtual dataset; the real per-field data sits in
    group_files/Group/<field>/ and group_files/Subhalo/<field>/.
    """
    return os.path.join(get_groupcat_dir(snap), f"fof_subhalo_tab_{snap:03d}.hdf5")

# Legacy alias (snap 0-127 only)
SIMPATH = SIMPATH_Z_HIGH

def get_ic_path(ics_dir: str, snap: int, gid: int) -> str:
    """Return IC file path: ics_dir/snap{snap:03d}/colt_{snap:03d}_g{gid}.hdf5"""
    return os.path.join(ics_dir, f"snap{snap:03d}", f"colt_{snap:03d}_g{gid}.hdf5")

# Base directory for code and small files (logs, tables, configs)
CODE_BASE = "/home/yuanbian/project/LyC"

# Pool directory for large data files (ics, output, catalogs)
POOL_BASE = "/home/yuanbian/orcd/pool/LyC"

# COLT config template
COLT_TEMPLATE = os.path.join(CODE_BASE, "config-ion-eq-RHD-template.yaml")

# COLT executable path -- this is the fallback every script below uses
# unless it passes an explicit --colt-exe/env override. Do NOT point this at
# an MPI-linked colt build: OpenMPI's mpirun is unreliable on this cluster's
# compute nodes, and this exact default (previously the MPI build) is the
# confirmed cause of a batch of colt_rc:-6 crashes on massive halos processed
# through retry_fails.slurm/retry_missing.slurm/pipeline_halo_pi.slurm, none
# of which set COLT_EXE explicitly.
COLT_EXE = "/home/yuanbian/colt/colt_nompi"

# BPASS spectra file for COLT
BPASS_FILE = "/home/yuanbian/project/LyC/colt_tables/bpass-spectra-bin-imf_chab100.hdf5"

# Dust model file for COLT
DUST_MODEL = "/home/yuanbian/project/LyC/colt_tables/MW_WeingartnerDraine.hdf5"

# =============================================================================
# DERIVED PATHS
# =============================================================================

# Large data directories -> pool (these can be 100s of GB)
ICS_DIR = os.path.join(POOL_BASE, "ics")           # COLT input files
OUTPUT_DIR = os.path.join(POOL_BASE, "output")     # COLT output files (temp, deleted after extract)
CATALOGS_DIR = os.path.join(POOL_BASE, "catalogs") # Final ion_XXX.hdf5 files (100s of GB)

# Small files -> home directory
LOGS_DIR = os.path.join(CODE_BASE, "logs")         # Job logs
TABLES_DIR = os.path.join(CODE_BASE, "tables")     # Runlists and metadata
CONFIG_DIR = os.path.join(CODE_BASE, "run_configs") # Per-halo COLT configs

# For backwards compatibility
PIPELINE_BASE = CODE_BASE

# =============================================================================
# SELECTION CRITERIA
# =============================================================================

# Minimum number of star particles required
MIN_STARS = 1

# Minimum number of gas cells required (>=4 per THESAN catalog definition)
MIN_GAS_CELLS = 4

# =============================================================================
# COLT PARAMETERS
# =============================================================================

# Aperture: how many times R_200 to include
RMAX_FACTOR = 2.0

# Escape radius relative to bbox (0.5 = R_200 when rmax_factor=2.0)
ESCAPE_RADIUS_BBOX = 0.5

# Number of photons per star particle
N_PHOTONS_PER_STAR = 1000

# Maximum total photons
N_PHOTONS_MAX = 10_000_000

# HEALPix resolution for escape fraction maps
N_SIDE_MAP = 10

# Number of mu (cos theta) bins for angular escape fraction
N_MU = 100

# Dust-to-metal ratio: redshift-dependent formula
# DTM(z) = 0.9 * (z/2)^(-1.92)   (Vijayan+2019 / Aaron's prescription)
# DTM = 0 for dust-free runs
def dtm_formula(z):
    """Compute dust-to-metal ratio from redshift."""
    return 0.9 * (z / 2.0) ** (-1.92)


def get_dtm_label(dtm_value):
    """Return a short label for directory naming: 'dustfree' or 'dtm'."""
    if dtm_value == 0.0:
        return "dustfree"
    return "dtm"

# Stellar mass threshold for "massive" halos (Msun)
# Massive halos get full COLT output: map, mu, radial_avg
# Corresponds roughly to M_halo ~ 10^12 Msun at z~5
MASSIVE_MSTAR_THRESHOLD = 10**9.5  # ~3.16e9 Msun, so we can take mass bins centered on 10^10

# =============================================================================
# JOB PARAMETERS
# =============================================================================

# Default SLURM partition
SLURM_PARTITION = "mit_normal"

# CPUs per COLT job
CPUS_PER_TASK = 64

# Memory per job
MEM_PER_JOB = "375G"

# Time limit per job (HH:MM:SS)
TIME_LIMIT = "02:00:00"

# Number of halos per array job
HALOS_PER_JOB = 100

# =============================================================================
# SNAPSHOT RANGE
# =============================================================================

# Process all snapshots from SNAP_MIN to SNAP_MAX (inclusive)
# For THESAN-XL: snap 0-127 corresponds to z >= 5
SNAP_MIN = 8
SNAP_MAX = 121

# =============================================================================
# PHYSICAL CONSTANTS (DO NOT MODIFY)
# =============================================================================

KPC_IN_CM = 3.0856775814671916e21
MSUN_IN_G = 1.98847e33
M_PROTON_G = 1.67262192369e-24

# Energy bin edges for 3-bin escape fractions (eV)
# HI: 13.6 - 24.59 eV
# HeI: 24.59 - 54.42 eV
# HeII: > 54.42 eV
BIN_EDGES_EV = [13.6, 24.59, 54.42, float('inf')]


# =============================================================================
# PER-DTM PATH HELPERS
# =============================================================================

def get_catalogs_subdir(snap, dtm_label, catalogs_dir=None):
    """Partial catalog subdirectory: partial_snap{snap}_{dtm_label}

    catalogs_dir: optional override (default: production CATALOGS_DIR). Needed
    for the same reason get_done_log_dir takes one -- a campaign re-running a
    snapshot against a different group catalog must keep its partials out of
    the production tree, or a later merge there would mix the two vintages.
    Callers that accept --catalogs-dir MUST pass it through; the default silently
    writes to production."""
    return os.path.join(catalogs_dir or CATALOGS_DIR, f"partial_snap{snap:03d}_{dtm_label}")


def get_done_log_dir(dtm_label, tables_dir=None):
    """Done-log directory: done_logs_pipeline_{dtm_label}.

    tables_dir: optional override (default: production TABLES_DIR). Passing a
    custom dir isolates BOTH the runlist and the done-log skip/write state,
    which is required for backfill campaigns (re-running gids whose entries in
    the production done-logs would otherwise cause them to be skipped)."""
    return os.path.join(tables_dir or TABLES_DIR, f"done_logs_pipeline_{dtm_label}")