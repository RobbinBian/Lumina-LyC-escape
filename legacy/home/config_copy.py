"""
Escape Fraction Catalog Pipeline - Configuration

This file contains all configurable paths and parameters.
Modify this file when running on a different supercomputer.
"""

import os

# =============================================================================
# PATHS - MODIFY THESE FOR YOUR SUPERCOMPUTER
# =============================================================================

# THESAN-XL simulation data path
SIMPATH = "/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output"

# Base directory for code and small files (logs, tables, configs)
CODE_BASE = "/home/yuanbian/project/LyC"

# Pool directory for large data files (ics, output, catalogs)
POOL_BASE = "/home/yuanbian/orcd/pool/LyC"

# COLT config template
COLT_TEMPLATE = os.path.join(CODE_BASE, "config-ion-eq-RHD-template.yaml")

# COLT executable path
COLT_EXE = "/orcd/home/002/yuanbian/colt/colt"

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
MIN_STARS = 10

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

# Dust to metal ratio
DUST_TO_METAL = 0.4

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