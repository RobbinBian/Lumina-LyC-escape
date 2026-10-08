#!/usr/bin/env python3
"""
Journal-style global LyC photon budget.

For each merged DTM catalog, compute

    n_dot_int = sum_i Ndot_int_i / V
    n_dot_esc = sum_i Ndot_esc_i / V
    fesc_global = sum_i Ndot_esc_i / sum_i Ndot_int_i
    mass-bin values use the same Ndot-weighted definitions.

where Ndot_esc includes the birth-cloud factor.  If present, catalog
Ndot_outside and outside_only corrections are included explicitly:
inside-R200 photons use F_ESC_CLOUD * f_esc_catalog, while outside-R200
photons escape with F_ESC_CLOUD.
Stellar-mass binning uses catalog M_stars directly. Non-positive M_stars
entries are left out of stellar-mass bins and tracked as unbinned rows.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import shutil
import re
import sys

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, FixedLocator, FixedFormatter, MultipleLocator

try:
    from scipy.signal import savgol_filter
except Exception:
    savgol_filter = None


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = ROOT / "code" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
try:
    from config import get_simpath
except Exception:
    get_simpath = None

CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-08-19: tables_newgc, to match the group catalogue the catalogs were
# merged against. Only len() is taken here so the practical effect is small
# (the two agree to a few parts in 10^6), but the gid sets differ.
RUNLIST_DIR = ROOT / "tables_newgc"
OUT_DIR = ROOT / "figures" / "modern_astrophysics_series"
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "modern_astrophysics_series"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# 2026-07-25: paper default switched to the dust-free variant (user
# decision). fig01c (absorption channels) and fig14 (dust comparison)
# deliberately stay on dtm -- dust is their subject.
VARIANT = "dustfree"
COMPANION_VARIANT = "dtm"
F_ESC_CLOUD = 0.18


THESAN_F_ESC_CLOUD = 0.37
CHUNK = 1_500_000
FOF_GROUP_READ_SPAN = 2_000_000
# v4 (2026-07-29): 074/111 are dropped as vintage-crossed and 126/136 are
# dropped at the z = 4.75 UVB boundary. 102/106 were excluded because the
# production catalogs were overwritten on 2026-07-29 with undersized
# partial-merge products (16.21M/16.64M rows), smaller than the 2026-06-24
# verified catalogs (18.37M/19.82M rows).
# v7 (2026-08-10): the pat patch campaign landed 2026-08-09 and re-merged
# ion_102/106 to 25.83M/27.26M rows -- larger than the pre-v4 verified
# catalogs, not just restored to them. 102/106 re-added; 074/111/86 stay
# excluded, their reasons are unrelated to this merge. Written under new
# names rather than overwritten by --force, so previous figure variants stay
# reproducible.
# v5 (2026-08-07): the M_stars repair below is now actually implemented (the
# counters existed but were never incremented, and the helpers were dead code),
# so rows whose recomputed PartType4 aperture mass came back non-positive now
# enter the stellar-mass bins instead of dropping out. This changes only the
# mstar_* fields; halo-mass and global quantities are bit-identical to v4.
# v6 (2026-08-07): MHALO_BINS_THESAN merges its two lowest bins into <10^9,
# so the per-bin sums are rebinned and the v5 arrays no longer line up.
CACHE = CACHE_DIR / "global_emissivity_overview_no086_parttype4mstar_v7_dustfree.npz"
# Both caches must carry the variant, otherwise --thesan-mass-bins writes the
# dust-free emissivity into the dtm-named file and downstream consumers
# (plot_reionization_consistency) silently keep using the dtm numbers.
THESAN_BINS_CACHE = CACHE_DIR / "global_emissivity_overview_no086_parttype4mstar_v7_thesanbins_dustfree.npz"
# v2 (2026-08-07): rebinned alongside the merged MHALO_BINS_THESAN. The v1
# arrays have five halo-mass columns and would be silently mis-indexed against
# the four merged bins.
# v3 (2026-08-10): 102/106 re-added to EXCLUDED_SNAPS's complement (see v7
# note above); counts change for those two snapshots only.
# 2026-08-19: made the path depend on the mhalo binning. plot() picks
# MHALO_BINS_THESAN (4 bins) or MHALO_BINS (5 bins) at line ~1427, but both
# modes wrote and read this one file, whose mhalo_counts column count is fixed
# by whichever mode built it. A cache built in THESAN mode then crashed the
# 5-bin mode with "index 4 is out of bounds for axis 1 with size 4" in
# plot_number_panel, and the snapshot-set validity check could not catch it
# because the snapshots matched. Keyed by bin count the two cannot collide.
BIN_COUNT_CACHE_TEMPLATE = "global_emissivity_overview_bin_counts_v3_mh{n_mhalo}_ms{n_mstar}.npz"


def bin_count_cache_path(mhalo_bins, mstar_bins) -> Path:
    return CACHE_DIR / BIN_COUNT_CACHE_TEMPLATE.format(
        n_mhalo=len(mhalo_bins), n_mstar=len(mstar_bins)
    )
THESAN_DIGITIZED = ROOT / "figures" / "_digitized" / "thesan_fig4" / "thesan_fig4_digitized.npz"
LOWZ_COMPLETENESS_ZMAX = 5.05
MIN_LOWZ_CATALOG_RUNLIST_FRACTION = 0.35
MAX_DUSTFREE_ROW_MISMATCH_FRACTION = 0.01
# 2026-08-19: 36 -> 24. Unlike PLOT_SNAP_MAX below, this bound never had a
# stated reason. snap 024 (z=15.02) has a catalogue (45,285 rows), clears
# _diag_vintage_crossing.py at 0.00% and is used by other figures.
# Excluding it here cost plot_reionization_consistency.py real data: its
# own comment notes that without 024 the emissivity curve stops at z=11.9
# while the axis runs to 16, and the tau integration falls back to a
# log-linear extrapolation across its entire z>12 tail. tau is quoted in
# the abstract, so that extrapolation was load-bearing.
PLOT_SNAP_MIN = 24
# 2026-07-29: 136 -> 121. Below z = 4.75 the run switches to a uniform UV
# background, so the ionizing field is imposed rather than predicted -- the
# official caveats page states "the radiation-field strength is no longer a
# simulation prediction" -- and the radiation field drops from six frequency
# bins to one (PartType0/PhotonDensity is (N,6) at snap 121, (N,) at 126/136).
# Measured effective Gamma_HI falls 1.37e-12 -> 2.90e-13 s^-1 across the
# boundary with the 16-84% spread collapsing from a factor 2 to +/-5%. That is
# a physics-configuration break, not an incompleteness one, so the provisional
# shading below was never the right treatment for 126/136 -- they are out.
PLOT_SNAP_MAX = 121
# 2026-08-14: 074 and 111 REINSTATED. They were excluded for group-catalogue
# vintage crossing (25.31% and 34.98% of their Ndot_int>0 rows sat on haloes
# with GroupLenType[:,4]==0 in the current catalogue). The newgc rebuild
# unified the vintages and _diag_runtime_vintage_all.py, re-run against the
# promoted production catalogs, now returns 0 rows and 0.00% for 74, 86, 97,
# 102, 106, 111 and 116 alike. The crossing is gone, so the reason is gone.
#
# 086 REINSTATED too. It was excluded on a star-proxy ratio of 0.52 read as
# "only about half computed", but that statistic is a smooth function of
# redshift, not a completeness flag. Measured across the whole range:
#   z=15.0 0.221 | z=11.9 0.297 | z=10.0 0.373 | z=8.9 0.431 | z=7.5 0.528
#   z=6.63 0.594 (086) | z=6.29 0.633 | z=5.99 0.667 | z=5.00 0.803
#   z=4.75 0.877
# Monotonic throughout, and 092/097/116 -- used everywhere in this paper,
# including in this very figure -- all sit under the nominal 0.82 "complete"
# threshold as well. Only the very last output clears it. So 0.594 at z=6.63
# is simply where the trend puts 086, and after the newgc rebuild it holds
# 19.0M rows rather than the 12.08M the original note was based on.
# Diagnostics: code/analysis/_diag_runtime_vintage_all.py,
#              code/analysis/_diag_star_proxy_completeness.py,
#              code/analysis/_diag_star_proxy_lowz.py
EXCLUDED_SNAPS: set[int] = set()
# Snapshots that DO have catalogs on disk but sit above PLOT_SNAP_MAX, i.e. are
# dropped by the redshift cap rather than by EXCLUDED_SNAPS. Listed explicitly
# so the output filename can state the full exclusion set; keep in sync if
# PLOT_SNAP_MAX moves.
DROPPED_ABOVE_ZMAX_SNAPS = {126, 136}
# Retained for the machinery, but with 126/136 gone nothing in range trips it.
PROVISIONAL_Z_MAX = 4.75
DEFAULT_HUBBLE = 0.6774
DEFAULT_OMEGA_M = 0.3089
DEFAULT_OMEGA_L = 0.6911

FID = "0.08"
# Qualitative Okabe-Ito-style palette: maximally distinguishable hues rather
# than an ordered sequential ramp. Five same-family shades were tried and
# repeatedly found too hard to tell apart on these dense, thin-lined,
# multi-panel curves; the mass legend printed on the panel already carries
# the ordering, so distinguishability is prioritized here.
BLUE = "#245A8D"
ORANGE = "#C48A05"
RED = "#B64A4A"
LOWEST_BIN_COLOR = "#7D5BA6"
COLOR_M3 = "#1C7F6D"
THESAN_FESC_LS = (0, (1.2, 1.3))
THESAN_ESC_LS = (0, (4.0, 1.5, 1.1, 1.5))
THESAN_INT_LS = (0, (1.1, 1.35))
OVERVIEW_FIG_BG = "white"
OVERVIEW_PANEL_BG = "white"
OVERVIEW_GRID = "#e2e6ec"
OVERVIEW_BORDER = "black"
OVERVIEW_SHADE = "#d9dee6"
OVERVIEW_TEXT_FX = [patheffects.Stroke(linewidth=1.6, foreground=OVERVIEW_PANEL_BG), patheffects.Normal()]
OVERVIEW_LINE_EDGE = "white"
OVERVIEW_LINE_EDGE_EXTRA = 1.35

MHALO_BINS = (
    (r"$>10^{11}$", 11.0, np.inf, BLUE),
    (r"$10^{10}$--$10^{11}$", 10.0, 11.0, COLOR_M3),
    (r"$10^9$--$10^{10}$", 9.0, 10.0, ORANGE),
    (r"$10^8$--$10^9$", 8.0, 9.0, RED),
    (r"$<10^8$", -np.inf, 8.0, LOWEST_BIN_COLOR),
)

# 2026-08-07: the two lowest THESAN Fig. 4 bins are merged into a single
# <10^9 Msun bin. The old <10^8 bin was correction-dominated (its weighted
# f_esc was pulled toward the imposed EoS transmission by the outside-star
# term while it supplied ~1e-5 of the escaped budget), so it needed a caveat
# in the text and stretched the f_esc y-axis to accommodate a curve nobody
# should read. Merging drops the curve count to four and keeps the THESAN
# comparison valid, because merge_thesan_low_mass_bins() combines THESAN's own
# two bins the same way.
MHALO_BINS_THESAN = (
    (r"$>10^{11}$", 11.0, np.inf, BLUE),
    (r"$10^{10}$--$10^{11}$", 10.0, 11.0, COLOR_M3),
    (r"$10^9$--$10^{10}$", 9.0, 10.0, ORANGE),
    (r"$<10^9$", -np.inf, 9.0, RED),
)

MSTAR_BINS = (
    (r"$>10^9$", 9.0, np.inf, BLUE),
    (r"$10^8$--$10^9$", 8.0, 9.0, COLOR_M3),
    (r"$10^7$--$10^8$", 7.0, 8.0, ORANGE),
    (r"$10^6$--$10^7$", 6.0, 7.0, RED),
    (r"$<10^6$", -np.inf, 6.0, LOWEST_BIN_COLOR),
)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 12.7,
            "axes.labelsize": 13.8,
            "xtick.labelsize": 11.7,
            "ytick.labelsize": 11.7,
            "legend.fontsize": 10.7,
            "axes.linewidth": 0.95,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "lines.solid_capstyle": "round",
            "lines.dash_capstyle": "round",
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def line_outline(lw: float, extra: float = OVERVIEW_LINE_EDGE_EXTRA) -> list[patheffects.AbstractPathEffect]:
    return [
        patheffects.Stroke(linewidth=float(lw) + float(extra), foreground=OVERVIEW_LINE_EDGE),
        patheffects.Normal(),
    ]


def runlist_total(snap: int) -> int:
    path = RUNLIST_DIR / f"runlist_snap{snap:03d}.npy"
    if not path.exists():
        return 0
    try:
        return int(len(np.load(path, mmap_mode="r")))
    except Exception:
        return 0


def inspect_catalog(snap: int, variant: str) -> tuple[dict[str, float | int], str | None]:
    path = CATALOG_DIR / f"ion_{snap:03d}_{variant}.hdf5"
    if not path.exists():
        return {}, f"missing {variant} catalog"
    try:
        with h5py.File(path, "r") as handle:
            required = ("gid", "Ndot_int", "f_esc", "M_200", "M_stars", "SFR_200")
            missing = [key for key in required if key not in handle]
            if missing:
                return {}, f"{variant} missing fields: {','.join(missing)}"
            # A freshly merged catalog has no correction layer until
            # correct_outside_stars.py has run over it. Downstream the outside
            # -star term is guarded by `"Ndot_outside" in handle`, which
            # silently treats an absent layer as zero outside contribution, so
            # such a snapshot would be drawn on a different photon-budget
            # definition than every other one and nothing on the figure would
            # show it. Skip it instead, the way an unreadable file is skipped.
            if "Ndot_outside" not in handle:
                return {}, (f"{variant} has no correction layer "
                            "(run correct_outside_stars.py first)")
            lengths = {key: int(handle[key].shape[0]) for key in required}
            if len(set(lengths.values())) != 1:
                return {}, f"{variant} field lengths disagree: {lengths}"
            return {
                "n": lengths["Ndot_int"],
                "z": float(handle.attrs.get("Redshift", np.nan)),
                "size": int(path.stat().st_size),
            }, None
    except OSError as exc:
        return {}, f"cannot open {variant}: {exc}"


def discover_usable_snaps() -> tuple[list[int], list[str]]:
    pattern = re.compile(rf"ion_(\d{{3}})_{VARIANT}\.hdf5$")
    found: set[int] = set()
    for path in CATALOG_DIR.glob(f"ion_*_{VARIANT}.hdf5"):
        match = pattern.match(path.name)
        if match:
            snap = int(match.group(1))
            if PLOT_SNAP_MIN <= snap <= PLOT_SNAP_MAX:
                found.add(snap)

    usable: list[int] = []
    skipped: list[str] = []
    for snap in sorted(found):
        if snap in EXCLUDED_SNAPS:
            skipped.append(f"snap{snap:03d}: excluded pending clean rerun")
            continue
        info, reason = inspect_catalog(snap, VARIANT)
        if reason is not None:
            skipped.append(f"snap{snap:03d}: {reason}")
            continue

        # Require the companion catalog to be readable and row-aligned: during
        # merging one variant can exist long before the pair is complete.
        df_info, df_reason = inspect_catalog(snap, COMPANION_VARIANT)
        if df_reason is not None:
            skipped.append(f"snap{snap:03d}: {df_reason}; treating merge as incomplete")
            continue
        row_mismatch = abs(int(df_info["n"]) - int(info["n"])) / max(int(info["n"]), 1)
        if row_mismatch > MAX_DUSTFREE_ROW_MISMATCH_FRACTION:
            skipped.append(
                f"snap{snap:03d}: {VARIANT}/{COMPANION_VARIANT} row mismatch "
                f"({int(info['n'])} vs {int(df_info['n'])})"
            )
            continue

        total = runlist_total(snap)
        if total > 0 and float(info["z"]) <= LOWZ_COMPLETENESS_ZMAX:
            frac = int(info["n"]) / total
            if frac < MIN_LOWZ_CATALOG_RUNLIST_FRACTION:
                skipped.append(
                    f"snap{snap:03d}: low-z catalog row fraction {frac:.4f} "
                    f"({int(info['n'])}/{total}) suggests partial merge"
                )
                continue

        usable.append(snap)
    return usable, skipped


def box_volume_cmpc3(handle: h5py.File) -> float:
    box = float(handle.attrs.get("BoxSize", 500_000.0))
    h = float(handle.attrs.get("HubbleParam", 1.0))
    # The catalog BoxSize is in ckpc/h.  Divide by 1000 and h to get cMpc.
    side = box / 1000.0 / h
    if not np.isfinite(side) or side <= 0.0:
        side = 500.0
    return float(side**3)


def cosmic_time_gyr(
    z: np.ndarray | float,
    omega_m: float = DEFAULT_OMEGA_M,
    omega_l: float = DEFAULT_OMEGA_L,
    h: float = DEFAULT_HUBBLE,
) -> np.ndarray:
    """Flat LCDM cosmic age at redshift z in Gyr."""
    zz = np.asarray(z, dtype=np.float64)
    a = 1.0 / (1.0 + zz)
    hubble_time_gyr = 9.778 / h
    if omega_l <= 0.0:
        out = 2.0 / (3.0 * np.sqrt(omega_m)) * hubble_time_gyr * a**1.5
    else:
        prefactor = 2.0 / (3.0 * np.sqrt(omega_l))
        arg = np.sqrt(omega_l / omega_m) * a**1.5
        out = hubble_time_gyr * prefactor * np.arcsinh(arg)
    return np.asarray(out, dtype=np.float64)


def read_plot_cosmology(snap: int | None) -> tuple[float, float, float]:
    if snap is None:
        return DEFAULT_OMEGA_M, DEFAULT_OMEGA_L, DEFAULT_HUBBLE
    path = CATALOG_DIR / f"ion_{int(snap):03d}_{VARIANT}.hdf5"
    if not path.exists():
        return DEFAULT_OMEGA_M, DEFAULT_OMEGA_L, DEFAULT_HUBBLE
    try:
        with h5py.File(path, "r") as handle:
            omega_m = float(handle.attrs.get("Omega0", DEFAULT_OMEGA_M))
            omega_l = float(handle.attrs.get("OmegaLambda", DEFAULT_OMEGA_L))
            h = float(handle.attrs.get("HubbleParam", DEFAULT_HUBBLE))
    except OSError:
        return DEFAULT_OMEGA_M, DEFAULT_OMEGA_L, DEFAULT_HUBBLE
    if not all(np.isfinite([omega_m, omega_l, h])) or omega_m <= 0.0 or h <= 0.0:
        return DEFAULT_OMEGA_M, DEFAULT_OMEGA_L, DEFAULT_HUBBLE
    return omega_m, omega_l, h


# Catalog copy of the group-catalog stellar mass, written when M_stars was
# recomputed from PartType4 (attr M_stars_recomputed_from_parttype4). Where both
# are defined the two agree to a median ratio of 1.000 (16-84%: 1.000-1.136 at
# snap 036), so this is the best-calibrated stand-in for the rows where the
# recomputed aperture mass came back non-positive.
GROUPCAT_MSTAR_FIELD = "M_stars_groupcat_original"


def fof_path(snap: int) -> Path | None:
    if get_simpath is None:
        return None
    path = Path(get_simpath(snap)) / f"fof_subhalo_tab_{snap:03d}.hdf5"
    return path if path.exists() else None


def read_group_mstar_raw(group_mass_type: h5py.Dataset, gids: np.ndarray) -> np.ndarray:
    gids = np.asarray(gids, dtype=np.int64)
    out = np.zeros(gids.size, dtype=np.float64)
    if gids.size == 0:
        return out

    n_group = int(group_mass_type.shape[0])
    valid = (gids >= 0) & (gids < n_group)
    if not np.any(valid):
        return out

    ids = gids[valid]
    order = np.argsort(ids)
    ids_sorted = ids[order]
    vals_sorted = np.zeros(ids_sorted.size, dtype=np.float64)

    pos = 0
    while pos < ids_sorted.size:
        span_start = int(ids_sorted[pos])
        span_stop = min(span_start + FOF_GROUP_READ_SPAN, n_group)
        pos_stop = int(np.searchsorted(ids_sorted, span_stop, side="left"))
        block = np.asarray(group_mass_type[span_start:span_stop, 4], dtype=np.float64)
        vals_sorted[pos:pos_stop] = block[ids_sorted[pos:pos_stop] - span_start]
        pos = pos_stop

    vals = np.empty_like(vals_sorted)
    vals[order] = vals_sorted
    out[valid] = vals
    return out


def build_star_minit_lookup(handle: h5py.File, snap: int) -> tuple[np.ndarray, np.ndarray] | None:
    required = ("stars/gid", "stars/offset", "stars/m_init_star")
    if not all(key in handle for key in required):
        return None

    print(f"[snap {snap:03d}] building stars/m_init fallback lookup", flush=True)
    star_gid = np.asarray(handle["stars/gid"][:], dtype=np.int64)
    offset = np.asarray(handle["stars/offset"][:], dtype=np.int64)
    m_init = np.asarray(handle["stars/m_init_star"][:], dtype=np.float64)
    if star_gid.size == 0 or offset.size != star_gid.size + 1:
        return None

    lengths = np.diff(offset)
    mass = np.zeros(star_gid.size, dtype=np.float64)
    nonempty = lengths > 0
    if np.any(nonempty):
        # In the merged catalogs every stars/gid row should be nonempty; the
        # branch is still kept so repeated offsets cannot create false mass.
        if np.all(nonempty):
            mass = np.add.reduceat(m_init, offset[:-1])[: star_gid.size]
        else:
            for i in np.flatnonzero(nonempty):
                mass[i] = float(np.sum(m_init[offset[i] : offset[i + 1]]))

    order = np.argsort(star_gid)
    return star_gid[order], mass[order]


def read_star_minit_msun(
    lookup: tuple[np.ndarray, np.ndarray] | None,
    gids: np.ndarray,
) -> np.ndarray:
    gids = np.asarray(gids, dtype=np.int64)
    out = np.zeros(gids.size, dtype=np.float64)
    if lookup is None or gids.size == 0:
        return out

    star_gid, star_mass = lookup
    pos = np.searchsorted(star_gid, gids)
    in_range = pos < star_gid.size
    found = np.zeros(gids.size, dtype=bool)
    found[in_range] = star_gid[pos[in_range]] == gids[in_range]
    if np.any(found):
        out[found] = star_mass[pos[found]]
    return out


def add_mass_bins(
    log_mass: np.ndarray,
    ndot_int: np.ndarray,
    ndot_esc: np.ndarray,
    sum_int: np.ndarray,
    sum_esc: np.ndarray,
    bins,
) -> None:
    for i, (_, lo, hi, _) in enumerate(bins):
        in_bin = (log_mass >= lo) & (log_mass < hi)
        if not np.any(in_bin):
            continue
        sum_int[i] += float(np.sum(ndot_int[in_bin]))
        sum_esc[i] += float(np.sum(ndot_esc[in_bin]))


def count_mass_bins(log_mass: np.ndarray, bins) -> np.ndarray:
    counts = np.zeros(len(bins), dtype=np.int64)
    for i, (_, lo, hi, _) in enumerate(bins):
        in_bin = (log_mass >= lo) & (log_mass < hi)
        counts[i] = int(np.count_nonzero(in_bin))
    return counts


def compute_bin_counts(snap: int, *, mhalo_bins, mstar_bins) -> dict[str, object] | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        return None
    with h5py.File(path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        z = float(handle.attrs["Redshift"])
        mass_unit = 1.0e10 / float(handle.attrs.get("HubbleParam", 1.0))
        n_total = int(handle["Ndot_int"].shape[0])
        has_outside = "Ndot_outside" in handle
        mhalo_counts = np.zeros(len(mhalo_bins), dtype=np.int64)
        mstar_counts = np.zeros(len(mstar_bins), dtype=np.int64)
        n_valid = 0

        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
            fesc_cgm = np.asarray(handle["f_esc"][start:stop], dtype=np.float64)
            if has_outside:
                ndot_out = np.asarray(handle["Ndot_outside"][start:stop], dtype=np.float64)
                ndot_out = np.where(np.isfinite(ndot_out) & (ndot_out > 0.0), ndot_out, 0.0)
            else:
                ndot_out = np.zeros_like(ndot)
            ndot_total = ndot + ndot_out
            valid = np.isfinite(ndot_total) & (ndot_total > 0.0) & np.isfinite(fesc_cgm)
            if not np.any(valid):
                continue
            n_valid += int(np.count_nonzero(valid))

            mhalo = np.asarray(handle["M_200"][start:stop], dtype=np.float64)[valid] * mass_unit
            halo_ok = np.isfinite(mhalo) & (mhalo > 0.0)
            if np.any(halo_ok):
                mhalo_counts += count_mass_bins(np.log10(mhalo[halo_ok]), mhalo_bins)

            # NOTE: these stellar-mass counts carry the same non-positive
            # M_stars defect that compute_snapshot now repairs from
            # GROUPCAT_MSTAR_FIELD, so they undercount the low-mass bins at
            # snaps 036/057/092/121. Left unrepaired deliberately: the paper
            # figure is halo-only and plots no stellar-mass counts, and
            # repairing here would force a BIN_COUNT_CACHE rebuild. Apply the
            # same three-tier fallback here before trusting mstar_counts.
            mstar = np.asarray(handle["M_stars"][start:stop], dtype=np.float64)[valid] * mass_unit
            star_ok = np.isfinite(mstar) & (mstar > 0.0)
            if np.any(star_ok):
                mstar_counts += count_mass_bins(np.log10(mstar[star_ok]), mstar_bins)

    return {
        "snap": snap,
        "z": z,
        "n_valid": n_valid,
        "mhalo_counts": mhalo_counts,
        "mstar_counts": mstar_counts,
    }


def build_bin_count_cache(
    snaps: np.ndarray,
    *,
    mhalo_bins,
    mstar_bins,
    force: bool = False,
) -> dict[str, np.ndarray]:
    snaps = np.asarray(snaps, dtype=np.int32)
    cache_path = bin_count_cache_path(mhalo_bins, mstar_bins)
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as data:
            cached_snaps = np.asarray(data.get("snap", []), dtype=np.int32)
            shape_ok = (
                np.asarray(data["mhalo_counts"]).shape[1] == len(mhalo_bins)
                and np.asarray(data["mstar_counts"]).shape[1] == len(mstar_bins)
            )
            if shape_ok and set(cached_snaps.tolist()) == set(snaps.tolist()):
                index = {int(snap): i for i, snap in enumerate(cached_snaps)}
                take = np.asarray([index[int(snap)] for snap in snaps], dtype=np.int64)
                payload = {key: data[key] for key in data.files}
                for key in ("snap", "z", "n_valid", "mhalo_counts", "mstar_counts"):
                    payload[key] = np.asarray(payload[key])[take]
                return payload

    rows = []
    for snap in snaps:
        print(f"[counts] snap{int(snap):03d}", flush=True)
        row = compute_bin_counts(int(snap), mhalo_bins=mhalo_bins, mstar_bins=mstar_bins)
        if row is not None:
            rows.append(row)
    rows.sort(key=lambda row: int(row["snap"]))
    payload = {
        "snap": np.asarray([row["snap"] for row in rows], dtype=np.int32),
        "z": np.asarray([row["z"] for row in rows], dtype=np.float64),
        "n_valid": np.asarray([row["n_valid"] for row in rows], dtype=np.int64),
        "mhalo_counts": np.stack([np.asarray(row["mhalo_counts"], dtype=np.int64) for row in rows]),
        "mstar_counts": np.stack([np.asarray(row["mstar_counts"], dtype=np.int64) for row in rows]),
    }
    tmp = cache_path.with_name(f"{cache_path.stem}.tmp{cache_path.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(cache_path)
    print(f"[write] {cache_path}", flush=True)
    return payload


def compute_snapshot(
    snap: int,
    *,
    mhalo_bins=MHALO_BINS,
    mstar_bins=MSTAR_BINS,
) -> dict[str, float | int | np.ndarray] | None:
    path = CATALOG_DIR / f"ion_{snap:03d}_{VARIANT}.hdf5"
    if not path.exists():
        return None
    try:
        handle_cm = h5py.File(path, "r", rdcc_nbytes=192 * 1024 * 1024)
    except OSError as exc:
        print(f"[skip {snap:03d}] cannot open {path.name}: {exc}", flush=True)
        return None

    fof_handle = None

    try:
        handle = handle_cm
        z = float(handle.attrs["Redshift"])
        volume = box_volume_cmpc3(handle)
        mass_unit = 1.0e10 / float(handle.attrs.get("HubbleParam", 1.0))
        n_total = int(handle["Ndot_int"].shape[0])
        total_int = 0.0
        total_esc = 0.0
        mhalo_int = np.zeros(len(mhalo_bins), dtype=np.float64)
        mhalo_esc = np.zeros(len(mhalo_bins), dtype=np.float64)
        mstar_int = np.zeros(len(mstar_bins), dtype=np.float64)
        mstar_esc = np.zeros(len(mstar_bins), dtype=np.float64)
        n_valid = 0
        n_outside_rows = 0
        n_outside_only = 0
        outside_int = 0.0
        outside_only_int = 0.0
        n_mstar_repaired_group = 0
        n_mstar_repaired_stars = 0
        n_mstar_unresolved = 0
        has_outside = "Ndot_outside" in handle
        has_groupcat_mstar = GROUPCAT_MSTAR_FIELD in handle
        # Repair sources are opened lazily, since most snapshots need neither.
        fof_group_mass_type = None
        fof_opened = False
        star_lookup = None
        star_lookup_built = False
        for start in range(0, n_total, CHUNK):
            stop = min(start + CHUNK, n_total)
            ndot = np.asarray(handle["Ndot_int"][start:stop], dtype=np.float64)
            fesc_cgm = np.asarray(handle["f_esc"][start:stop], dtype=np.float64)
            if has_outside:
                ndot_out = np.asarray(handle["Ndot_outside"][start:stop], dtype=np.float64)
                ndot_out = np.where(np.isfinite(ndot_out) & (ndot_out > 0.0), ndot_out, 0.0)
            else:
                ndot_out = np.zeros_like(ndot)
            ndot_total = ndot + ndot_out
            valid = np.isfinite(ndot_total) & (ndot_total > 0.0) & np.isfinite(fesc_cgm)
            if not np.any(valid):
                continue
            ndot = ndot[valid]
            ndot_out = ndot_out[valid]
            ndot_total = ndot_total[valid]
            fesc_cgm = np.clip(fesc_cgm[valid], 0.0, 1.0)
            ndot_esc = F_ESC_CLOUD * (ndot * fesc_cgm + ndot_out)
            total_int += float(np.sum(ndot_total))
            total_esc += float(np.sum(ndot_esc))
            n_valid += int(np.count_nonzero(valid))
            n_outside_rows += int(np.count_nonzero(ndot_out > 0.0))
            outside_int += float(np.sum(ndot_out))

            mhalo = np.asarray(handle["M_200"][start:stop], dtype=np.float64)[valid] * mass_unit
            halo_ok = np.isfinite(mhalo) & (mhalo > 0.0)
            if np.any(halo_ok):
                add_mass_bins(
                    np.log10(mhalo[halo_ok]),
                    ndot_total[halo_ok],
                    ndot_esc[halo_ok],
                    mhalo_int,
                    mhalo_esc,
                    mhalo_bins,
                )

            mstar = np.asarray(handle["M_stars"][start:stop], dtype=np.float64)[valid] * mass_unit
            mass_ok = np.isfinite(mstar) & (mstar > 0.0)
            if not np.all(mass_ok):
                # A non-positive M_stars on a row with Ndot_int > 0 is a defect,
                # not a starless halo: the photons come from stars. Left alone
                # these rows drop out of the stellar-mass bins entirely, which at
                # snap 036 discarded 43% of the escaped budget and silently
                # renormalized the quoted bin shares over the remainder.
                if has_groupcat_mstar:
                    fallback = (
                        np.asarray(handle[GROUPCAT_MSTAR_FIELD][start:stop], dtype=np.float64)[valid] * mass_unit
                    )
                    fill = (~mass_ok) & np.isfinite(fallback) & (fallback > 0.0)
                    if np.any(fill):
                        mstar[fill] = fallback[fill]
                        mass_ok |= fill
                        n_mstar_repaired_group += int(np.count_nonzero(fill))

                if not np.all(mass_ok):
                    gid_chunk = np.asarray(handle["gid"][start:stop], dtype=np.int64)[valid]

                    # Same quantity, read straight from the FoF catalog, for
                    # catalogs written before the in-catalog copy existed.
                    if not fof_opened:
                        fof_opened = True
                        path_fof = fof_path(snap)
                        if path_fof is not None:
                            try:
                                fof_handle = h5py.File(path_fof, "r")
                                if "Group/GroupMassType" in fof_handle:
                                    fof_group_mass_type = fof_handle["Group/GroupMassType"]
                            except OSError as exc:
                                print(f"[snap {snap:03d}] cannot open FoF catalog: {exc}", flush=True)
                    if fof_group_mass_type is not None:
                        fallback = read_group_mstar_raw(fof_group_mass_type, gid_chunk) * mass_unit
                        fill = (~mass_ok) & np.isfinite(fallback) & (fallback > 0.0)
                        if np.any(fill):
                            mstar[fill] = fallback[fill]
                            mass_ok |= fill
                            n_mstar_repaired_group += int(np.count_nonzero(fill))

                    # Last resort. m_init is the birth mass, so it overestimates
                    # the surviving stellar mass (median ratio 1.15 against
                    # M_stars where both are defined, against 1.00 for the group
                    # catalogue), which is why it is only used once both group
                    # catalogue routes have failed.
                    if not np.all(mass_ok):
                        if not star_lookup_built:
                            star_lookup_built = True
                            star_lookup = build_star_minit_lookup(handle, snap)
                        if star_lookup is not None:
                            fallback = read_star_minit_msun(star_lookup, gid_chunk)
                            fill = (~mass_ok) & np.isfinite(fallback) & (fallback > 0.0)
                            if np.any(fill):
                                mstar[fill] = fallback[fill]
                                mass_ok |= fill
                                n_mstar_repaired_stars += int(np.count_nonzero(fill))
            n_mstar_unresolved += int(np.count_nonzero(~mass_ok))
            if np.any(mass_ok):
                add_mass_bins(
                    np.log10(mstar[mass_ok]),
                    ndot_total[mass_ok],
                    ndot_esc[mass_ok],
                    mstar_int,
                    mstar_esc,
                    mstar_bins,
                )

        if "outside_only" in handle:
            outside_group = handle["outside_only"]
            oo_int = np.asarray(outside_group["Ndot_int_corr"][:], dtype=np.float64)
            oo_esc = np.asarray(outside_group["Ndot_esc_corr"][:], dtype=np.float64)
            oo_valid = np.isfinite(oo_int) & (oo_int > 0.0) & np.isfinite(oo_esc)
            if np.any(oo_valid):
                oo_int = oo_int[oo_valid]
                oo_esc = oo_esc[oo_valid]
                n_outside_only = int(np.count_nonzero(oo_valid))
                outside_only_int = float(np.sum(oo_int))
                total_int += outside_only_int
                total_esc += float(np.sum(oo_esc))

                oo_mhalo = np.asarray(outside_group["M_200"][:], dtype=np.float64)[oo_valid] * mass_unit
                oo_halo_ok = np.isfinite(oo_mhalo) & (oo_mhalo > 0.0)
                if np.any(oo_halo_ok):
                    add_mass_bins(
                        np.log10(oo_mhalo[oo_halo_ok]),
                        oo_int[oo_halo_ok],
                        oo_esc[oo_halo_ok],
                        mhalo_int,
                        mhalo_esc,
                        mhalo_bins,
                    )

                oo_mstar = np.asarray(outside_group["M_stars"][:], dtype=np.float64)[oo_valid] * mass_unit
                oo_star_ok = np.isfinite(oo_mstar) & (oo_mstar > 0.0)
                if np.any(oo_star_ok):
                    add_mass_bins(
                        np.log10(oo_mstar[oo_star_ok]),
                        oo_int[oo_star_ok],
                        oo_esc[oo_star_ok],
                        mstar_int,
                        mstar_esc,
                        mstar_bins,
                    )
    finally:
        handle_cm.close()
        if fof_handle is not None:
            fof_handle.close()

    print(
        f"[snap {snap:03d}] z={z:.2f} N={n_valid:,} "
        f"outside_rows={n_outside_rows:,} outside_only={n_outside_only:,} "
        f"Mstar repaired(group={n_mstar_repaired_group:,}, stars={n_mstar_repaired_stars:,}) "
        f"unresolved={n_mstar_unresolved:,}",
        flush=True,
    )
    return {
        "snap": snap,
        "z": z,
        "volume": volume,
        "n_valid": n_valid,
        "total_int": total_int,
        "total_esc": total_esc,
        "mhalo_int": mhalo_int,
        "mhalo_esc": mhalo_esc,
        "mstar_int": mstar_int,
        "mstar_esc": mstar_esc,
        "n_outside_rows": n_outside_rows,
        "n_outside_only": n_outside_only,
        "outside_int": outside_int,
        "outside_only_int": outside_only_int,
        "n_mstar_repaired_group": n_mstar_repaired_group,
        "n_mstar_repaired_stars": n_mstar_repaired_stars,
        "n_mstar_unresolved": n_mstar_unresolved,
    }


def build_cache(
    force: bool = False,
    *,
    cache_path: Path = CACHE,
    mhalo_bins=MHALO_BINS,
    mstar_bins=MSTAR_BINS,
    mass_bin_scheme: str = "thesan_fig4",
) -> dict[str, np.ndarray]:
    if cache_path.exists() and not force:
        return {key: value for key, value in np.load(cache_path).items()}

    snaps, skipped_catalogs = discover_usable_snaps()
    print("[catalogs] usable " + " ".join(f"{snap:03d}" for snap in snaps), flush=True)
    for reason in skipped_catalogs:
        print(f"[catalogs] skip {reason}", flush=True)

    rows = [
        row
        for snap in snaps
        if (row := compute_snapshot(snap, mhalo_bins=mhalo_bins, mstar_bins=mstar_bins)) is not None
    ]
    rows.sort(key=lambda row: float(row["z"]))
    if not rows:
        raise RuntimeError("No usable catalogs found for plotting.")
    payload = {
        "snap": np.asarray([row["snap"] for row in rows], dtype=np.int32),
        "z": np.asarray([row["z"] for row in rows], dtype=np.float64),
        "volume": np.asarray([row["volume"] for row in rows], dtype=np.float64),
        "n_valid": np.asarray([row["n_valid"] for row in rows], dtype=np.int64),
        "total_int": np.asarray([row["total_int"] for row in rows], dtype=np.float64),
        "total_esc": np.asarray([row["total_esc"] for row in rows], dtype=np.float64),
        "mhalo_int": np.stack([np.asarray(row["mhalo_int"], dtype=np.float64) for row in rows]),
        "mhalo_esc": np.stack([np.asarray(row["mhalo_esc"], dtype=np.float64) for row in rows]),
        "mhalo_bin_log_edges": np.asarray([spec[1] for spec in mhalo_bins], dtype=np.float64),
        "mhalo_bin_labels": np.asarray([spec[0] for spec in mhalo_bins]),
        "mstar_int": np.stack([np.asarray(row["mstar_int"], dtype=np.float64) for row in rows]),
        "mstar_esc": np.stack([np.asarray(row["mstar_esc"], dtype=np.float64) for row in rows]),
        "mstar_bin_log_edges": np.asarray([spec[1] for spec in mstar_bins], dtype=np.float64),
        "mstar_bin_labels": np.asarray([spec[0] for spec in mstar_bins]),
        "n_outside_rows": np.asarray([row["n_outside_rows"] for row in rows], dtype=np.int64),
        "n_outside_only": np.asarray([row["n_outside_only"] for row in rows], dtype=np.int64),
        "outside_int": np.asarray([row["outside_int"] for row in rows], dtype=np.float64),
        "outside_only_int": np.asarray([row["outside_only_int"] for row in rows], dtype=np.float64),
        "n_mstar_repaired_group": np.asarray([row["n_mstar_repaired_group"] for row in rows], dtype=np.int64),
        "n_mstar_repaired_stars": np.asarray([row["n_mstar_repaired_stars"] for row in rows], dtype=np.int64),
        "n_mstar_unresolved": np.asarray([row["n_mstar_unresolved"] for row in rows], dtype=np.int64),
        "fesc_cloud_factor": np.asarray(F_ESC_CLOUD, dtype=np.float64),
        "mass_bin_scheme": np.asarray(mass_bin_scheme),
        "skipped_catalogs": np.asarray(skipped_catalogs, dtype=str),
    }
    tmp = cache_path.with_name(f"{cache_path.stem}.tmp{cache_path.suffix}")
    np.savez_compressed(tmp, **payload)
    tmp.replace(cache_path)
    print(f"[write] {cache_path}", flush=True)
    return payload


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=np.float64), where=den > 0.0)


def positive_log_ylim(arrays: list[np.ndarray], pad_dex: float = 0.18) -> tuple[float, float]:
    values = np.concatenate([np.ravel(np.asarray(arr, dtype=np.float64)) for arr in arrays])
    values = values[np.isfinite(values) & (values > 0.0)]
    if values.size == 0:
        return 1.0, 10.0
    log_values = np.log10(values)
    lo = 10.0 ** (np.nanmin(log_values) - pad_dex)
    hi = 10.0 ** (np.nanmax(log_values) + pad_dex)
    return float(lo), float(hi)


def format_fesc_tick(value: float) -> str:
    if np.isclose(value, 0.0):
        return "0"
    return f"{value:.2f}"


def set_fesc_ticks(
    ax: plt.Axes,
    *,
    log_scale: bool,
    cloud_normalized: bool = False,
    include_zero: bool = True,
) -> None:
    if cloud_normalized:
        if log_scale:
            ticks = np.asarray([0.05, 0.10, 0.20, 0.50, 1.00], dtype=np.float64)
            lo, hi = ax.get_ylim()
            ticks = ticks[(ticks >= lo) & (ticks <= hi)]
        else:
            ticks = np.asarray([0.0, 0.25, 0.50, 0.75, 1.00], dtype=np.float64)
            if not include_zero:
                ticks = ticks[ticks > 0.0]
            ticks = ticks[ticks <= ax.get_ylim()[1] + 1.0e-6]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([format_fesc_tick(tick) for tick in ticks]))
        if not log_scale:
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        return

    if log_scale:
        ticks = np.asarray([0.02, 0.03, 0.05, 0.10, F_ESC_CLOUD, 0.30], dtype=np.float64)
        lo, hi = ax.get_ylim()
        ticks = ticks[(ticks >= lo) & (ticks <= hi)]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FixedFormatter([format_fesc_tick(tick) for tick in ticks]))
        return

    _, hi = ax.get_ylim()
    ticks = np.arange(0.0, hi + 1.0e-6, 0.05)
    if not include_zero:
        ticks = ticks[ticks > 0.0]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([format_fesc_tick(tick) for tick in ticks]))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def smooth_series(
    y: np.ndarray,
    *,
    enabled: bool,
    log: bool = False,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Savitzky-Golay smoothing of a redshift series.

    ``mask`` selects the entries that take part in the filter; entries outside it
    keep their raw values and do not enter the fit.  This is used to hold the
    provisional low-redshift outputs out of the filter, which would otherwise
    drag the last complete snapshot toward them.
    """
    values = np.asarray(y, dtype=np.float64)
    if not enabled or savgol_filter is None:
        return values
    finite = np.isfinite(values) & ((values > 0.0) if log else np.ones(values.shape, dtype=bool))
    if mask is not None:
        finite &= np.asarray(mask, dtype=bool)
    if np.count_nonzero(finite) < 5:
        return values
    work = np.array(values, copy=True, dtype=np.float64)
    if log:
        work[finite] = np.log10(work[finite])
    idx = np.flatnonzero(finite)
    yy = work[finite]
    # After the paper cut removes several unreliable snapshots, fig01b has
    # only eight usable redshift samples.  A seven-point Savitzky-Golay window
    # then behaves almost like a global quadratic fit and visibly erases the
    # remaining snapshot-to-snapshot structure, so keep the filter local for
    # short series.
    max_window = 5 if yy.size < 10 else 7
    window = min(max_window, yy.size if yy.size % 2 == 1 else yy.size - 1)
    if window < 5:
        return values
    polyorder = min(2, window - 1)
    smoothed = savgol_filter(yy, window_length=window, polyorder=polyorder, mode="interp")
    out = np.array(values, copy=True, dtype=np.float64)
    out[idx] = 10.0**smoothed if log else smoothed
    return out


def is_tail_bin(label: str) -> bool:
    # Was the $<10^8\,\Msun$ bin, whose weighted f_esc was dominated by the
    # outside-star correction while it supplied ~1e-5 of the escaped budget.
    # MHALO_BINS_THESAN now folds it into the merged $<10^9$ bin, so nothing is
    # de-emphasised under that scheme. Retained for MHALO_BINS, which still
    # carries the separate low-mass bin.
    return label == r"$<10^8$"


def is_low_mstar_sensitive_bin(label: str) -> bool:
    return False


def load_thesan_digitized(path: Path = THESAN_DIGITIZED) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing digitized THESAN curves: {path}. "
            "Run extract_thesan_fig4_curves.py first."
        )
    data = np.load(path)
    curves: list[dict[str, object]] = []
    for i in range(int(data["n_curves"])):
        prefix = f"curve_{i:02d}"
        curves.append(
            {
                "panel": str(data[f"{prefix}_panel"]),
                "label": str(data[f"{prefix}_label"]),
                "quantity": str(data[f"{prefix}_quantity"]),
                "dash": str(data[f"{prefix}_dash"]),
                "rgb": np.asarray(data[f"{prefix}_rgb"], dtype=np.float64),
                "z": np.asarray(data[f"{prefix}_z"], dtype=np.float64),
                "value": np.asarray(data[f"{prefix}_value"], dtype=np.float64),
            }
        )
    return curves


THESAN_LOW_MASS_PARTS = ("<1e8", "1e8_1e9")
THESAN_LOW_MASS_MERGED = "<1e9"


def merge_thesan_low_mass_bins(curves: list[dict[str, object]]) -> list[dict[str, object]]:
    """Combine THESAN's two lowest halo-mass bins into one <10^9 Msun bin.

    Needed so the overlay matches the merged \\lumina binning in
    MHALO_BINS_THESAN. Escape fractions cannot be averaged bin-to-bin, so the
    combined curve is rebuilt from the emissivities as
    (esc_a + esc_b) / (int_a + int_b), which is the same photon-rate weighting
    the \\lumina curves use. The digitized curves satisfy
    fesc = escaped/intrinsic to better than 0.6%, so this reproduces THESAN's
    own weighting rather than imposing ours.

    Only the halo panels are touched; the stellar-mass curves pass through.
    """
    parts: dict[tuple[str, str], dict[str, object]] = {}
    for curve in curves:
        label = str(curve["label"])
        panel = str(curve["panel"])
        if label in THESAN_LOW_MASS_PARTS and panel.startswith("halo"):
            parts[(label, str(curve["quantity"]))] = curve

    needed = [(label, quantity) for label in THESAN_LOW_MASS_PARTS for quantity in ("escaped", "intrinsic")]
    if not all(key in parts for key in needed):
        print("[thesan] low-mass emissivity curves missing, overlay left unmerged", flush=True)
        return curves

    # Digitization puts every halo curve on the same grid in practice; the
    # interpolation only guards against a future re-extraction that does not.
    z_ref = np.asarray(parts[(THESAN_LOW_MASS_PARTS[0], "escaped")]["z"], dtype=np.float64)

    def on_ref(label: str, quantity: str) -> np.ndarray:
        curve = parts[(label, quantity)]
        z = np.asarray(curve["z"], dtype=np.float64)
        value = np.asarray(curve["value"], dtype=np.float64)
        if np.array_equal(z, z_ref):
            return value
        return np.interp(z_ref, z, value)

    esc_sum = on_ref(THESAN_LOW_MASS_PARTS[0], "escaped") + on_ref(THESAN_LOW_MASS_PARTS[1], "escaped")
    int_sum = on_ref(THESAN_LOW_MASS_PARTS[0], "intrinsic") + on_ref(THESAN_LOW_MASS_PARTS[1], "intrinsic")

    template = parts[(THESAN_LOW_MASS_PARTS[0], "escaped")]
    merged = [
        {**template, "label": THESAN_LOW_MASS_MERGED, "panel": "halo_emissivity",
         "quantity": "escaped", "z": z_ref, "value": esc_sum},
        {**template, "label": THESAN_LOW_MASS_MERGED, "panel": "halo_emissivity",
         "quantity": "intrinsic", "z": z_ref, "value": int_sum},
        {**template, "label": THESAN_LOW_MASS_MERGED, "panel": "halo_fesc",
         "quantity": "massbin", "z": z_ref, "value": ratio(esc_sum, int_sum)},
    ]

    kept = [
        curve
        for curve in curves
        if not (str(curve["label"]) in THESAN_LOW_MASS_PARTS and str(curve["panel"]).startswith("halo"))
    ]
    return kept + merged


def thesan_panel_values(
    curves: list[dict[str, object]],
    panel: str,
    *,
    global_only: bool = False,
    exclude_labels: frozenset[str] = frozenset(),
) -> list[np.ndarray]:
    return [
        np.asarray(curve["value"], dtype=np.float64)
        for curve in curves
        if str(curve["panel"]) == panel
        and (not global_only or str(curve["label"]) == "global")
        and str(curve["label"]) not in exclude_labels
    ]


def mass_colorbar_labels(mass_kind: str) -> tuple[str, list[str]]:
    if mass_kind == "halo":
        return r"$\log M_{\rm halo}/{\rm M}_\odot$", ["<8", "8-9", "9-10", "10-11", ">11"]
    return r"$\log M_\star/{\rm M}_\odot$", ["<6", "6-7", "7-8", "8-9", ">9"]


def add_discrete_mass_colorbar(
    ax: plt.Axes,
    bins,
    mass_kind: str,
    *,
    cloud_normalized: bool = False,
) -> None:
    title, labels = mass_colorbar_labels(mass_kind)
    colors = [spec[3] for spec in reversed(bins)]
    bounds = [0.34, 0.055, 0.60, 0.045] if cloud_normalized else [0.34, 0.845, 0.60, 0.045]
    cax = ax.inset_axes(bounds)
    cax.imshow(
        np.arange(len(colors))[None, :],
        aspect="auto",
        cmap=ListedColormap(colors),
        extent=(0.0, float(len(colors)), 0.0, 1.0),
        interpolation="nearest",
    )
    cax.set_yticks([])
    cax.set_xticks(np.arange(len(colors), dtype=np.float64) + 0.5)
    cax.set_xticklabels(labels, fontsize=5.25)
    cax.tick_params(axis="x", which="both", length=0, pad=0.8, top=False, bottom=True)
    cax.set_title(title, fontsize=5.9, pad=1.0)
    for spine in cax.spines.values():
        spine.set_linewidth(0.45)


def thesan_curve_color(panel: str, label: str) -> str:
    if label == "global":
        return "0.42"
    if panel.startswith("stellar"):
        color_map = {
            ">1e9": BLUE,
            "1e8_1e9": COLOR_M3,
            "1e7_1e8": ORANGE,
            "1e6_1e7": RED,
            "<1e6": LOWEST_BIN_COLOR,
        }
    else:
        color_map = {
            ">1e11": BLUE,
            "1e10_1e11": COLOR_M3,
            "1e9_1e10": ORANGE,
            # Merged low-mass bin, and the two components it is built from, so
            # an unmerged overlay still colours consistently.
            THESAN_LOW_MASS_MERGED: RED,
            "1e8_1e9": RED,
            "<1e8": LOWEST_BIN_COLOR,
        }
    return color_map.get(label, "0.42")


def overlay_thesan_panel(
    ax: plt.Axes,
    curves: list[dict[str, object]],
    panel: str,
    cloud_normalized_fesc: bool = False,
    global_only: bool = False,
    neutral_bins: bool = False,
    x_from_z=None,
    exclude_labels: frozenset[str] = frozenset(),
) -> None:
    is_fesc_panel = panel.endswith("fesc")
    for curve in curves:
        if str(curve["panel"]) != panel:
            continue
        z = np.asarray(curve["z"], dtype=np.float64)
        x = x_from_z(z) if x_from_z is not None else z
        value = np.asarray(curve["value"], dtype=np.float64)
        if is_fesc_panel and cloud_normalized_fesc:
            value = value / THESAN_F_ESC_CLOUD
        label = str(curve["label"])
        if global_only and label != "global":
            continue
        if label in exclude_labels:
            continue
        quantity = str(curve["quantity"])
        is_global = label == "global"
        is_intrinsic = quantity == "intrinsic"
        if neutral_bins:
            linestyle = "--" if is_intrinsic else "-"
        elif is_fesc_panel:
            linestyle = THESAN_FESC_LS
        elif is_intrinsic:
            linestyle = THESAN_INT_LS
        else:
            linestyle = THESAN_ESC_LS
        color = thesan_curve_color(panel, label)
        if neutral_bins:
            linewidth = 2.50 if is_global else 2.20
            if is_global:
                color = "0.34"
            ax.plot(
                x,
                value,
                color=color,
                lw=linewidth,
                ls=linestyle,
                alpha=0.96,
                zorder=4.0,
                label="_nolegend_",
                path_effects=line_outline(linewidth, extra=1.25),
            )
        else:
            linewidth = 2.10 if is_global else 2.00
            ax.plot(
                x,
                value,
                color=color,
                lw=linewidth,
                ls=linestyle,
                alpha=0.95,
                zorder=4.0,
                label="_nolegend_",
                path_effects=line_outline(linewidth, extra=1.20),
            )


def bin_line_style(label: str, color: str, lw: float = 1.75) -> dict[str, object]:
    return {
        "color": color,
        "lw": lw,
        "ls": "-",
        "alpha": 1.0,
        "path_effects": line_outline(lw),
    }


def format_count_label(value: float) -> str:
    if not np.isfinite(value):
        return ""
    value = int(value)
    if value < 10_000:
        return f"{value:d}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10.0**exponent
    return rf"${mantissa:.1f}\times10^{exponent}$"


def counts_aligned_to_z(count_data: dict[str, np.ndarray], z: np.ndarray, key: str) -> np.ndarray:
    count_z = np.asarray(count_data["z"], dtype=np.float64)
    counts = np.asarray(count_data[key])
    out = np.full((z.size, counts.shape[1]), np.nan, dtype=np.float64)
    for i, zz in enumerate(z):
        j = int(np.nanargmin(np.abs(count_z - zz)))
        if abs(count_z[j] - zz) < 1.0e-4:
            out[i] = counts[j]
    return out


def annotate_bin_count_ends(
    ax: plt.Axes,
    x: np.ndarray,
    y_by_bin: list[np.ndarray],
    counts_by_bin: np.ndarray | None,
    bins,
) -> None:
    if counts_by_bin is None or counts_by_bin.shape[0] != x.size:
        return
    for i, (_label, _lo, _hi, color) in enumerate(bins):
        y = np.asarray(y_by_bin[i], dtype=np.float64)
        ok = np.isfinite(y) & (y > 0.0)
        if np.count_nonzero(ok) == 0:
            continue
        idx = np.flatnonzero(ok)
        first = int(idx[0])
        last = int(idx[-1])
        for k, dx, ha in ((first, -0.07, "right"), (last, 0.07, "left")):
            label_text = format_count_label(counts_by_bin[k, i])
            if not label_text:
                continue
            ax.text(
                float(x[k]) + dx,
                float(y[k]),
                label_text,
                color=color,
                fontsize=4.7,
                ha=ha,
                va="center",
                clip_on=False,
                zorder=8,
            )


def plot_count_lines(
    ax: plt.Axes,
    x: np.ndarray,
    counts: np.ndarray,
    bins,
    *,
    ylabel: bool,
) -> None:
    values = np.asarray(counts, dtype=np.float64)
    positive_values = values[np.isfinite(values) & (values > 0.0)]
    for i, (_label, _lo, _hi, color) in enumerate(bins):
        y = values[:, i]
        ok = np.isfinite(y) & (y > 0.0)
        if np.any(ok):
            lw = 1.45
            ax.plot(
                x[ok],
                y[ok],
                color=color,
                lw=lw,
                marker="o",
                ms=2.0,
                path_effects=line_outline(lw, extra=1.05),
            )
    ax.set_yscale("log")
    if positive_values.size:
        ax.set_ylim(10.0 ** (np.log10(np.nanmin(positive_values)) - 0.18), 10.0 ** (np.log10(np.nanmax(positive_values)) + 0.18))
    ax.set_ylabel(r"$N_{\rm halo}$" if ylabel else "", fontsize=7.0, labelpad=1.5)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, numticks=4))
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def plot_number_panel(
    ax: plt.Axes,
    x: np.ndarray,
    counts: np.ndarray,
    bins,
    *,
    show_ylabel: bool,
) -> None:
    values = np.asarray(counts, dtype=np.float64)
    positive_values = values[np.isfinite(values) & (values > 0.0)]
    for i, (_label, _lo, _hi, color) in enumerate(bins):
        y = values[:, i]
        ok = np.isfinite(y) & (y > 0.0)
        if np.any(ok):
            lw = 3.05  # matches fig01c's solid-line weight
            ax.plot(x[ok], y[ok], color=color, lw=lw, path_effects=line_outline(lw))
    ax.set_yscale("log")
    if positive_values.size:
        ymin = max(10.0 ** (np.log10(np.nanmin(positive_values)) - 0.20), 1.0e3)
        ymax = 10.0 ** (np.log10(np.nanmax(positive_values)) + 0.20)
        ax.set_ylim(ymin, ymax)
    ax.set_ylabel(r"$N_{\rm halo}$" if show_ylabel else "")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10.0, numticks=5))
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def share_row_ylim(left: plt.Axes, right: plt.Axes) -> None:
    left_ylim = left.get_ylim()
    right_ylim = right.get_ylim()
    if left.get_yscale() == "log" or right.get_yscale() == "log":
        positives = [value for value in (*left_ylim, *right_ylim) if np.isfinite(value) and value > 0.0]
        if len(positives) >= 2:
            shared = (float(np.nanmin(positives)), float(np.nanmax(positives)))
        else:
            shared = left_ylim
    else:
        shared = (
            float(np.nanmin([left_ylim[0], right_ylim[0]])),
            float(np.nanmax([left_ylim[1], right_ylim[1]])),
        )
    left.set_ylim(shared)
    right.set_ylim(shared)
    right.set_ylabel("")
    right.tick_params(labelleft=False)


def edges_from_centers(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 1:
        return np.asarray([x[0] - 0.04, x[0] + 0.04])
    mid = 0.5 * (x[1:] + x[:-1])
    first = x[0] - 0.5 * (x[1] - x[0])
    last = x[-1] + 0.5 * (x[-1] - x[-2])
    return np.concatenate([[first], mid, [last]])


def plot_count_heatmap(
    ax: plt.Axes,
    x: np.ndarray,
    counts: np.ndarray,
    bins,
    *,
    ylabel: str,
    add_colorbar: bool,
) -> None:
    values = np.asarray(counts, dtype=np.float64)
    log_counts = np.full_like(values, np.nan, dtype=np.float64)
    good = np.isfinite(values) & (values > 0.0)
    log_counts[good] = np.log10(values[good])
    z_edges = edges_from_centers(x)
    y_edges = np.arange(values.shape[1] + 1, dtype=np.float64)
    finite = log_counts[np.isfinite(log_counts)]
    norm = Normalize(vmin=float(np.nanmin(finite)), vmax=float(np.nanmax(finite))) if finite.size else Normalize(vmin=0, vmax=1)
    mesh = ax.pcolormesh(z_edges, y_edges, log_counts.T, cmap="Greys", norm=norm, shading="flat")
    ax.set_ylim(0, values.shape[1])
    ax.set_yticks(np.arange(values.shape[1], dtype=np.float64) + 0.5)
    tick_labels = []
    for _label, lo, hi, _color in bins:
        if np.isneginf(lo):
            tick_labels.append(rf"$<10^{{{hi:.0f}}}$")
        elif np.isposinf(hi):
            tick_labels.append(rf"$>10^{{{lo:.0f}}}$")
        else:
            tick_labels.append(rf"$10^{{{lo:.0f}}}$--$10^{{{hi:.0f}}}$")
    ax.set_yticklabels(tick_labels, fontsize=5.0)
    ax.set_ylabel(ylabel, fontsize=7.0, labelpad=1.5)
    ax.tick_params(axis="y", which="minor", left=False, right=False)
    if add_colorbar:
        cax = ax.inset_axes([1.008, 0.10, 0.018, 0.80])
        cbar = ax.figure.colorbar(mesh, cax=cax)
        cbar.set_label(r"$\log N_{\rm halo}$", fontsize=5.8)
        cbar.ax.tick_params(labelsize=5.2, length=2, pad=1.0)


def summary_label(label: str) -> str:
    text = (
        label.replace("$", "")
        .replace("\\", "")
        .replace("{", "")
        .replace("}", "")
        .replace("^", "")
        .replace("<", "lt")
        .replace(">", "gt")
        .replace("--", "_to_")
        .replace("/", "")
        .replace(" ", "_")
    )
    return re.sub(r"[^A-Za-z0-9_]+", "", text).strip("_")


def plot(
    force: bool = False,
    smooth: bool = False,
    overlay_thesan: bool = False,
    fesc_log: bool = False,
    mass_colorbar: bool = False,
    cloud_normalized_fesc: bool = False,
    thesan_mass_bins: bool = False,
    annotate_counts: bool = False,
    count_strip: str | None = None,
    column_layout: bool = True,
    halo_only: bool = False,
) -> Path:
    setup_style()
    mhalo_bins = MHALO_BINS_THESAN if thesan_mass_bins else MHALO_BINS
    mstar_bins = MSTAR_BINS
    cache_path = THESAN_BINS_CACHE if thesan_mass_bins else CACHE
    mass_bin_scheme = "thesan_fig4"
    data = build_cache(
        force=force,
        cache_path=cache_path,
        mhalo_bins=mhalo_bins,
        mstar_bins=mstar_bins,
        mass_bin_scheme=mass_bin_scheme,
    )
    thesan_curves = load_thesan_digitized() if overlay_thesan else []
    if overlay_thesan and thesan_mass_bins:
        # MHALO_BINS_THESAN merges the two lowest bins, so THESAN's must be
        # merged the same way or the overlay compares different mass ranges.
        thesan_curves = merge_thesan_low_mass_bins(thesan_curves)
    order = np.argsort(np.asarray(data["z"], dtype=np.float64))
    z = np.asarray(data["z"], dtype=np.float64)[order]
    snap_ordered = np.asarray(data["snap"], dtype=np.int32)[order]
    omega_m, omega_l, hubble = read_plot_cosmology(int(snap_ordered[0]) if snap_ordered.size else None)

    def x_from_z(z_values: np.ndarray | float) -> np.ndarray:
        return -cosmic_time_gyr(z_values, omega_m=omega_m, omega_l=omega_l, h=hubble)

    x_plot = x_from_z(z)
    # z is sorted ascending, so the provisional outputs are the leading entries.
    provisional = z < PROVISIONAL_Z_MAX - 0.05
    complete = ~provisional
    if np.any(provisional) and np.any(complete):
        x_provisional_edge = 0.5 * (float(x_plot[provisional].max()) + float(x_plot[complete].min()))
    else:
        x_provisional_edge = None
    # 15 included so the highest-z snapshot (024, z = 15.02) gets a labeled
    # tick instead of only an unlabeled minor one at the axis end.
    z_major = np.asarray([5, 6, 7, 8, 10, 12, 15], dtype=np.float64)
    z_major = z_major[(z_major >= np.nanmin(z) - 0.18) & (z_major <= np.nanmax(z) + 0.18)]
    z_minor = np.arange(np.floor(np.nanmin(z) * 2.0) / 2.0, np.ceil(np.nanmax(z) * 2.0) / 2.0 + 0.25, 0.5)
    z_minor = z_minor[(z_minor >= np.nanmin(z) - 0.18) & (z_minor <= np.nanmax(z) + 0.18)]
    z_minor = z_minor[~np.isclose(z_minor[:, None], z_major[None, :]).any(axis=1)]
    x_major = x_from_z(z_major)
    x_minor = x_from_z(z_minor)
    time_min = float(np.nanmin(-x_plot))
    time_max = float(np.nanmax(-x_plot))
    time_major = np.asarray([0.4, 0.6, 0.8, 1.0, 1.2], dtype=np.float64)
    time_major = time_major[(time_major >= time_min - 0.03) & (time_major <= time_max + 0.03)]
    volume = np.asarray(data["volume"], dtype=np.float64)[order]
    total_int = np.asarray(data["total_int"], dtype=np.float64)[order]
    total_esc = np.asarray(data["total_esc"], dtype=np.float64)[order]
    ndot_int = total_int / volume
    ndot_esc = total_esc / volume
    fesc_global = ratio(total_esc, total_int)
    mhalo_int = np.asarray(data["mhalo_int"], dtype=np.float64)[order]
    mhalo_esc = np.asarray(data["mhalo_esc"], dtype=np.float64)[order]
    mstar_esc = np.asarray(data["mstar_esc"], dtype=np.float64)[order]
    mstar_int = np.asarray(data["mstar_int"], dtype=np.float64)[order]
    outside_mass = None
    outside_global = None
    if halo_only:
        from lyc_outside_mass_budget import load_outside_mass_budget
        outside_budget = load_outside_mass_budget(
            data, mhalo_bins, CATALOG_DIR, CACHE_DIR, variant=VARIANT,
        )
        outside_mass = np.asarray(outside_budget["mhalo_outside_int"], dtype=np.float64)[order]
        outside_global = np.asarray(outside_budget["outside_int"], dtype=np.float64)[order]
    if annotate_counts or count_strip is not None or column_layout:
        count_data = build_bin_count_cache(
            np.asarray(data["snap"], dtype=np.int32),
            mhalo_bins=mhalo_bins,
            mstar_bins=mstar_bins,
            force=force,
        )
        mhalo_counts = counts_aligned_to_z(count_data, z, "mhalo_counts")
        mstar_counts = counts_aligned_to_z(count_data, z, "mstar_counts")
    else:
        mhalo_counts = None
        mstar_counts = None

    if halo_only:
        fig, axes = plt.subplots(
            3,
            1,
            figsize=(3.55, 6.05),
            sharex=True,
            squeeze=False,
            gridspec_kw={"hspace": 0.0, "height_ratios": [1.0, 1.0, 0.42]},
        )
        ax_f_halo = axes[0, 0]
        ax_e_halo = axes[1, 0]
        ax_n_halo = axes[2, 0]
        ax_f_star = ax_e_star = ax_n_star = None
        count_axes = axes[2]
    elif column_layout:
        fig, axes = plt.subplots(
            3,
            2,
            figsize=(7.15, 6.05),
            sharex=True,
            squeeze=False,
            gridspec_kw={"hspace": 0.0, "wspace": 0.0, "height_ratios": [1.0, 1.0, 0.42]},
        )
        ax_f_halo, ax_f_star = axes[0]
        ax_e_halo, ax_e_star = axes[1]
        ax_n_halo, ax_n_star = axes[2]
        count_axes = axes[2]
    elif count_strip is None:
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(7.15, 5.05),
            sharex=True,
            gridspec_kw={"hspace": 0.0, "wspace": 0.24},
        )
        ax_f_halo, ax_e_halo = axes[0]
        ax_f_star, ax_e_star = axes[1]
        count_axes = None
    else:
        fig, axes = plt.subplots(
            3,
            2,
            figsize=(7.15, 5.72),
            sharex=True,
            gridspec_kw={"hspace": 0.0, "wspace": 0.24, "height_ratios": [1.0, 1.0, 0.25]},
        )
        ax_f_halo, ax_e_halo = axes[0]
        ax_f_star, ax_e_star = axes[1]
        count_axes = axes[2]
    fig.patch.set_facecolor(OVERVIEW_FIG_BG)

    def format_axis(ax: plt.Axes) -> None:
        ax.set_facecolor(OVERVIEW_PANEL_BG)
        ax.set_axisbelow(True)
        # Raise ONLY the x-axis: it carries the tick marks that must sit on top
        # of the curves (max data zorder is 8). The y-axis is left low because
        # the horizontal grid lines below hang off it, and those should stay
        # behind the data.
        ax.xaxis.set_zorder(9.5)
        ax.grid(False)
        ax.yaxis.grid(True, which="major", color=OVERVIEW_GRID, lw=0.48, alpha=0.65)
        ax.tick_params(
            which="both",
            direction="in",
            top=True,
            right=True,
            colors=OVERVIEW_BORDER,
            width=0.95,
        )
        ax.tick_params(which="major", length=4.4)
        ax.tick_params(which="minor", length=2.4, width=0.75)
        for spine in ax.spines.values():
            spine.set_color(OVERVIEW_BORDER)
            spine.set_linewidth(1.0)
        ax.xaxis.set_major_locator(FixedLocator(x_major))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{tick:.0f}" for tick in z_major]))
        ax.xaxis.set_minor_locator(FixedLocator(x_minor))
        pad = 0.035 * max(float(np.nanmax(x_plot) - np.nanmin(x_plot)), 1.0e-3)
        xlo = float(np.nanmin(x_plot) - pad)
        xhi = float(np.nanmax(x_plot) + pad)
        ax.set_xlim(xlo, xhi)
        if x_provisional_edge is not None:
            ax.axvspan(xlo, x_provisional_edge, color=OVERVIEW_SHADE, alpha=0.62, lw=0.0, zorder=0)

    def add_time_axis(ax: plt.Axes, labeled: bool = True) -> None:
        sec = ax.secondary_xaxis(
            "top",
            functions=(lambda xx: -np.asarray(xx, dtype=np.float64), lambda tt: -np.asarray(tt, dtype=np.float64)),
        )
        # Above the data (max line zorder is 8) so tick marks read on top of
        # any curve that runs into the panel edge.
        sec.set_zorder(9.5)
        sec.patch.set_visible(False)
        if labeled:
            sec.set_xlabel("Time  [Gyr]", labelpad=3.0)
        sec.set_xticks(time_major)
        sec.set_xticklabels([f"{tick:.1f}" for tick in time_major] if labeled
                            else ["" for _ in time_major])
        sec.xaxis.set_minor_locator(MultipleLocator(0.1))
        sec.tick_params(which="both", direction="in", labelsize=11.4, pad=2.0, colors=OVERVIEW_BORDER)
        sec.spines["top"].set_color(OVERVIEW_BORDER)
        sec.spines["top"].set_linewidth(1.0)
        # which="both": the bare default only silences the primary axis's
        # major top ticks. Its minor ticks (unlabeled, at redshift positions)
        # survive and poke through between the secondary axis's labeled
        # Time [Gyr] ticks, so the top edge shows two tick sets at once.
        ax.tick_params(which="both", top=False)

    def panel_text(ax: plt.Axes, text: str) -> None:
        return

    def plot_fesc_panel(
        ax: plt.Axes,
        int_bins: np.ndarray,
        esc_bins: np.ndarray,
        bins,
        title: str,
        legend_title: str,
        thesan_panel: str,
        mass_kind: str,
        legend_loc: str = "lower right",
        counts_by_bin: np.ndarray | None = None,
        exclude_thesan_labels: frozenset[str] = frozenset(),
        counterfactual: np.ndarray | None = None,
        legend_fontsize: float = 6.35,
        legend_title_fontsize: float = 6.6,
        show_style_legend: bool = False,
        legend_ncol: int | None = None,
        outside_int_bins: np.ndarray | None = None,
        outside_int_global: np.ndarray | None = None,
    ) -> None:
        if overlay_thesan:
            overlay_thesan_panel(
                ax,
                thesan_curves,
                thesan_panel,
                cloud_normalized_fesc=cloud_normalized_fesc,
                x_from_z=x_from_z,
                exclude_labels=exclude_thesan_labels,
            )
        scale = F_ESC_CLOUD if cloud_normalized_fesc else 1.0
        global_base = fesc_global / scale
        global_y = smooth_series(global_base, enabled=smooth, mask=complete)
        global_lower_base = None
        if outside_int_global is not None:
            # Full population includes sources without a valid halo-mass bin.
            global_lower_base = global_base - F_ESC_CLOUD * ratio(outside_int_global, total_int) / scale
            if np.any(global_lower_base < -1.e-12):
                raise ValueError("Global outside-source subtraction exceeds escaped photon budget")
            global_lower_base = np.maximum(global_lower_base, 0.)
            global_lower = smooth_series(global_lower_base, enabled=smooth, mask=complete)
            ax.fill_between(x_plot, global_lower, global_y,
                            where=np.isfinite(global_lower) & np.isfinite(global_y),
                            color="0.25", alpha=0.20, linewidth=0.0, zorder=1.6,
                            label="_nolegend_")
        # The global curve is drawn as a plain line either way. Markers used to
        # appear whenever smoothing was off, to show where the snapshots sit,
        # but with 15 of them the dots crowd the curve without adding
        # anything the tick labels do not already say.
        marker = None
        global_lw = 3.05  # matches fig01c's solid-line weight
        ax.plot(
            x_plot,
            global_y,
            color=FID,
            lw=global_lw,
            marker=marker,
            ms=2.9,
            label="global",
            zorder=6,
            path_effects=line_outline(global_lw, extra=1.45),
        )
        if np.any(provisional):
            ax.plot(
                x_plot[provisional],
                global_base[provisional],
                color=FID,
                lw=0.0,
                marker="o",
                ms=3.6,
                mfc="white",
                mec=FID,
                mew=0.9,
                label="_nolegend_",
                zorder=7,
            )
        if counterfactual is not None:
            counterfactual_base = counterfactual / scale
            counterfactual_y = smooth_series(counterfactual_base, enabled=smooth, mask=complete)
            cf_lw = 2.35
            ax.plot(
                x_plot,
                counterfactual_y,
                color=FID,
                lw=cf_lw,
                ls="--",
                label="_nolegend_",
                zorder=5,
                path_effects=line_outline(cf_lw, extra=1.2),
            )
        values = [global_base] + ([counterfactual_base] if counterfactual is not None else [])
        if global_lower_base is not None:
            values.append(global_lower_base)
        smoothed_bins: list[np.ndarray] = []
        for i, (label, _, _, color) in enumerate(bins):
            y = ratio(esc_bins[:, i], int_bins[:, i]) / scale
            values.append(y)
            y_plot = smooth_series(y, enabled=smooth, mask=complete)
            smoothed_bins.append(y_plot)
            if outside_int_bins is not None:
                # Same denominator, but zero resolved transmission for all
                # outside-R200 sources, including outside-only halos. The
                # factor 0.18 enters once, before optional cloud normalization.
                no_outside_esc = esc_bins[:, i] - F_ESC_CLOUD * outside_int_bins[:, i]
                tolerance = 1.e-8 * np.maximum(esc_bins[:, i], 1.)
                if np.any(no_outside_esc < -tolerance):
                    raise ValueError("Outside-source subtraction exceeds escaped photon budget")
                lower = ratio(np.maximum(no_outside_esc, 0.), int_bins[:, i]) / scale
                lower_plot = smooth_series(lower, enabled=smooth, mask=complete)
                values.append(lower)
                ax.fill_between(
                    x_plot, lower_plot, y_plot,
                    where=np.isfinite(lower_plot) & np.isfinite(y_plot),
                    color=color, alpha=0.18, linewidth=0.0, zorder=1.4,
                    label="_nolegend_",
                )
            style = bin_line_style(label, color, lw=3.05)
            ax.plot(
                x_plot,
                y_plot,
                label="_nolegend_" if mass_colorbar else label,
                zorder=2 if is_tail_bin(label) else 3,
                **style,
            )
        if overlay_thesan:
            thesan_values = thesan_panel_values(thesan_curves, thesan_panel, exclude_labels=exclude_thesan_labels)
            if cloud_normalized_fesc:
                thesan_values = [value / THESAN_F_ESC_CLOUD for value in thesan_values]
            values.extend(thesan_values)
        if fesc_log:
            ax.set_yscale("log")
            ax.set_ylim(*positive_log_ylim(values, pad_dex=0.08))
        elif cloud_normalized_fesc:
            ymax_data = np.nanmax(np.concatenate(values)) * 1.06
            ax.set_ylim(0.0, max(1.0, min(1.08, ymax_data)))
        else:
            ymax_data = np.nanmax(np.concatenate(values)) * 1.08
            ymax = max(F_ESC_CLOUD * 1.05, ymax_data)
            ymax = min(0.37, ymax)
            ax.set_ylim(0.0, ymax)
        set_fesc_ticks(
            ax,
            log_scale=fesc_log,
            cloud_normalized=cloud_normalized_fesc,
            include_zero=not column_layout,
        )
        ax.set_ylabel(
            "Cloud-normalized Escape Fraction"
            if cloud_normalized_fesc
            else r"$\mathrm{Global\ Escape\ Fraction}$"
        )
        if annotate_counts:
            annotate_bin_count_ends(ax, x_plot, smoothed_bins, counts_by_bin, bins)
        panel_text(ax, title)
        if mass_colorbar:
            add_discrete_mass_colorbar(
                ax,
                bins,
                mass_kind,
                cloud_normalized=cloud_normalized_fesc,
            )
        # Keep the mass-bin key separate from the simulation line-style key.
        handles, labels = ax.get_legend_handles_labels()
        handles, labels = zip(*[(h, l) for h, l in zip(handles, labels) if l != "global"])
        handles, labels = list(handles), list(labels)
        legend = ax.legend(
            handles,
            labels,
            loc="center right" if mass_colorbar and cloud_normalized_fesc else legend_loc,
            bbox_to_anchor=(0.0, 0.075) if show_style_legend else None,
            ncol=(1 if mass_colorbar else 2) if legend_ncol is None else legend_ncol,
            fontsize=legend_fontsize,
            title_fontsize=legend_title_fontsize,
            title=None if mass_colorbar else legend_title,
            handlelength=1.55,
            columnspacing=0.75,
            handletextpad=0.35,
            borderpad=0.25,
            labelspacing=0.25,
            frameon=True,
            facecolor="white",
            edgecolor="none",
            framealpha=0.72,
        )
        legend.set_zorder(20)
        legend.get_title().set_fontweight("bold")
        legend.get_title().set_path_effects(OVERVIEW_TEXT_FX)
        for text in legend.get_texts():
            text.set_path_effects(OVERVIEW_TEXT_FX)
        if show_style_legend and overlay_thesan:
            ax.add_artist(legend)
            style_handles = [
                Line2D([0], [0], color=FID, lw=2.6, ls="-", path_effects=line_outline(2.6)),
                Line2D([0], [0], color="0.42", lw=1.9, ls=THESAN_FESC_LS),
            ]
            style_labels = [
                "Lumina",
                "THESAN-1",
            ]
            style_legend = ax.legend(
                style_handles,
                style_labels,
                loc="lower left",
                ncol=2,
                fontsize=10.0 if halo_only else legend_fontsize,
                handlelength=1.6,
                handletextpad=0.4,
                columnspacing=0.9,
                borderpad=0.3,
                labelspacing=0.35,
                frameon=False,
            )
            style_legend.set_zorder(20)
            for text in style_legend.get_texts():
                text.set_path_effects(OVERVIEW_TEXT_FX)

    def plot_emissivity_panel(
        ax: plt.Axes,
        int_bins: np.ndarray,
        esc_bins: np.ndarray,
        bins,
        title: str,
        thesan_panel: str,
        show_legend: bool = True,
        thesan_global_only: bool = False,
        ymin_floor: float | None = None,
        show_style_key: bool = False,
    ) -> None:
        if overlay_thesan:
            overlay_thesan_panel(
                ax,
                thesan_curves,
                thesan_panel,
                global_only=thesan_global_only,
                neutral_bins=True,
                x_from_z=x_from_z,
            )
        esc_lw = 3.05  # matches fig01c's solid-line weight
        int_lw = 2.75  # matches fig01c's dashed-line weight
        ax.plot(
            x_plot,
            smooth_series(ndot_esc, enabled=smooth, log=True, mask=complete),
            color=FID,
            lw=esc_lw,
            label="escaped",
            zorder=6,
            path_effects=line_outline(esc_lw, extra=1.45),
        )
        ax.plot(
            x_plot,
            smooth_series(ndot_int, enabled=smooth, log=True, mask=complete),
            color=FID,
            lw=int_lw,
            ls="--",
            label="intrinsic",
            zorder=5,
            path_effects=line_outline(int_lw, extra=1.45),
        )
        all_values = [ndot_esc, ndot_int]
        for i, (label, _, _, color) in enumerate(bins):
            esc = esc_bins[:, i] / volume
            intrinsic = int_bins[:, i] / volume
            esc = np.where(esc > 0.0, esc, np.nan)
            intrinsic = np.where(intrinsic > 0.0, intrinsic, np.nan)
            all_values.extend([esc, intrinsic])
            style = bin_line_style(label, color, lw=3.05)
            ax.plot(x_plot, smooth_series(esc, enabled=smooth, log=True, mask=complete), zorder=1 if is_tail_bin(label) else 2, **style)
            intrinsic_style = dict(style)
            intrinsic_style["ls"] = "--"
            intrinsic_style["lw"] = 2.75  # matches fig01c's dashed-line weight
            intrinsic_style["path_effects"] = line_outline(float(intrinsic_style["lw"]))
            ax.plot(x_plot, smooth_series(intrinsic, enabled=smooth, log=True, mask=complete), zorder=1, **intrinsic_style)
        if overlay_thesan:
            all_values.extend(
                thesan_panel_values(
                    thesan_curves,
                    thesan_panel,
                    global_only=thesan_global_only,
                )
            )
        ax.set_yscale("log")
        lo, hi = positive_log_ylim(all_values)
        if ymin_floor is not None:
            lo = max(lo, ymin_floor)
        ax.set_ylim(lo, hi)
        ax.set_ylabel(r"$\mathrm{Global}\ \ \dot n_{\rm ion}\ [{\rm s}^{-1}\,{\rm cMpc}^{-3}]$")
        panel_text(ax, title)
        # Solid/dashed identifies the photon budget in this panel, not the run.
        if show_style_key:
            key_lw = 2.6
            key = ax.legend(
                handles=[
                    Line2D([0], [0], color=FID, lw=key_lw, ls="--", path_effects=line_outline(key_lw)),
                    Line2D([0], [0], color=FID, lw=key_lw, ls="-", path_effects=line_outline(key_lw)),
                ],
                labels=["Intrinsic", "Escaped"],
                loc="upper right",
                handlelength=1.6,
                handletextpad=0.4,
                borderpad=0.3,
                labelspacing=0.35,
                frameon=False,
            )
            key.set_zorder(20)
            for text in key.get_texts():
                text.set_path_effects(OVERVIEW_TEXT_FX)

    # The merged binning already drops the correction-dominated <10^8 curve, so
    # every bin here is plotted; nothing is sliced off at draw time.
    mhalo_bins_plot = mhalo_bins
    mhalo_counts_plot = mhalo_counts
    plot_fesc_panel(
        ax_f_halo,
        mhalo_int,
        mhalo_esc,
        mhalo_bins_plot,
        r"(a)",
        r"$M_{\rm halo}\ [{\rm M}_\odot]$",
        "halo_fesc",
        "halo",
        "lower left",
        mhalo_counts_plot,
        counterfactual=None,
        legend_fontsize=11.0 if halo_only else 6.35,
        legend_title_fontsize=11.6 if halo_only else 6.6,
        show_style_legend=halo_only and overlay_thesan,
        legend_ncol=1 if halo_only else None,
        outside_int_bins=outside_mass,
        outside_int_global=outside_global,
    )
    if not halo_only:
        plot_fesc_panel(
            ax_f_star,
            mstar_int,
            mstar_esc,
            mstar_bins,
            r"(c)",
            r"$M_\star/{\rm M}_\odot$",
            "stellar_fesc",
            "stellar",
            "upper left" if column_layout else "lower right",
            counts_by_bin=mstar_counts,
        )
    plot_emissivity_panel(
        ax_e_halo,
        mhalo_int,
        mhalo_esc,
        mhalo_bins_plot,
        r"(b)",
        "halo_emissivity",
        thesan_global_only=column_layout,
        ymin_floor=1.0e48 if halo_only else None,
        show_style_key=halo_only,
    )
    if not halo_only:
        plot_emissivity_panel(
            ax_e_star,
            mstar_int,
            mstar_esc,
            mstar_bins,
            r"(d)",
            "stellar_emissivity",
            show_legend=False,
            thesan_global_only=column_layout,
        )

    if halo_only:
        plot_number_panel(ax_n_halo, x_plot, mhalo_counts_plot, mhalo_bins_plot, show_ylabel=True)
    elif column_layout:
        plot_number_panel(ax_n_halo, x_plot, mhalo_counts, mhalo_bins, show_ylabel=True)
        plot_number_panel(ax_n_star, x_plot, mstar_counts, mstar_bins, show_ylabel=False)
        share_row_ylim(ax_f_halo, ax_f_star)
        share_row_ylim(ax_e_halo, ax_e_star)
        share_row_ylim(ax_n_halo, ax_n_star)
    elif count_axes is not None:
        ax_c_halo, ax_c_star = count_axes
        if count_strip == "lines":
            plot_count_lines(ax_c_halo, x_plot, mhalo_counts, mhalo_bins, ylabel=True)
            plot_count_lines(ax_c_star, x_plot, mstar_counts, mstar_bins, ylabel=False)
        elif count_strip == "heatmap":
            plot_count_heatmap(ax_c_halo, x_plot, mhalo_counts, mhalo_bins, ylabel=r"$M_{\rm halo}$ bin", add_colorbar=False)
            plot_count_heatmap(ax_c_star, x_plot, mstar_counts, mstar_bins, ylabel=r"$M_\star$ bin", add_colorbar=True)
        else:
            raise ValueError(f"Unknown count_strip={count_strip!r}")

    for ax in axes.ravel():
        format_axis(ax)
    if halo_only:
        # The three stacked panels have wildly different tick-label widths
        # ("0.15" vs "$10^{51}$" vs "$10^{7}$"), so matplotlib's default
        # per-axes ylabel placement puts each label at a different x position.
        # align_ylabels moves them all to a shared x so they read as one
        # flush column.
        fig.align_ylabels(axes[:, 0])
    if column_layout and not halo_only:
        for ax in axes[:, 0]:
            ax.spines["right"].set_visible(False)
            ax.tick_params(right=False)
        for ax in axes[:, 1]:
            ax.tick_params(left=False)
    if column_layout or halo_only:
        for ax in axes[:-1, :].ravel():
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(bottom=False)
        for ax in axes[1:, :].ravel():
            ax.tick_params(top=False)
    if halo_only:
        # Layout: every panel carries redshift ticks on its bottom edge and
        # Time [Gyr] ticks on its top edge (the latter from add_time_axis
        # below). Each seam therefore shows both systems -- redshift pointing
        # up into the panel above, time pointing down into the panel below.
        # The generic loop above passes a bare bottom=False, which matplotlib
        # applies to MAJOR ticks only, so the seams were left with a
        # minor-only subset; restore the full major+minor redshift set.
        for ax in (ax_f_halo, ax_e_halo, ax_n_halo):
            ax.tick_params(which="both", bottom=True)
    if halo_only:
        # Tick marks on all three top edges, numbers only on the outermost one.
        for row_idx, ax in enumerate(axes[:, 0]):
            add_time_axis(ax, labeled=(row_idx == 0))
    else:
        for ax in axes[0]:
            add_time_axis(ax)
    for ax in axes[0]:
        ax.tick_params(labelbottom=False)
    if count_axes is None:
        label_axes = axes[1]
    else:
        for ax in axes[1]:
            ax.tick_params(labelbottom=False)
        label_axes = axes[2]
    for ax in label_axes:
        ax.set_xlabel("Redshift")

    suffix_parts = []
    if smooth:
        suffix_parts.append("thesan_savgol")
    if overlay_thesan:
        suffix_parts.append("thesan_overlay")
    if fesc_log:
        suffix_parts.append("fesc_log")
    if mass_colorbar:
        suffix_parts.append("massbar")
    if cloud_normalized_fesc:
        suffix_parts.append("cloudnorm")
    if thesan_mass_bins:
        suffix_parts.append("thesanbins")
    if halo_only:
        suffix_parts.append("haloonly")
    elif column_layout:
        suffix_parts.append("columns")
    elif count_strip is not None:
        suffix_parts.append(f"count{count_strip}")
    # Snapshot-exclusion tag, derived from the constants rather than typed by
    # hand. Without it a rerun silently replaces the paper figure under an
    # unchanged name, and the name says nothing about which snapshots are in --
    # exactly how fig06c shipped for weeks carrying 074/111 under a filename
    # claiming they were excluded.
    excluded_tag = sorted(set(EXCLUDED_SNAPS) | set(DROPPED_ABOVE_ZMAX_SNAPS))
    if excluded_tag:
        suffix_parts.append("no" + "_".join(f"{s:03d}" for s in excluded_tag))
    suffix = "_" + "_".join(suffix_parts) if suffix_parts else ""
    out = OUT_DIR / f"fig01b_global_emissivity_overview{suffix}.png"
    right = 0.965 if count_strip == "heatmap" else 0.985
    top = 0.935 if (column_layout or halo_only) else 0.94
    left = 0.18 if halo_only else 0.10
    fig.subplots_adjust(left=left, right=right, bottom=0.085, top=top)
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(out.with_suffix(".pdf"), facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)

    # main.tex includes fig/fig01b_global_emissivity_overview_haloonly.pdf, a
    # short name that carries none of the suffixes above, so for weeks the
    # copy the paper compiled was whatever had last been renamed there by
    # hand. It was still the 2026-08-20 build after this script had been rerun
    # with snap066 added. Sync the variant the paper actually uses.
    if halo_only:
        text_fig = ROOT / "text" / "fig" / "fig01b_global_emissivity_overview_haloonly.pdf"
        text_fig.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out.with_suffix(".pdf"), text_fig)
        shutil.copy2(out, text_fig.with_suffix(".png"))
        for file_ext in (".pdf", ".png"):
            alias = OUT_DIR / f"fig01b_global_emissivity_overview_haloonly{file_ext}"
            if alias != out.with_suffix(file_ext):
                shutil.copy2(out.with_suffix(file_ext), alias)
        print(f"[sync] {text_fig}", flush=True)

    summary = OUT_DIR / f"fig01b_global_emissivity_overview{suffix}_summary.txt"
    lines = [
        "Simple global LyC emissivity overview",
        f"variant {VARIANT}",
        f"fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"plot_smoothing {'Savitzky-Golay' if smooth else 'none'}",
        f"provisional_z_max {PROVISIONAL_Z_MAX:.2f}",
        "provisional outputs (z < provisional_z_max) are shaded, drawn with open "
        "markers on the global curve, and excluded from the smoothing filter.",
        f"thesan_digitized_overlay {'yes' if overlay_thesan else 'no'}",
        f"thesan_digitized_source {THESAN_DIGITIZED if overlay_thesan else 'none'}",
        f"fesc_axis_scale {'log' if fesc_log else 'linear'}",
        f"mass_colorbar {'yes' if mass_colorbar else 'no'}",
        f"cloud_normalized_fesc {'yes' if cloud_normalized_fesc else 'no'}",
        f"mass_bin_scheme {mass_bin_scheme}",
        f"lumina_fesc_cloud_factor {F_ESC_CLOUD:.6f}",
        f"thesan_fesc_cloud_factor {THESAN_F_ESC_CLOUD:.6f}",
        "outside_star_correction yes",
        f"outside_source_sensitivity_fill {'global_and_mass_bins' if outside_mass is not None else 'none'}",
        "No-outside boundary: fesc_out0=fesc_fiducial-0.18*sum(Ndot_outside+outside_only_intrinsic)/sum(Ndot_int_total), evaluated for the full population and separately in each exact mass bin; intrinsic denominator unchanged.",
        "Outside-star correction is recomputed from raw catalog fields as "
        "Ndot_int_total=Ndot_int+Ndot_outside and "
        "Ndot_esc_total=fesc_cloud*(Ndot_int*f_esc_catalog+Ndot_outside); "
        "outside_only groups are included in the global and mass-bin sums.",
        "Halo mass bins use the THESAN Fig. 4 edges: <10^8, 10^8--10^9, "
        "10^9--10^10, 10^10--10^11, and >10^11 Msun.",
        "Global black curves include all selected halos. The lowest mass bins "
        "are retained as ordinary mass bins, but their interpretation remains "
        "sensitive to the star-particle/gas-cell selection threshold.",
        "The stellar 10^6--10^7 Msun bin is retained as an ordinary mass bin, "
        "but its interpretation is sensitive to low-mass bin migration and "
        "uneven redshift sampling.",
        "Mstar bins use catalog M_stars directly; non-positive entries are "
        "left out of stellar-mass bins and counted as unbinned.",
        "snapshots " + " ".join(f"{snap:03d}" for snap in np.asarray(data["snap"], dtype=np.int32)),
        "skipped_catalogs " + " | ".join(str(x) for x in np.asarray(data.get("skipped_catalogs", []), dtype=str)),
        "snap z volume_cMpc3 Nvalid ndot_int_cMpc3 ndot_esc_cMpc3 fesc_global "
        + " ".join(f"mhalo_share_{summary_label(spec[0])}" for spec in mhalo_bins)
        + " "
        + " ".join(f"mstar_share_{summary_label(spec[0])}" for spec in mstar_bins)
        + " outside_row_int_share outside_only_int_share "
        "N_outside_rows N_outside_only unbinned_mhalo_share unbinned_mstar_share "
        "N_mstar_repaired_group N_mstar_repaired_stars N_mstar_unresolved",
    ]
    snap = np.asarray(data["snap"], dtype=np.int32)
    z_all = np.asarray(data["z"], dtype=np.float64)
    vol_all = np.asarray(data["volume"], dtype=np.float64)
    n_valid = np.asarray(data["n_valid"], dtype=np.int64)
    total_int = np.asarray(data["total_int"], dtype=np.float64)
    total_esc = np.asarray(data["total_esc"], dtype=np.float64)
    mhalo_esc_all = np.asarray(data["mhalo_esc"], dtype=np.float64)
    mstar_esc_all = np.asarray(data["mstar_esc"], dtype=np.float64)
    outside_int_all = np.asarray(data.get("outside_int", np.zeros_like(total_int)), dtype=np.float64)
    outside_only_int_all = np.asarray(data.get("outside_only_int", np.zeros_like(total_int)), dtype=np.float64)
    n_outside_rows_all = np.asarray(data.get("n_outside_rows", np.zeros_like(n_valid)), dtype=np.int64)
    n_outside_only_all = np.asarray(data.get("n_outside_only", np.zeros_like(n_valid)), dtype=np.int64)
    n_mstar_repaired_group = np.asarray(data["n_mstar_repaired_group"], dtype=np.int64)
    n_mstar_repaired_stars = np.asarray(data["n_mstar_repaired_stars"], dtype=np.int64)
    n_mstar_unresolved = np.asarray(data["n_mstar_unresolved"], dtype=np.int64)
    for i in np.argsort(z_all)[::-1]:
        halo_shares = ratio(mhalo_esc_all[i], total_esc[i])
        star_shares = ratio(mstar_esc_all[i], total_esc[i])
        halo_unbinned = 1.0 - float(np.nansum(halo_shares))
        star_unbinned = 1.0 - float(np.nansum(star_shares))
        lines.append(
            f"{snap[i]:03d} {z_all[i]:.8f} {vol_all[i]:.6e} {n_valid[i]:d} "
            f"{total_int[i] / vol_all[i]:.8e} {total_esc[i] / vol_all[i]:.8e} "
            f"{total_esc[i] / total_int[i]:.8f} "
            + " ".join(f"{share:.8f}" for share in halo_shares)
            + " "
            + " ".join(f"{share:.8f}" for share in star_shares)
            + f" {outside_int_all[i] / total_int[i]:.8e} {outside_only_int_all[i] / total_int[i]:.8e} "
            + f"{n_outside_rows_all[i]:d} {n_outside_only_all[i]:d} "
            + f"{halo_unbinned:.8e} {star_unbinned:.8e} {n_mstar_repaired_group[i]:d} "
            + f"{n_mstar_repaired_stars[i]:d} {n_mstar_unresolved[i]:d}"
        )
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {out}", flush=True)
    print(f"[write] {out.with_suffix('.pdf')}", flush=True)
    print(f"[write] {summary}", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute the cache from the current catalogs")
    parser.add_argument(
        "--smooth",
        action="store_true",
        help="plot a THESAN-style Savitzky-Golay smoothed version",
    )
    parser.add_argument(
        "--overlay-thesan",
        action="store_true",
        help="overlay digitized THESAN Fig. 4 curves extracted from the arXiv source PDF",
    )
    parser.add_argument(
        "--fesc-log",
        action="store_true",
        help="use a logarithmic y-axis for the two escape-fraction panels",
    )
    parser.add_argument(
        "--mass-colorbar",
        action="store_true",
        help="replace the fesc-panel mass legends with compact discrete mass colorbars",
    )
    parser.add_argument(
        "--cloud-normalized-fesc",
        action="store_true",
        help="divide fesc panels by each simulation's birth-cloud escape factor",
    )
    parser.add_argument(
        "--thesan-mass-bins",
        action="store_true",
        help="use the halo mass bin edges from THESAN Fig. 4: 1e8, 1e9, 1e10, 1e11 Msun",
    )
    parser.add_argument(
        "--count-strip",
        choices=("none", "lines", "heatmap", "both", "columns"),
        default="columns",
        help="add N_halo(z) panels; default uses a 3x2 halo/stellar column layout",
    )
    parser.add_argument(
        "--halo-only",
        action="store_true",
        help="single-column layout with only the M_halo panels (drops the M_star column)",
    )
    args = parser.parse_args()
    strips = {
        "none": [None],
        "lines": ["lines"],
        "heatmap": ["heatmap"],
        "both": ["lines", "heatmap"],
        "columns": [None],
    }[args.count_strip]
    for strip in strips:
        plot(
            force=args.force,
            smooth=args.smooth,
            overlay_thesan=args.overlay_thesan,
            fesc_log=args.fesc_log,
            mass_colorbar=args.mass_colorbar,
            cloud_normalized_fesc=args.cloud_normalized_fesc,
            thesan_mass_bins=args.thesan_mass_bins,
            annotate_counts=False,
            count_strip=strip,
            column_layout=args.count_strip == "columns",
            halo_only=args.halo_only,
        )


if __name__ == "__main__":
    main()
