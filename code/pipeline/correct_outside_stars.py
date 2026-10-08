#!/usr/bin/env python3
"""
Post-processing: add LyC contributions from stars outside R200 to catalogs.

Stars outside R200 escape with f_esc = f_cloud = 0.18 (cloud escape fraction).
Appends corrected fields to existing catalog HDF5 files (non-destructive).

New scalar fields (all halos):
  Ndot_outside        : ionizing photon rate from stars outside R200 [photons/s]
  Ndot_int_corr       : Ndot_int + Ndot_outside
  Ndot_esc_corr       : Ndot_esc + f_cloud * Ndot_outside
  f_esc_corr          : Ndot_esc_corr / Ndot_int_corr
  f_abs_corr          : f_abs * Ndot_int / Ndot_int_corr  (fraction absorbed, denom rescaled)
  f_HI_corr, f_HeI_corr, f_HeII_corr : same rescaling

New per-bin fields (massive halos only, shape [N_massive, 31]):
  bin_Ndot_outside    : per-bin photon rate from outside stars
  bin_f_esc_corr      : per-bin corrected escape fraction

New 3-band scalars (massive halos only):
  f_esc_HI_corr, f_esc_HeI_corr, f_esc_HeII_corr

Usage:
  python correct_outside_stars.py --snap 116 --dtm dtm
  python correct_outside_stars.py --snap 116 --dtm dustfree
  python correct_outside_stars.py --snap 116 --dtm both   # runs both
"""

import sys, os, time, argparse
import numpy as np
import h5py
from scipy.interpolate import RegularGridInterpolator
from astropy.cosmology import FlatLambdaCDM

sys.path.insert(0, os.path.dirname(__file__))
from config import get_simpath, BPASS_FILE

# ── Constants ─────────────────────────────────────────────────────────────────
F_CLOUD   = 0.18          # cloud escape fraction (EscapeFraction param in sim)
H_ERG_S   = 6.62607e-27   # Planck constant [erg s]
C_ANG_S   = 2.99792e18    # speed of light [Ang/s]
HC        = H_ERG_S * C_ANG_S  # hc [erg Ang]

CAT_DIR   = "/orcd/pool/008/yuanbian/LyC/catalogs"
BPASS_FILE_PATH = BPASS_FILE

# Cosmology matching the simulation
COSMO = FlatLambdaCDM(H0=67.66, Om0=0.30964144)
H100  = 0.6766

# ── Step 1: Pre-compute BPASS Ndot table ──────────────────────────────────────

def precompute_bpass_ndot(bin_edges_eV):
    """
    Integrate BPASS spectra over COLT energy bins.

    Returns
    -------
    ndot_total : (n_Z, n_age) array, total ionizing Ndot per Msun [photons/s/Msun]
    ndot_bins  : (n_Z, n_age, n_bins) array, per-bin Ndot per Msun
    ages_Gyr   : (n_age,) array
    Zs         : (n_Z,) array
    """
    print("[BPASS] Pre-computing Ndot table ...", flush=True)
    t0 = time.time()

    with h5py.File(BPASS_FILE_PATH, "r") as f:
        ages_Gyr  = f["age"][:]          # (51,) Gyr
        Zs        = f["metallicity"][:]   # (13,)
        wl_ang    = f["wavelength"][:]    # (100000,) Angstrom
        spectra   = f["spectra"][:]       # (13, 51, 100000) erg/s/Ang/Msun

    n_Z, n_age, n_wl = spectra.shape
    n_bins = len(bin_edges_eV) - 1

    # Convert bin edges to wavelength (Å): E[eV] → λ[Å] = 12398.4 / E
    eV_to_ang = 12398.4
    wl_edges  = eV_to_ang / bin_edges_eV  # note: high E → low λ, so reversed order

    # Ionizing wavelength range: λ < 912 Å (E > 13.6 eV)
    ion_mask = wl_ang < eV_to_ang / bin_edges_eV[0]   # λ < 912 Å
    wl_ion   = wl_ang[ion_mask]

    ndot_total = np.zeros((n_Z, n_age))
    ndot_bins  = np.zeros((n_Z, n_age, n_bins))

    # Weight for photon rate: L(λ)[erg/s/Å] → dNdot = L(λ)/E(λ) dλ = L(λ)*λ/hc dλ
    wl_weight = wl_ion / HC   # [Ang / (erg Ang)] = [1/erg]

    for iz in range(n_Z):
        for ia in range(n_age):
            spec_ion = spectra[iz, ia, ion_mask]  # erg/s/Ang/Msun
            integrand = spec_ion * wl_weight        # photons/s/Ang/Msun

            # Integrate each bin
            for ib in range(n_bins):
                wl_hi = wl_edges[ib]    # low-E edge → high wavelength
                wl_lo = wl_edges[ib+1]  # high-E edge → low wavelength
                if wl_lo >= wl_hi:
                    continue
                mask_bin = (wl_ion >= wl_lo) & (wl_ion < wl_hi)
                if mask_bin.sum() < 2:
                    continue
                ndot_bins[iz, ia, ib] = np.trapz(integrand[mask_bin], wl_ion[mask_bin])

            ndot_total[iz, ia] = ndot_bins[iz, ia, :].sum()

    print(f"[BPASS] Done in {time.time()-t0:.1f}s. "
          f"Max Ndot/Msun = {ndot_total.max():.3e} ph/s/Msun", flush=True)
    return ndot_total, ndot_bins, ages_Gyr, Zs


def make_interpolators(ndot_total, ndot_bins, ages_Gyr, Zs):
    """Build RegularGridInterpolator for fast per-star lookups."""
    log_ages = np.log10(ages_Gyr)
    log_Zs   = np.log10(Zs)

    interp_total = RegularGridInterpolator(
        (log_Zs, log_ages), ndot_total,
        method="linear", bounds_error=False, fill_value=0.0)

    interp_bins = [
        RegularGridInterpolator(
            (log_Zs, log_ages), ndot_bins[:, :, ib],
            method="linear", bounds_error=False, fill_value=0.0)
        for ib in range(ndot_bins.shape[2])
    ]
    return interp_total, interp_bins


# ── Step 2: Load FoF group catalog ───────────────────────────────────────────

def load_group_catalog(simpath, snap):
    """Load GroupPos, R200, OffsetType, LenType for stellar particles, plus M200 and Mstar."""
    fof_path = os.path.join(simpath, f"fof_subhalo_tab_{snap:03d}.hdf5")
    print(f"[FOF] Reading group catalog: {fof_path}", flush=True)
    t0 = time.time()
    with h5py.File(fof_path, "r") as f:
        grp          = f["Group"]
        group_pos    = grp["GroupPos"][:]              # (N_groups, 3) ckpc/h
        group_r200   = grp["Group_R_Crit200"][:]       # (N_groups,) ckpc/h (comoving)
        group_offset = grp["GroupOffsetType"][:, 4]    # (N_groups,) starting idx in PartType4
        group_len    = grp["GroupLenType"][:, 4]       # (N_groups,) number of stellar particles
        group_m200   = grp["Group_M_Crit200"][:]       # (N_groups,) 1e10 Msun/h
        group_mstar  = grp["GroupMassType"][:, 4]      # (N_groups,) 1e10 Msun/h
    print(f"[FOF] Loaded {len(group_pos):,} groups in {time.time()-t0:.1f}s", flush=True)
    return (group_pos, group_r200,
            group_offset.astype(np.int64), group_len.astype(np.int32),
            group_m200, group_mstar)


# ── Step 3: Load stellar particles ───────────────────────────────────────────

def load_star_particles(simpath, snap, box_size_ckpch):
    """Load all PartType4 stellar particles from snapshot."""
    snap_path = os.path.join(simpath, f"snap_{snap:03d}.hdf5")
    print(f"[SNAP] Reading PartType4: {snap_path}", flush=True)
    t0 = time.time()
    with h5py.File(snap_path, "r") as f:
        pt4        = f["PartType4"]
        coords_int = pt4["IntCoordinates"][:]          # (N_stars, 3) uint32
        a_form     = pt4["GFM_StellarFormationTime"][:] # (N_stars,) scale factor
        metallicity= pt4["GFM_Metallicity"][:]          # (N_stars,) mass fraction
        mass_code  = pt4["GFM_InitialMass"][:]          # (N_stars,) 1e10 Msun/h

    # Convert integer coords to comoving kpc/h
    coords_ckpch = coords_int.astype(np.float64) / 2**32 * box_size_ckpch

    # Exclude wind particles (a_form < 0)
    valid = a_form > 0.0
    print(f"[SNAP] {valid.sum():,} / {len(a_form):,} actual stars "
          f"(excluded {(~valid).sum():,} wind), loaded in {time.time()-t0:.1f}s", flush=True)

    return coords_ckpch, a_form, metallicity, mass_code, valid


# ── Step 4: Compute Ndot_outside per halo ────────────────────────────────────

def compute_ndot_outside(cat_gids, group_pos, group_r200,
                         group_offset, group_len,
                         coords_ckpch, a_form, metallicity, mass_code, valid_mask,
                         interp_total, interp_bins,
                         age_at_snap_Gyr, box_size_ckpch, n_bins,
                         massive_pos=None):
    """
    For each catalog halo, compute Ndot_outside (stars beyond R200).

    Returns
    -------
    ndot_out       : (N_halos,) total Ndot_outside per halo
    ndot_out_bins  : (N_massive, n_bins) per-bin Ndot_outside for massive halos
    """
    N = len(cat_gids)
    ndot_out = np.zeros(N, dtype=np.float64)

    # For massive halos (tracked by index in catalog)
    n_massive = massive_pos.shape[0] if massive_pos is not None else 0
    ndot_out_bins = np.zeros((n_massive, n_bins), dtype=np.float64) if n_massive > 0 else None

    # Precompute stellar ages from formation scale factors
    # Only compute for real stars (valid_mask)
    print("[CORR] Computing stellar ages ...", flush=True)
    t0 = time.time()
    # age = age_at_snap - age_at_formation, clip to [0.001, 100] Gyr
    a_form_valid = a_form[valid_mask]
    z_form_valid = 1.0 / np.clip(a_form_valid, 1e-4, 1.0) - 1.0
    # Batch cosmological age computation
    age_form_Gyr = COSMO.age(z_form_valid).value
    star_age_Gyr = np.maximum(age_at_snap_Gyr - age_form_Gyr, 1e-3)
    star_age_Gyr = np.minimum(star_age_Gyr, 100.0)
    star_Z       = metallicity[valid_mask]
    star_mass_Msun = mass_code[valid_mask] * 1e10 / H100   # convert to Msun
    star_coords  = coords_ckpch[valid_mask]
    print(f"[CORR] Ages computed in {time.time()-t0:.1f}s", flush=True)

    # Build lookup arrays: valid particle index → index in valid arrays
    # We need to map group particle offsets (which index ALL particles) to valid arrays
    # valid_cumsum[i] = number of valid stars among first i particles
    print("[CORR] Building valid-index mapping ...", flush=True)
    t0 = time.time()
    valid_cumsum = np.cumsum(valid_mask)  # length = N_all_stars
    print(f"[CORR] Mapping built in {time.time()-t0:.1f}s", flush=True)

    print(f"[CORR] Processing {N:,} halos ...", flush=True)
    t0 = time.time()
    log_Zs_min = np.log10(1e-5)
    log_Zs_max = np.log10(0.04)

    for i, gid in enumerate(cat_gids):
        if i % 500000 == 0 and i > 0:
            elapsed = time.time() - t0
            rate    = i / elapsed
            eta     = (N - i) / rate
            print(f"[CORR] {i:,}/{N:,} ({100*i/N:.1f}%) "
                  f"elapsed={elapsed:.0f}s eta={eta:.0f}s", flush=True)

        g_len = int(group_len[gid])
        if g_len == 0:
            continue

        g_off = int(group_offset[gid])
        g_end = g_off + g_len

        # Clip to actual particle array size (safety)
        n_all = len(valid_mask)
        if g_off >= n_all:
            continue
        g_end = min(g_end, n_all)

        # Find valid stars within this group's particle range
        n_valid_before_start = valid_cumsum[g_off - 1] if g_off > 0 else 0
        n_valid_in_group     = valid_cumsum[g_end - 1] - n_valid_before_start
        if n_valid_in_group == 0:
            continue

        # Slice into valid arrays
        vi_start = n_valid_before_start
        vi_end   = vi_start + n_valid_in_group

        s_coords = star_coords[vi_start:vi_end]  # (M, 3) ckpc/h
        s_age    = star_age_Gyr[vi_start:vi_end]
        s_Z      = star_Z[vi_start:vi_end]
        s_mass   = star_mass_Msun[vi_start:vi_end]

        # Distance from group center (with periodic BC)
        g_center = group_pos[gid]
        half_box = box_size_ckpch * 0.5
        dx = s_coords - g_center
        dx = dx - box_size_ckpch * np.floor((dx + half_box) / box_size_ckpch)
        dist = np.linalg.norm(dx, axis=1)  # ckpc/h (comoving, same units as R200)

        r200 = float(group_r200[gid])
        outside = dist > r200
        if outside.sum() == 0:
            continue

        # BPASS lookup for outside stars
        s_Z_out  = np.clip(s_Z[outside], 1e-5, 0.04)
        s_age_out= s_age[outside]
        s_mass_out = s_mass[outside]

        pts = np.column_stack([np.log10(s_Z_out), np.log10(s_age_out)])
        ndot_per_Msun = interp_total(pts)   # photons/s/Msun
        ndot_out[i] = np.sum(ndot_per_Msun * s_mass_out)

        # Per-bin for massive halos
        if massive_pos is not None and i < n_massive:
            for ib, interp_b in enumerate(interp_bins):
                ndot_b = interp_b(pts)
                ndot_out_bins[i, ib] = np.sum(ndot_b * s_mass_out)

    print(f"[CORR] Halo loop done in {time.time()-t0:.1f}s", flush=True)
    return ndot_out, ndot_out_bins


# ── Step 5: Apply correction and write to catalog ─────────────────────────────

def apply_correction(cat_path, ndot_out, ndot_out_bins, bin_edges_eV):
    """
    Read existing catalog fields, compute corrected values, append to HDF5.
    """
    print(f"[WRITE] Applying correction to {cat_path}", flush=True)
    n_bins = len(bin_edges_eV) - 1

    with h5py.File(cat_path, "a") as f:
        N = len(f["gid"])

        # ── Scalar fields (all halos) ──
        Ndot_int = f["Ndot_int"][:]     # photons/s
        Ndot_esc = f["f_esc"][:] * Ndot_int
        f_abs    = f["f_abs"][:]
        f_HI     = f["f_HI"][:]
        f_HeI    = f["f_HeI"][:]
        f_HeII   = f["f_HeII"][:]

        Ndot_out_arr = ndot_out[:N]   # align length
        Ndot_int_c   = Ndot_int + Ndot_out_arr
        Ndot_esc_c   = Ndot_esc + F_CLOUD * Ndot_out_arr

        # Safe division
        safe = Ndot_int_c > 0
        f_esc_c  = np.where(safe, Ndot_esc_c / Ndot_int_c, 0.0)
        # f_abs, f_HI/HeI/HeII rescale denominator (absorbed photons unchanged)
        scale    = np.where(safe, Ndot_int / Ndot_int_c, 1.0)
        f_abs_c  = f_abs  * scale
        f_HI_c   = f_HI   * scale
        f_HeI_c  = f_HeI  * scale
        f_HeII_c = f_HeII * scale

        def write_ds(name, data, units=b"", desc=b""):
            if name in f:
                del f[name]
            ds = f.create_dataset(name, data=data)
            if units:
                ds.attrs["units"] = units
            if desc:
                ds.attrs["description"] = desc

        write_ds("Ndot_outside",   Ndot_out_arr, b"photons/s",
                 b"Ionizing photon rate from stars outside R200")
        write_ds("Ndot_int_corr",  Ndot_int_c,   b"photons/s",
                 b"Ndot_int + Ndot_outside")
        write_ds("Ndot_esc_corr",  Ndot_esc_c,   b"photons/s",
                 b"Ndot_esc + f_cloud * Ndot_outside")
        write_ds("f_esc_corr",     f_esc_c,       b"",
                 b"Corrected LyC escape fraction (includes stars outside R200)")
        write_ds("f_abs_corr",     f_abs_c,       b"",
                 b"Corrected absorption fraction (denom rescaled)")
        write_ds("f_HI_corr",      f_HI_c,        b"",
                 b"Corrected HI-absorbed fraction")
        write_ds("f_HeI_corr",     f_HeI_c,       b"",
                 b"Corrected HeI-absorbed fraction")
        write_ds("f_HeII_corr",    f_HeII_c,      b"",
                 b"Corrected HeII-absorbed fraction")

        print(f"[WRITE] Scalar fields written. "
              f"Median f_esc: {np.median(f_esc_c[f_esc_c>0]):.4f} "
              f"(was {np.median(f['f_esc'][f['f_esc'][:]>0]):.4f})", flush=True)

        # ── Per-bin fields (massive halos only) ──
        if "bin_Ndot" not in f or ndot_out_bins is None:
            print("[WRITE] No massive halo per-bin data, skipping bin correction.", flush=True)
            return

        massive_gid = f["massive_gid"][:]
        N_massive   = len(massive_gid)

        # Map massive gid → catalog index (gid is the catalog row index)
        gids_all    = f["gid"][:]
        gid_to_idx  = {int(g): i for i, g in enumerate(gids_all)}
        massive_idx = np.array([gid_to_idx.get(int(mg), -1) for mg in massive_gid])

        bin_Ndot    = f["bin_Ndot"][:]     # (N_massive, 31)
        bin_f_esc   = f["bin_f_esc"][:]   # (N_massive, 31)

        # Ndot_outside per bin for massive halos (matched by massive_idx)
        m_ndot_out_bins = np.zeros((N_massive, n_bins), dtype=np.float64)
        if ndot_out_bins is not None:
            for j, midx in enumerate(massive_idx):
                if midx >= 0 and midx < len(ndot_out_bins):
                    m_ndot_out_bins[j] = ndot_out_bins[midx]

        bin_Ndot_esc_c = bin_f_esc * bin_Ndot + F_CLOUD * m_ndot_out_bins
        bin_Ndot_int_c = bin_Ndot + m_ndot_out_bins
        safe_b         = bin_Ndot_int_c > 0
        bin_f_esc_c    = np.where(safe_b, bin_Ndot_esc_c / bin_Ndot_int_c, 0.0)

        write_ds("bin_Ndot_outside", m_ndot_out_bins,
                 b"photons/s", b"Per-bin ionizing photon rate from stars outside R200")
        write_ds("bin_f_esc_corr",   bin_f_esc_c,
                 b"", b"Per-bin corrected escape fraction")

        # 3-band aggregated scalars
        edges = bin_edges_eV
        HI_mask  = (edges[:-1] >= 13.6)  & (edges[1:] <= 24.59)
        HeI_mask = (edges[:-1] >= 24.59) & (edges[1:] <= 54.42)
        HeII_mask=  edges[:-1] >= 54.42

        def band_fesc(mask):
            ndot_esc_band = (bin_Ndot_esc_c[:, mask]).sum(axis=1)
            ndot_int_band = (bin_Ndot_int_c[:, mask]).sum(axis=1)
            s = ndot_int_band > 0
            out = np.zeros(N_massive)
            out[s] = ndot_esc_band[s] / ndot_int_band[s]
            return out

        write_ds("f_esc_HI_corr",   band_fesc(HI_mask),
                 b"", b"Corrected HI-band (13.6-24.59 eV) escape fraction")
        write_ds("f_esc_HeI_corr",  band_fesc(HeI_mask),
                 b"", b"Corrected HeI-band (24.59-54.42 eV) escape fraction")
        write_ds("f_esc_HeII_corr", band_fesc(HeII_mask),
                 b"", b"Corrected HeII-band (>54.42 eV) escape fraction")

        print(f"[WRITE] Per-bin fields written for {N_massive} massive halos.", flush=True)


# Default runlist location. This MUST match the group-catalog vintage the
# catalog itself was built against, because compute_outside_only() uses the
# runlist to enumerate candidate skipped halos by gid. Production tables/ holds
# the 2026-05-05 pre-swap runlists, which share only ~57% of their gids with
# the current tables_newgc/ ones (074/092/111/121; 097/116 happen to be
# identical). Feeding the wrong vintage silently mis-populates outside_only and
# shows up as an unphysical snapshot-to-snapshot swing in the global f_esc.
# Override with --tables-dir.
RLBASE = "/home/yuanbian/project/LyC/tables"


# ── Step 6: Outside-only halos (all stars outside R200, no COLT run) ──────────

def compute_outside_only(snap, cat_gid_set,
                         group_pos, group_r200, group_m200, group_mstar,
                         group_offset, group_len,
                         coords_ckpch, a_form, metallicity, mass_code, valid_mask,
                         interp_total,
                         age_at_snap_Gyr, box_size_ckpch, tables_dir=None):
    """
    Find runlist halos whose valid stars are ALL outside R200 (skipped by COLT),
    and compute their Ndot_outside.

    Returns (gids, ndot_out, r200, m200, mstar) arrays, or (None,)*5 if no runlist.
    """
    rl_path = os.path.join(tables_dir or RLBASE, f"runlist_snap{snap:03d}.npy")
    if not os.path.exists(rl_path):
        print(f"[OUT-ONLY] No runlist at {rl_path}, skipping.", flush=True)
        return None, None, None, None, None

    rl_all   = np.load(rl_path)
    n_groups = len(group_r200)
    rl_gids  = rl_all[rl_all < n_groups].astype(np.int64)
    print(f"[OUT-ONLY] Runlist {len(rl_gids):,} halos; catalog {len(cat_gid_set):,}", flush=True)

    # Precompute stellar ages for all valid particles (same logic as compute_ndot_outside)
    print("[OUT-ONLY] Computing stellar ages ...", flush=True)
    t0 = time.time()
    a_form_valid   = a_form[valid_mask]
    z_form_valid   = 1.0 / np.clip(a_form_valid, 1e-4, 1.0) - 1.0
    age_form_Gyr   = COSMO.age(z_form_valid).value
    star_age_Gyr   = np.clip(age_at_snap_Gyr - age_form_Gyr, 1e-3, 100.0)
    star_Z         = metallicity[valid_mask]
    star_mass_Msun = mass_code[valid_mask] * 1e10 / H100
    star_coords    = coords_ckpch[valid_mask]
    valid_cumsum   = np.cumsum(valid_mask)
    print(f"[OUT-ONLY] Ages done in {time.time()-t0:.1f}s", flush=True)

    half_box = box_size_ckpch * 0.5
    n_all    = len(valid_mask)
    out_gids, out_ndot = [], []

    print(f"[OUT-ONLY] Scanning runlist for outside-only halos ...", flush=True)
    t0 = time.time()
    for gid in rl_gids:
        if gid in cat_gid_set:
            continue  # already in catalog (has COLT result)

        g_len = int(group_len[gid])
        if g_len == 0:
            continue
        r200 = float(group_r200[gid])

        g_off = int(group_offset[gid])
        g_end = min(g_off + g_len, n_all)
        if g_off >= n_all:
            continue

        n_before = valid_cumsum[g_off - 1] if g_off > 0 else 0
        n_in     = valid_cumsum[g_end - 1] - n_before
        if n_in == 0:
            continue  # only wind particles

        vi = slice(n_before, n_before + n_in)
        s_coords = star_coords[vi]
        s_age    = star_age_Gyr[vi]
        s_Z      = star_Z[vi]
        s_mass   = star_mass_Msun[vi]

        g_center = group_pos[gid]
        dx = s_coords - g_center
        dx = dx - box_size_ckpch * np.floor((dx + half_box) / box_size_ckpch)
        dist = np.linalg.norm(dx, axis=1)

        if r200 > 0.0 and (dist <= r200).any():
            # Has at least one star inside R200 — should have been in catalog
            # (pipeline failure or other issue). Skip to avoid double-counting.
            continue
        # r200 <= 0: SUBFIND SO inversion never converged (typically ~10 DM
        # particle, sub-resolution FoF fragments) -- no "inside" is defined,
        # so every real star in the group counts as outside by construction.

        # All valid stars are outside R200
        pts           = np.column_stack([
            np.log10(np.clip(s_Z, 1e-5, 0.04)),
            np.log10(s_age),
        ])
        ndot_per_Msun = interp_total(pts)
        out_gids.append(gid)
        out_ndot.append(float(np.sum(ndot_per_Msun * s_mass)))

    elapsed = time.time() - t0
    print(f"[OUT-ONLY] Scan done in {elapsed:.0f}s. Found {len(out_gids):,} outside-only halos",
          flush=True)

    if not out_gids:
        return None, None, None, None, None

    gids   = np.array(out_gids, dtype=np.int64)
    ndots  = np.array(out_ndot,  dtype=np.float64)
    r200s  = group_r200[gids]
    m200s  = group_m200[gids]
    mstars = group_mstar[gids]
    print(f"[OUT-ONLY] Total Ndot_outside = {ndots.sum():.3e} ph/s", flush=True)
    return gids, ndots, r200s, m200s, mstars


def write_outside_only_group(cat_path, gids, ndot_out, r200, m200, mstar):
    """
    Append /outside_only/ group to catalog HDF5.
    These halos have Ndot_int=0; all LyC escapes with f_cloud=0.18.
    """
    ndot_esc = F_CLOUD * ndot_out
    print(f"[OUT-ONLY] Writing {len(gids):,} halos to {cat_path}::/outside_only/", flush=True)
    with h5py.File(cat_path, "a") as f:
        if "outside_only" in f:
            del f["outside_only"]
        grp = f.create_group("outside_only")
        grp.attrs["description"] = (
            "Runlist halos with all stars outside R200 — no COLT emission run. "
            "f_esc=0.18 (cloud escape fraction) for all photons."
        )
        grp.attrs["f_cloud"] = F_CLOUD

        def ds(name, data, units="", desc=""):
            d = grp.create_dataset(name, data=data)
            if units: d.attrs["units"] = units
            if desc:  d.attrs["description"] = desc

        ds("gid",           gids,                            desc="FoF group index")
        ds("R_200",         r200,    units="ckpc/h",         desc="R200 critical (comoving)")
        ds("M_200",         m200,    units="1e10 Msun/h",    desc="M200 critical")
        ds("M_stars",       mstar,   units="1e10 Msun/h",    desc="Stellar mass (FoF group)")
        ds("Ndot_int",      np.zeros(len(gids)), units="photons/s",
           desc="Intrinsic ionizing rate inside R200 (0 — no stars inside R200)")
        ds("Ndot_outside",  ndot_out, units="photons/s",
           desc="Ionizing rate from stars outside R200 (BPASS integral)")
        ds("Ndot_int_corr", ndot_out, units="photons/s",
           desc="Corrected total ionizing rate (= Ndot_outside since Ndot_int=0)")
        ds("Ndot_esc_corr", ndot_esc, units="photons/s",
           desc="Corrected escaping ionizing rate (= f_cloud * Ndot_outside)")
        ds("f_esc_corr",    np.full(len(gids), F_CLOUD),
           desc="Corrected escape fraction (= f_cloud = 0.18 for all)")
        ds("f_esc",         np.zeros(len(gids)),
           desc="COLT escape fraction for inside-R200 stars (0 — no stars inside R200)")

    print(f"[OUT-ONLY] Done. Ndot_outside total={ndot_out.sum():.3e}, "
          f"Ndot_esc total={ndot_esc.sum():.3e}", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def process_snap_dtm(snap, dtm_label, simpath_override=None, cat_dir=None, tables_dir=None):
    # cat_dir defaults to the production catalogs. A campaign rebuilding
    # catalogs elsewhere must pass its own directory, or this appends the
    # correction to the production files instead of its own.
    cat_path = os.path.join(cat_dir or CAT_DIR, f"ion_{snap:03d}_{dtm_label}.hdf5")
    if not os.path.exists(cat_path):
        print(f"[SKIP] {cat_path} not found", flush=True)
        return

    print(f"\n{'='*60}", flush=True)
    print(f"Processing snap={snap} dtm={dtm_label}", flush=True)
    print(f"{'='*60}", flush=True)

    simpath = simpath_override or get_simpath(snap)

    # Redshift and age at snapshot
    with h5py.File(os.path.join(simpath, f"fof_subhalo_tab_{snap:03d}.hdf5"), "r") as f:
        z_snap        = float(f["Header"].attrs["Redshift"])
        box_size      = float(f["Header"].attrs["BoxSize"])  # ckpc/h

    age_at_snap = COSMO.age(z_snap).value  # Gyr
    print(f"[INFO] z={z_snap:.4f}, age={age_at_snap:.3f} Gyr, BoxSize={box_size:.1f} ckpc/h",
          flush=True)

    # Load catalog
    with h5py.File(cat_path, "r") as f:
        cat_gids    = f["gid"][:].astype(np.int64)
        bin_edges_eV= f["bin_edges_eV"][:]
        has_massive = "massive_gid" in f
        massive_pos = f["massive_gid"][:] if has_massive else None

    n_bins = len(bin_edges_eV) - 1
    print(f"[INFO] Catalog: {len(cat_gids):,} halos, "
          f"{0 if massive_pos is None else len(massive_pos):,} massive", flush=True)

    # Pre-compute BPASS Ndot table
    ndot_total, ndot_bins, ages_Gyr, Zs = precompute_bpass_ndot(bin_edges_eV)
    interp_total, interp_bins = make_interpolators(ndot_total, ndot_bins, ages_Gyr, Zs)

    # Load group catalog
    group_pos, group_r200, group_offset, group_len, group_m200, group_mstar = \
        load_group_catalog(simpath, snap)

    # Load stellar particles
    coords_ckpch, a_form, metallicity, mass_code, valid_mask = \
        load_star_particles(simpath, snap, box_size)

    # Compute Ndot_outside per halo
    ndot_out, ndot_out_bins = compute_ndot_outside(
        cat_gids, group_pos, group_r200, group_offset, group_len,
        coords_ckpch, a_form, metallicity, mass_code, valid_mask,
        interp_total, interp_bins,
        age_at_snap, box_size, n_bins,
        massive_pos=massive_pos)

    # Write corrected fields (for halos already in catalog)
    apply_correction(cat_path, ndot_out, ndot_out_bins, bin_edges_eV)

    # Handle halos skipped by COLT that have all stars outside R200
    oo_gids, oo_ndot, oo_r200, oo_m200, oo_mstar = compute_outside_only(
        snap, set(cat_gids.tolist()),
        group_pos, group_r200, group_m200, group_mstar,
        group_offset, group_len,
        coords_ckpch, a_form, metallicity, mass_code, valid_mask,
        interp_total,
        age_at_snap, box_size, tables_dir=tables_dir)
    if oo_gids is not None:
        write_outside_only_group(cat_path, oo_gids, oo_ndot, oo_r200, oo_m200, oo_mstar)

    print(f"[DONE] snap={snap} dtm={dtm_label}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snap", type=int, required=True)
    parser.add_argument("--dtm",  type=str, default="both",
                        choices=["dtm", "dustfree", "both"])
    parser.add_argument("--catalogs-dir", type=str, default=None,
                        help=f"directory holding ion_NNN_*.hdf5 (default: {CAT_DIR})")
    parser.add_argument("--tables-dir", type=str, default=None,
                        help=f"directory holding runlist_snapNNN.npy (default: {RLBASE}); "
                             "must match the group-catalog vintage of the catalog being corrected")
    parser.add_argument("--simpath", type=str, default=None,
                        help="override get_simpath(snap); needed for snaps "
                             "whose standard tree lacks the monolithic "
                             "snap_NNN.hdf5 wrapper (e.g. snap 24)")
    args = parser.parse_args()

    labels = ["dtm", "dustfree"] if args.dtm == "both" else [args.dtm]
    for label in labels:
        process_snap_dtm(args.snap, label, simpath_override=args.simpath,
                         cat_dir=args.catalogs_dir, tables_dir=args.tables_dir)


if __name__ == "__main__":
    main()
