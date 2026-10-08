#!/usr/bin/env python3
"""
Quick exploratory analysis of all 4 merged LyC snapshots.
Compares fesc trends across z = 4.75, 8.90, 11.93, 15.02.
"""

import numpy as np
import h5py

CAT_DIR = "/home/yuanbian/orcd/pool/LyC/catalogs_newgc"
SNAPS = [
    (24,  "ion_024"),
    (36,  "ion_036"),
    (57,  "ion_057"),
    (121, "ion_121"),
]

def load_catalog(snap_id, name, variant="dtm"):
    """Load key arrays from a merged catalog."""
    path = f"{CAT_DIR}/{name}_{variant}.hdf5"
    with h5py.File(path, "r") as f:
        z = f.attrs["Redshift"]
        h = f.attrs["HubbleParam"]
        # Convert masses from 10^10 Msun/h to Msun
        unit_mass = 1e10 / h
        # COLT arrays and group catalog arrays may differ in length;
        # use the shorter length to keep them aligned.
        n_colt = len(f["gid"])
        n_gc   = len(f["M_200"])
        N = min(n_colt, n_gc)
        data = {
            "z": z,
            "h": h,
            "snap": snap_id,
            "N_halos": N,
            "gid": f["gid"][:N],
            "M_200": f["M_200"][:N] * unit_mass,
            "M_stars": f["M_stars"][:N] * unit_mass,
            "SFR": f["SFR_200"][:N],           # Msun/yr
            "f_esc": f["f_esc"][:N],
            "f_HI": f["f_HI"][:N],
            "f_HeI": f["f_HeI"][:N],
            "f_abs": f["f_abs"][:N],
            "Ndot_int": f["Ndot_int"][:N],
            "L_int": f["L_int"][:N],
        }
    return data

def print_header(text):
    print(f"\n{'='*70}")
    print(f"  {text}")
    print(f"{'='*70}")

def basic_stats(cat):
    """Print basic statistics for one snapshot."""
    z = cat["z"]
    N = cat["N_halos"]
    fe = cat["f_esc"]
    M = cat["M_200"]
    Ndot = cat["Ndot_int"]

    # Filter valid
    valid = (M > 0) & np.isfinite(fe)
    fe_v = fe[valid]
    M_v = M[valid]
    Ndot_v = Ndot[valid]

    # Ndot-weighted fesc
    w = Ndot_v
    fesc_Ndot = np.sum(w * fe_v) / np.sum(w) if np.sum(w) > 0 else np.nan

    print(f"\n--- snap{cat['snap']:03d}  z = {z:.2f}  N_halos = {N:,} ---")
    print(f"  M_200 range: [{np.log10(M_v.min()):.2f}, {np.log10(M_v.max()):.2f}] log Msun")
    print(f"  f_esc: median = {np.median(fe_v):.4f}, mean = {np.mean(fe_v):.4f}")
    print(f"  f_esc (Ndot-weighted) = {fesc_Ndot:.4f}")
    print(f"  Total Ndot_int = {np.sum(Ndot_v):.3e} photons/s")
    print(f"  Total Ndot_esc = {np.sum(Ndot_v * fe_v):.3e} photons/s")

    # Mass bins
    log_M = np.log10(M_v)
    bins = [7.5, 8.5, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 13.5]
    print(f"\n  {'Mass bin':>14s}  {'N_halos':>10s}  {'median fesc':>12s}  {'mean fesc':>10s}  {'Ndot-wt fesc':>13s}  {'Ndot_esc frac':>13s}")
    total_Ndot_esc = np.sum(Ndot_v * fe_v)
    for i in range(len(bins)-1):
        mask = (log_M >= bins[i]) & (log_M < bins[i+1])
        if mask.sum() == 0:
            continue
        fe_bin = fe_v[mask]
        Ndot_bin = Ndot_v[mask]
        wt = np.sum(Ndot_bin * fe_bin) / np.sum(Ndot_bin) if np.sum(Ndot_bin) > 0 else np.nan
        frac = np.sum(Ndot_bin * fe_bin) / total_Ndot_esc if total_Ndot_esc > 0 else np.nan
        print(f"  [{bins[i]:4.1f},{bins[i+1]:4.1f})  {mask.sum():10,d}  {np.median(fe_bin):12.4f}  {np.mean(fe_bin):10.4f}  {wt:13.4f}  {frac:13.4f}")

def fesc_vs_mass_profile(cat):
    """Compute median fesc vs M_halo profile."""
    fe = cat["f_esc"]
    M = cat["M_200"]
    valid = (M > 0) & np.isfinite(fe)
    log_M = np.log10(M[valid])
    fe_v = fe[valid]

    edges = np.arange(7.5, 13.5, 0.25)
    centers = 0.5*(edges[:-1] + edges[1:])
    medians = np.full(len(centers), np.nan)
    p16 = np.full(len(centers), np.nan)
    p84 = np.full(len(centers), np.nan)
    counts = np.zeros(len(centers), dtype=int)

    for i in range(len(centers)):
        mask = (log_M >= edges[i]) & (log_M < edges[i+1])
        n = mask.sum()
        counts[i] = n
        if n >= 10:
            medians[i] = np.median(fe_v[mask])
            p16[i] = np.percentile(fe_v[mask], 16)
            p84[i] = np.percentile(fe_v[mask], 84)

    return centers, medians, p16, p84, counts

def photon_budget_by_mass(cat):
    """Compute Ndot_esc fraction contributed by mass bins."""
    fe = cat["f_esc"]
    M = cat["M_200"]
    Ndot = cat["Ndot_int"]
    valid = (M > 0) & np.isfinite(fe) & np.isfinite(Ndot)
    log_M = np.log10(M[valid])
    fe_v = fe[valid]
    Ndot_v = Ndot[valid]

    total = np.sum(Ndot_v * fe_v)
    thresholds = [8.0, 9.0, 10.0, 10.5, 11.0, 12.0]
    print(f"\n  Photon budget cumulative (M_200 > threshold):")
    print(f"  {'Threshold':>12s}  {'Ndot_esc frac':>13s}  {'N_halos':>10s}")
    for thr in thresholds:
        mask = log_M >= thr
        frac = np.sum(Ndot_v[mask] * fe_v[mask]) / total if total > 0 else np.nan
        print(f"  > 10^{thr:.1f}     {frac:13.4f}  {mask.sum():10,d}")

def dust_comparison(snap_id, name):
    """Compare DTM vs dust-free for one snapshot."""
    dtm = load_catalog(snap_id, name, "dtm")
    df  = load_catalog(snap_id, name, "dustfree")

    fe_dtm = dtm["f_esc"]
    fe_df  = df["f_esc"]
    Ndot   = dtm["Ndot_int"]
    M      = dtm["M_200"]

    valid = (M > 0) & np.isfinite(fe_dtm) & np.isfinite(fe_df) & np.isfinite(Ndot)
    fe_dtm_v = fe_dtm[valid]
    fe_df_v  = fe_df[valid]
    Ndot_v   = Ndot[valid]
    M_v      = M[valid]

    wt_dtm = np.sum(Ndot_v * fe_dtm_v) / np.sum(Ndot_v)
    wt_df  = np.sum(Ndot_v * fe_df_v)  / np.sum(Ndot_v)

    print(f"\n  Dust comparison snap{snap_id:03d} (z={dtm['z']:.2f}):")
    print(f"    Ndot-weighted fesc: DTM={wt_dtm:.4f}, dust-free={wt_df:.4f}, ratio={wt_dtm/wt_df:.4f}")
    print(f"    Median fesc:        DTM={np.median(fe_dtm_v):.4f}, dust-free={np.median(fe_df_v):.4f}")

    # By mass bin
    log_M = np.log10(M_v)
    bins = [(8, 9), (9, 10), (10, 11), (11, 12), (12, 14)]
    print(f"    {'Mass bin':>14s}  {'ratio (med)':>12s}  {'ratio (Ndot-wt)':>16s}")
    for lo, hi in bins:
        mask = (log_M >= lo) & (log_M < hi)
        if mask.sum() < 10:
            continue
        med_ratio = np.median(fe_dtm_v[mask]) / np.median(fe_df_v[mask]) if np.median(fe_df_v[mask]) > 0 else np.nan
        w = Ndot_v[mask]
        wt_ratio = (np.sum(w*fe_dtm_v[mask])/np.sum(w)) / (np.sum(w*fe_df_v[mask])/np.sum(w)) if np.sum(w*fe_df_v[mask]) > 0 else np.nan
        print(f"    [{lo:2d},{hi:2d})         {med_ratio:12.4f}  {wt_ratio:16.4f}")

def cross_redshift_summary(catalogs):
    """Print cross-redshift comparison table."""
    print_header("CROSS-REDSHIFT SUMMARY")
    print(f"\n  {'snap':>5s}  {'z':>6s}  {'N_halos':>12s}  {'med fesc':>9s}  {'mean fesc':>10s}  {'Ndot-wt':>8s}  {'logM_max':>8s}  {'Ndot_tot':>12s}")
    for cat in catalogs:
        fe = cat["f_esc"]
        M = cat["M_200"]
        Ndot = cat["Ndot_int"]
        valid = (M > 0) & np.isfinite(fe)
        fe_v = fe[valid]
        M_v = M[valid]
        Ndot_v = Ndot[valid]
        wt = np.sum(Ndot_v * fe_v) / np.sum(Ndot_v) if np.sum(Ndot_v) > 0 else np.nan
        print(f"  {cat['snap']:5d}  {cat['z']:6.2f}  {cat['N_halos']:12,d}  {np.median(fe_v):9.4f}  {np.mean(fe_v):10.4f}  {wt:8.4f}  {np.log10(M_v.max()):8.2f}  {np.sum(Ndot_v):.3e}")

def agn_bump_check(catalogs):
    """Check if the non-monotonic AGN bump exists at each redshift."""
    print_header("AGN BUMP CHECK (fesc around M_200 ~ 10^10.5 - 10^11.5)")
    for cat in catalogs:
        fe = cat["f_esc"]
        M = cat["M_200"]
        valid = (M > 0) & np.isfinite(fe)
        log_M = np.log10(M[valid])
        fe_v = fe[valid]

        bins_check = [(9.5, 10.0), (10.0, 10.5), (10.5, 11.0), (11.0, 11.5), (11.5, 12.0)]
        print(f"\n  snap{cat['snap']:03d} (z={cat['z']:.2f}):")
        print(f"    {'Mass bin':>14s}  {'N':>8s}  {'median fesc':>12s}")
        for lo, hi in bins_check:
            mask = (log_M >= lo) & (log_M < hi)
            n = mask.sum()
            med = np.median(fe_v[mask]) if n >= 5 else np.nan
            print(f"    [{lo:.1f},{hi:.1f})  {n:8,d}  {med:12.4f}" if n >= 5 else f"    [{lo:.1f},{hi:.1f})  {n:8,d}  {'N/A':>12s}")

def sfr_analysis(cat):
    """Analyze fesc vs SFR."""
    fe = cat["f_esc"]
    sfr = cat["SFR"]
    M = cat["M_200"]
    valid = (M > 0) & np.isfinite(fe) & (sfr > 0)
    log_sfr = np.log10(sfr[valid])
    fe_v = fe[valid]

    edges = np.arange(-4, 3.5, 0.5)
    print(f"\n  fesc vs SFR (snap{cat['snap']:03d}, z={cat['z']:.2f}):")
    print(f"    {'SFR bin':>14s}  {'N':>8s}  {'median fesc':>12s}")
    for i in range(len(edges)-1):
        mask = (log_sfr >= edges[i]) & (log_sfr < edges[i+1])
        n = mask.sum()
        if n >= 10:
            print(f"    [{edges[i]:5.1f},{edges[i+1]:5.1f})  {n:8,d}  {np.median(fe_v[mask]):12.4f}")

def low_mass_dominated_check(catalogs):
    """Check which mass range dominates the photon budget at each z."""
    print_header("PHOTON BUDGET DOMINANCE: LOW vs HIGH MASS")
    threshold = 10.5  # log M_200
    print(f"\n  Threshold: M_200 = 10^{threshold} Msun")
    print(f"  {'snap':>5s}  {'z':>6s}  {'frac(M>thr)':>12s}  {'frac(M<thr)':>12s}  {'Dominant':>10s}")
    for cat in catalogs:
        fe = cat["f_esc"]
        M = cat["M_200"]
        Ndot = cat["Ndot_int"]
        valid = (M > 0) & np.isfinite(fe) & np.isfinite(Ndot)
        log_M = np.log10(M[valid])
        fe_v = fe[valid]
        Ndot_v = Ndot[valid]

        total = np.sum(Ndot_v * fe_v)
        hi = log_M >= threshold
        frac_hi = np.sum(Ndot_v[hi] * fe_v[hi]) / total if total > 0 else np.nan
        frac_lo = 1.0 - frac_hi
        dom = "HIGH-MASS" if frac_hi > 0.5 else "LOW-MASS"
        print(f"  {cat['snap']:5d}  {cat['z']:6.2f}  {frac_hi:12.4f}  {frac_lo:12.4f}  {dom:>10s}")


if __name__ == "__main__":
    print("Loading catalogs...")
    catalogs = []
    for snap_id, name in SNAPS:
        print(f"  Loading snap{snap_id:03d}...")
        cat = load_catalog(snap_id, name, "dtm")
        catalogs.append(cat)
        print(f"    z={cat['z']:.2f}, N={cat['N_halos']:,}")

    # 1. Basic stats per snapshot
    print_header("BASIC STATISTICS (DTM runs)")
    for cat in catalogs:
        basic_stats(cat)

    # 2. Cross-redshift summary
    cross_redshift_summary(catalogs)

    # 3. fesc vs M_halo profiles
    print_header("fesc vs M_halo MEDIAN PROFILES")
    for cat in catalogs:
        centers, medians, p16, p84, counts = fesc_vs_mass_profile(cat)
        print(f"\n  snap{cat['snap']:03d} (z={cat['z']:.2f}):")
        print(f"    {'logM':>6s}  {'N':>8s}  {'p16':>8s}  {'median':>8s}  {'p84':>8s}")
        for i in range(len(centers)):
            if counts[i] >= 10:
                print(f"    {centers[i]:6.2f}  {counts[i]:8,d}  {p16[i]:8.4f}  {medians[i]:8.4f}  {p84[i]:8.4f}")

    # 4. AGN bump check
    agn_bump_check(catalogs)

    # 5. Photon budget by mass
    print_header("PHOTON BUDGET BY MASS")
    for cat in catalogs:
        print(f"\n  snap{cat['snap']:03d} (z={cat['z']:.2f}):")
        photon_budget_by_mass(cat)

    # 6. Low vs high mass dominance
    low_mass_dominated_check(catalogs)

    # 7. Dust comparison at each z
    print_header("DUST COMPARISON ACROSS REDSHIFTS")
    for snap_id, name in SNAPS:
        dust_comparison(snap_id, name)

    # 8. SFR analysis for the two snapshots with most SFR data
    print_header("fesc vs SFR")
    for cat in catalogs:
        sfr_analysis(cat)

    print("\n\nDone.")
