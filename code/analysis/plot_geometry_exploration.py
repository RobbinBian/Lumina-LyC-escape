#!/usr/bin/env python3
"""
Large-sample geometry exploration for the LyC figure series.

This script scans the massive-halo angular-map catalogs and joins them to
selected FoF/Subfind fields.  It is meant as a notebook-friendly diagnostic
layer: run it, inspect the prelim figures, then promote only the clearest
science relation into the final figure set.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import matplotlib
import numpy as np

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


ROOT = Path(__file__).resolve().parents[2]
CAT_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
CACHE_DIR = ROOT / "figures" / "_intermediate_cache" / "geometry_exploration"
OUT_DIR = ROOT / "figures" / "geometry_exploration"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = CACHE_DIR / "geometry_exploration_metrics_no086_v1.npz"
SUMMARY_PATH = OUT_DIR / "geometry_exploration_summary.txt"

SNAPS = [57, 80, 121]
F_ESC_CLOUD = 0.18
KPC_CM = 3.0856775814671916e21

SIMPATH_Z_HIGH = Path("/orcd/data/mvogelsb/005/mkilab001/mvogelsblab003/Lab/Thesan-XL/Flagship_new/output")
SIMPATH_NEW_SUBFIND = Path("/orcd/data/mvogelsb/001/Lumina/500cMpc_new_subfind")
SIMPATH_NEW_SUBFIND_V2 = Path("/orcd/data/mvogelsb/001/Lumina/500cMpc_new_subfind_above_z_4p75")
NEW_SUBFIND_SNAPS = {66}
NEW_SUBFIND_V2_SNAPS = {48, 80, 97, 116}

MASS_LINES = [
    (11.0, 11.5, "#0072B2", r"$10^{11}-10^{11.5}M_\odot$"),
    (11.5, 12.0, "#E69F00", r"$10^{11.5}-10^{12}M_\odot$"),
    (12.0, 13.5, "#D55E00", r"$>10^{12}M_\odot$"),
]


@dataclass
class Row:
    snap: int
    z: float
    gid: np.ndarray
    log_mhalo: np.ndarray
    log_mstar: np.ndarray
    log_sfr: np.ndarray
    log_ndot: np.ndarray
    fesc_df: np.ndarray
    fesc_dtm: np.ndarray
    nesc_dtm: np.ndarray
    dust_supp: np.ndarray
    fesc_resid_df: np.ndarray
    a50_df: np.ndarray
    gini_df: np.ndarray
    top10_df: np.ndarray
    face_edge_df: np.ndarray
    labs_scalar_r200_df: np.ndarray
    labs_hi_r200_df: np.ndarray
    labs_all_r200_df: np.ndarray
    radial_r50_df: np.ndarray
    radial_r80_df: np.ndarray
    radial_core_frac_df: np.ndarray
    radial_profile_df: np.ndarray
    bin_energy_centers_ev: np.ndarray
    bin_labs_r200_df: np.ndarray
    rstar_half_r200: np.ndarray
    sfr_half_frac: np.ndarray
    jgas_star_angle_deg: np.ndarray
    gas_frac_c200: np.ndarray
    star_frac_c200: np.ndarray
    age50_int_myr: np.ndarray
    age50_esc_myr: np.ndarray
    young10_int_frac: np.ndarray
    young10_esc_frac: np.ndarray


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 8.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.8,
            "axes.linewidth": 0.78,
            "lines.linewidth": 1.25,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.minor.visible": True,
            "ytick.minor.visible": True,
            "legend.frameon": False,
            "figure.dpi": 160,
            "savefig.dpi": 320,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def catalog_path(snap: int, variant: str) -> Path:
    return CAT_DIR / f"ion_{snap:03d}_{variant}.hdf5"


def simpath(snap: int) -> Path:
    if snap in NEW_SUBFIND_V2_SNAPS:
        return SIMPATH_NEW_SUBFIND_V2
    if snap in NEW_SUBFIND_SNAPS:
        return SIMPATH_NEW_SUBFIND
    return SIMPATH_Z_HIGH


def groupcat_path(snap: int) -> Path:
    return simpath(snap) / f"fof_subhalo_tab_{snap:03d}.hdf5"


def savefig(fig: plt.Figure, stem: str) -> None:
    for ext in ("png", "pdf"):
        path = OUT_DIR / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight")
        print(f"[write] {path}", flush=True)
    plt.close(fig)


def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, qs: list[float]) -> np.ndarray:
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(m) == 0:
        return np.full(len(qs), np.nan)
    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return np.interp(qs, cdf, v)


def gini_rows(arr: np.ndarray) -> np.ndarray:
    values = np.sort(np.clip(arr, 0.0, None), axis=1)
    total = values.sum(axis=1)
    n_pix = values.shape[1]
    ii = np.arange(1, n_pix + 1, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (2.0 * (values * ii).sum(axis=1) / (n_pix * total)) - (n_pix + 1.0) / n_pix
    return np.where(total > 0, out, np.nan)


def half_flux_area(arr: np.ndarray) -> np.ndarray:
    values = np.sort(np.clip(arr, 0.0, None), axis=1)[:, ::-1]
    total = values.sum(axis=1)
    cdf = np.cumsum(values, axis=1)
    hit = cdf >= 0.5 * total[:, None]
    idx = np.argmax(hit, axis=1) + 1
    return np.where(total > 0, idx / arr.shape[1], np.nan)


def top_fraction(arr: np.ndarray, frac: float = 0.10) -> np.ndarray:
    values = np.clip(arr, 0.0, None)
    n_top = max(1, int(round(values.shape[1] * frac)))
    top = np.partition(values, -n_top, axis=1)[:, -n_top:]
    total = values.sum(axis=1)
    return np.where(total > 0, top.sum(axis=1) / total, np.nan)


def fold_mu(mu: np.ndarray) -> np.ndarray:
    south = mu[:, :50]
    north = mu[:, 99:49:-1]
    return 0.5 * (south + north)


def face_edge_ratio(mu: np.ndarray) -> np.ndarray:
    folded = fold_mu(np.clip(mu, 0.0, None))
    face = np.nanmean(folded[:, :10], axis=1)
    edge = np.nanmean(folded[:, -10:], axis=1)
    return ratio(face, edge)


def running_mass_residual(log_mass: np.ndarray, fesc: np.ndarray) -> np.ndarray:
    logf = np.log10(np.clip(fesc, 1.0e-9, None))
    order = np.argsort(log_mass)
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    sorted_logf = logf[order]
    n = len(order)
    win = max(21, min(701, n // 15 if n >= 600 else max(5, n // 3)))
    if win % 2 == 0:
        win += 1
    half = win // 2
    med = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        med[i] = np.nanmedian(sorted_logf[lo:hi])
    return logf - med[inv]


def read_indexed(ds: h5py.Dataset, indices: np.ndarray, fill: float = np.nan) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    shape = (indices.size,) + ds.shape[1:]
    out = np.full(shape, fill, dtype=np.float64)
    valid = indices >= 0
    if not np.any(valid):
        return out
    pos = np.where(valid)[0]
    order = np.argsort(indices[valid])
    idx_sorted = indices[valid][order]
    pos_sorted = pos[order]
    uniq, inv = np.unique(idx_sorted, return_inverse=True)
    values = np.asarray(ds[uniq], dtype=np.float64)
    out[pos_sorted] = values[inv]
    return out


def read_groupcat_metrics(snap: int, gids: np.ndarray, subhalo_id: np.ndarray, r200_ckpc_h: np.ndarray) -> dict[str, np.ndarray]:
    n = gids.size
    out = {
        "rstar_half_r200": np.full(n, np.nan),
        "sfr_half_frac": np.full(n, np.nan),
        "jgas_star_angle_deg": np.full(n, np.nan),
        "gas_frac_c200": np.full(n, np.nan),
        "star_frac_c200": np.full(n, np.nan),
    }
    path = groupcat_path(snap)
    if not path.exists():
        print(f"[warn] group catalog missing for snap{snap:03d}: {path}", flush=True)
        return out
    if n > 10_000:
        print(
            f"[skip] snap{snap:03d} FoF/Subfind random join for {n:,} haloes; "
            "RT geometry metrics remain complete",
            flush=True,
        )
        return out

    print(f"[join] snap{snap:03d} FoF/Subfind fields", flush=True)
    with h5py.File(path, "r", rdcc_nbytes=96 * 1024 * 1024) as f:
        group = f["Group"]
        mtype_key = "GroupMassType_Crit200" if "GroupMassType_Crit200" in group else "GroupMassType"
        jgas_key = "Group_Jgas_Crit200" if "Group_Jgas_Crit200" in group else "Group_Jgas"
        jstar_key = "Group_Jstars_Crit200" if "Group_Jstars_Crit200" in group else "Group_Jstars"
        mtype = read_indexed(group[mtype_key], gids)
        total = np.nansum(mtype, axis=1)
        out["gas_frac_c200"] = ratio(mtype[:, 0], total)
        out["star_frac_c200"] = ratio(mtype[:, 4], total)

        jgas = read_indexed(group[jgas_key], gids)
        jstar = read_indexed(group[jstar_key], gids)
        dot = np.nansum(jgas * jstar, axis=1)
        norm = np.linalg.norm(jgas, axis=1) * np.linalg.norm(jstar, axis=1)
        cosang = np.clip(ratio(dot, norm), -1.0, 1.0)
        out["jgas_star_angle_deg"] = np.degrees(np.arccos(cosang))

        sub = f["Subhalo"]
        valid_sub = np.asarray(subhalo_id, dtype=np.int64)
        half = read_indexed(sub["SubhaloHalfmassRadType"], valid_sub)
        sub_sfr = read_indexed(sub["SubhaloSFR"], valid_sub).reshape(-1)
        sub_sfr_half = read_indexed(sub["SubhaloSfrInHalfRad"], valid_sub).reshape(-1)
        out["rstar_half_r200"] = ratio(half[:, 4], r200_ckpc_h)
        out["sfr_half_frac"] = ratio(sub_sfr_half, sub_sfr)

    return out


def radial_metrics(radial_avg: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prof = np.clip(np.asarray(radial_avg, dtype=np.float64), 0.0, None)
    nbin = prof.shape[1]
    edges = np.linspace(0.0, 1.5, nbin + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    annulus = edges[1:] ** 2 - edges[:-1] ** 2
    flux = prof * annulus[None, :]
    total = np.sum(flux, axis=1)
    cdf = np.cumsum(flux, axis=1)
    r50 = np.full(prof.shape[0], np.nan)
    r80 = np.full(prof.shape[0], np.nan)
    core = np.full(prof.shape[0], np.nan)
    for i in range(prof.shape[0]):
        if not np.isfinite(total[i]) or total[i] <= 0:
            continue
        frac = cdf[i] / total[i]
        r50[i] = np.interp(0.50, frac, centers)
        r80[i] = np.interp(0.80, frac, centers)
        core[i] = np.interp(0.30, centers, frac)
    mean = np.nanmean(prof, axis=1)
    norm_prof = np.divide(prof, mean[:, None], out=np.full_like(prof, np.nan), where=mean[:, None] > 0)
    return r50, r80, core, norm_prof.astype(np.float32)


def bin_absorption_lengths(
    bin_l_abs: np.ndarray,
    bin_ndot: np.ndarray,
    edges_ev: np.ndarray,
    r200_cm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    labs = ratio(bin_l_abs, r200_cm[:, None])
    centers = np.sqrt(edges_ev[:-1] * edges_ev[1:])

    def weighted_band(mask: np.ndarray) -> np.ndarray:
        weights = np.where(mask[None, :], bin_ndot, 0.0)
        return ratio(np.nansum(labs * weights, axis=1), np.nansum(weights, axis=1))

    hi_mask = (edges_ev[:-1] >= 13.6) & (edges_ev[1:] <= 24.59)
    all_mask = np.isfinite(centers)
    return centers, labs.astype(np.float32), weighted_band(hi_mask), weighted_band(all_mask)


def star_age_metrics(handle: h5py.File, main_indices: np.ndarray) -> dict[str, np.ndarray]:
    n = main_indices.size
    out = {
        "age50_int_myr": np.full(n, np.nan),
        "age50_esc_myr": np.full(n, np.nan),
        "young10_int_frac": np.full(n, np.nan),
        "young10_esc_frac": np.full(n, np.nan),
    }
    if "stars" not in handle or "age_star" not in handle["stars"]:
        return out

    print("  [stars] photon-weighted ages", flush=True)
    stars = handle["stars"]
    offsets = stars["offset"]
    age_ds = stars["age_star"]
    int_ds = stars["Ndot_int"]
    esc_key = "Ndot_esc" if "Ndot_esc" in stars else "Ndot_int"
    esc_ds = stars[esc_key]
    starts = np.asarray(offsets[main_indices], dtype=np.int64)
    stops = np.asarray(offsets[main_indices + 1], dtype=np.int64)
    for i, (start, stop) in enumerate(zip(starts, stops)):
        if stop <= start:
            continue
        age = np.asarray(age_ds[start:stop], dtype=np.float64)
        wint = np.asarray(int_ds[start:stop], dtype=np.float64)
        wesc = np.asarray(esc_ds[start:stop], dtype=np.float64)
        out["age50_int_myr"][i] = weighted_quantile(age, wint, [0.5])[0]
        out["age50_esc_myr"][i] = weighted_quantile(age, wesc, [0.5])[0]
        out["young10_int_frac"][i] = ratio(np.array([np.nansum(wint[age <= 10.0])]), np.array([np.nansum(wint)]))[0]
        out["young10_esc_frac"][i] = ratio(np.array([np.nansum(wesc[age <= 10.0])]), np.array([np.nansum(wesc)]))[0]
    return out


def load_snapshot(snap: int) -> Row:
    print(f"[load] snap{snap:03d}", flush=True)
    with h5py.File(catalog_path(snap, "dtm"), "r", rdcc_nbytes=96 * 1024 * 1024) as fd, h5py.File(
        catalog_path(snap, "dustfree"), "r", rdcc_nbytes=96 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        mg_d = fd["massive_gid"][:].astype(np.int64)
        mg_f = ff["massive_gid"][:].astype(np.int64)
        common, idx_d, idx_f = np.intersect1d(mg_d, mg_f, return_indices=True)
        if common.size == 0:
            raise RuntimeError(f"snap{snap:03d}: no common massive angular maps")

        gid_d = fd["gid"][:]
        gid_f = ff["gid"][:]
        main_d = np.searchsorted(gid_d, common)
        main_f = np.searchsorted(gid_f, common)
        ok = (
            (main_d < gid_d.size)
            & (main_f < gid_f.size)
            & (gid_d[main_d] == common)
            & (gid_f[main_f] == common)
        )
        common = common[ok]
        idx_d = idx_d[ok]
        idx_f = idx_f[ok]
        main_d = main_d[ok]
        main_f = main_f[ok]

        mhalo = fd["M_200"][main_d] * mass_unit
        mstar = fd["M_stars"][main_d] * mass_unit
        sfr = fd["SFR_200"][main_d]
        ndot = fd["Ndot_int"][main_d]
        r200_ckpc_h = fd["R_200"][main_d]
        r200_cm = r200_ckpc_h / h / (1.0 + z) * KPC_CM
        subhalo_id = fd["subhalo_id"][main_d].astype(np.int64)

        fesc_dtm = F_ESC_CLOUD * fd["f_esc"][main_d]
        fesc_df = F_ESC_CLOUD * ff["f_esc"][main_f]
        l_abs_scalar = ff["l_abs"][main_f]

        map_df = ff["map"][idx_f].astype(np.float32) * F_ESC_CLOUD
        mu_df = ff["mu"][idx_f].astype(np.float32) * F_ESC_CLOUD
        radial_avg_df = ff["radial_avg"][idx_f].astype(np.float32)
        bin_l_abs_df = ff["bin_l_abs"][idx_f].astype(np.float64)
        bin_ndot_df = ff["bin_Ndot"][idx_f].astype(np.float64)
        edges_ev = ff["bin_edges_eV"][:].astype(np.float64)
        star_metrics = star_age_metrics(fd, main_d)

    valid = (
        (mhalo > 0)
        & (mstar > 0)
        & np.isfinite(ndot)
        & (ndot > 0)
        & np.isfinite(fesc_df)
        & (fesc_df > 0)
        & np.isfinite(fesc_dtm)
    )
    common = common[valid]
    mhalo = mhalo[valid]
    mstar = mstar[valid]
    sfr = sfr[valid]
    ndot = ndot[valid]
    r200_ckpc_h = r200_ckpc_h[valid]
    r200_cm = r200_cm[valid]
    subhalo_id = subhalo_id[valid]
    fesc_df = np.clip(fesc_df[valid], 0.0, F_ESC_CLOUD)
    fesc_dtm = np.clip(fesc_dtm[valid], 0.0, F_ESC_CLOUD)
    l_abs_scalar = l_abs_scalar[valid]
    map_df = map_df[valid]
    mu_df = mu_df[valid]
    radial_avg_df = radial_avg_df[valid]
    bin_l_abs_df = bin_l_abs_df[valid]
    bin_ndot_df = bin_ndot_df[valid]
    star_metrics = {key: val[valid] for key, val in star_metrics.items()}

    log_mhalo = np.log10(mhalo)
    fesc_resid = running_mass_residual(log_mhalo, fesc_df)
    with np.errstate(divide="ignore", invalid="ignore"):
        dust_supp = 1.0 - fesc_dtm / fesc_df
    dust_supp = np.clip(dust_supp, -0.2, 1.0)

    bin_centers, bin_labs_r200, labs_hi, labs_all = bin_absorption_lengths(
        bin_l_abs_df, bin_ndot_df, edges_ev, r200_cm
    )
    radial_r50, radial_r80, radial_core, radial_profile = radial_metrics(radial_avg_df)
    group_metrics = read_groupcat_metrics(snap, common, subhalo_id, r200_ckpc_h)

    print(f"  z={z:.3f}; common massive haloes={common.size:,}", flush=True)
    return Row(
        snap=snap,
        z=z,
        gid=common,
        log_mhalo=log_mhalo,
        log_mstar=np.log10(mstar),
        log_sfr=np.log10(np.clip(sfr, 1.0e-8, None)),
        log_ndot=np.log10(ndot),
        fesc_df=fesc_df,
        fesc_dtm=fesc_dtm,
        nesc_dtm=ndot * fesc_dtm,
        dust_supp=dust_supp,
        fesc_resid_df=fesc_resid,
        a50_df=half_flux_area(map_df),
        gini_df=gini_rows(map_df),
        top10_df=top_fraction(map_df, 0.10),
        face_edge_df=face_edge_ratio(mu_df),
        labs_scalar_r200_df=ratio(l_abs_scalar, r200_cm),
        labs_hi_r200_df=labs_hi,
        labs_all_r200_df=labs_all,
        radial_r50_df=radial_r50,
        radial_r80_df=radial_r80,
        radial_core_frac_df=radial_core,
        radial_profile_df=radial_profile,
        bin_energy_centers_ev=bin_centers,
        bin_labs_r200_df=bin_labs_r200,
        rstar_half_r200=group_metrics["rstar_half_r200"],
        sfr_half_frac=group_metrics["sfr_half_frac"],
        jgas_star_angle_deg=group_metrics["jgas_star_angle_deg"],
        gas_frac_c200=group_metrics["gas_frac_c200"],
        star_frac_c200=group_metrics["star_frac_c200"],
        age50_int_myr=star_metrics["age50_int_myr"],
        age50_esc_myr=star_metrics["age50_esc_myr"],
        young10_int_frac=star_metrics["young10_int_frac"],
        young10_esc_frac=star_metrics["young10_esc_frac"],
    )


def save_rows(rows: list[Row]) -> None:
    payload: dict[str, np.ndarray] = {"snaps": np.array([row.snap for row in rows], dtype=np.int32)}
    for row in rows:
        prefix = f"snap{row.snap:03d}_"
        for key, value in row.__dict__.items():
            if key == "snap":
                payload[prefix + key] = np.array(value, dtype=np.int32)
            elif key == "z":
                payload[prefix + key] = np.array(value, dtype=np.float64)
            else:
                payload[prefix + key] = value
    np.savez_compressed(CACHE_PATH, **payload)
    print(f"[write] {CACHE_PATH}", flush=True)


def load_rows(rebuild: bool = False) -> list[Row]:
    if CACHE_PATH.exists() and not rebuild:
        data = np.load(CACHE_PATH)
        rows: list[Row] = []
        fields = [field for field in Row.__dataclass_fields__ if field not in {"snap", "z"}]
        for snap in data["snaps"]:
            snap = int(snap)
            prefix = f"snap{snap:03d}_"
            kwargs = {field: data[prefix + field] for field in fields}
            rows.append(Row(snap=snap, z=float(data[prefix + "z"]), **kwargs))
        print(f"[cache] {CACHE_PATH}", flush=True)
        return rows

    rows = [load_snapshot(snap) for snap in SNAPS]
    save_rows(rows)
    return rows


def spearman_like(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(m) < 8:
        return np.nan
    xr = np.argsort(np.argsort(x[m])).astype(np.float64)
    yr = np.argsort(np.argsort(y[m])).astype(np.float64)
    if np.std(xr) == 0 or np.std(yr) == 0:
        return np.nan
    return float(np.corrcoef(xr, yr)[0, 1])


def binned_median(x: np.ndarray, y: np.ndarray, edges: np.ndarray, min_count: int = 35):
    centers = 0.5 * (edges[:-1] + edges[1:])
    med = np.full(centers.size, np.nan)
    p16 = np.full(centers.size, np.nan)
    p84 = np.full(centers.size, np.nan)
    n = np.zeros(centers.size, dtype=int)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = (x >= lo) & (x < hi) & np.isfinite(y)
        n[i] = np.count_nonzero(m)
        if n[i] >= min_count:
            p16[i], med[i], p84[i] = np.nanpercentile(y[m], [16, 50, 84])
    return centers, p16, med, p84, n


def enclosed_contour_levels(hist: np.ndarray, fractions=(0.50, 0.80, 0.95)) -> np.ndarray:
    values = np.asarray(hist, dtype=float).ravel()
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        return np.array([])
    values = np.sort(values)[::-1]
    cdf = np.cumsum(values) / np.sum(values)
    levels = []
    for frac in fractions[::-1]:
        idx = np.searchsorted(cdf, frac, side="left")
        idx = min(idx, values.size - 1)
        levels.append(values[idx])
    return np.unique(np.asarray(levels))


def plot_metric_rank(rows: list[Row]) -> None:
    metric_specs = [
        ("a50_df", r"$A_{50}$"),
        ("gini_df", "Gini"),
        ("labs_hi_r200_df", r"$\ell_{\rm abs,HI}/R_{200}$"),
        ("labs_all_r200_df", r"$\ell_{\rm abs,all}/R_{200}$"),
        ("radial_r50_df", r"$R_{50}^{\rm rad}/R_{200}$"),
        ("radial_core_frac_df", r"$F(<0.3R_{200})$"),
        ("face_edge_df", "face/edge"),
        ("rstar_half_r200", r"$R_{1/2,*}/R_{200}$"),
        ("sfr_half_frac", r"SFR half-rad frac."),
        ("jgas_star_angle_deg", r"$\theta(J_{\rm gas},J_*)$"),
        ("young10_esc_frac", r"$f_{\rm esc}(<10{\rm Myr})$"),
    ]
    targets = [
        ("fesc_resid_df", r"$\Delta\log f_{\rm esc}^{\rm dustfree}$"),
        ("dust_supp", r"dust suppression"),
    ]

    fig, axes = plt.subplots(1, len(targets), figsize=(6.8, 4.7), sharey=True, constrained_layout=True)
    if len(targets) == 1:
        axes = [axes]
    for ax, (target, title) in zip(axes, targets):
        arr = np.full((len(metric_specs), len(rows)), np.nan)
        for i, (metric, _label) in enumerate(metric_specs):
            for j, row in enumerate(sorted(rows, key=lambda item: item.z, reverse=True)):
                arr[i, j] = spearman_like(getattr(row, metric), getattr(row, target))
        im = ax.imshow(arr, origin="upper", aspect="auto", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xticks(np.arange(len(rows)))
        ax.set_xticklabels([f"{row.z:.1f}" for row in sorted(rows, key=lambda item: item.z, reverse=True)])
        ax.set_xlabel("Redshift")
        ax.set_yticks(np.arange(len(metric_specs)))
        ax.set_yticklabels([label for _metric, label in metric_specs])
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                val = arr[i, j]
                txt = "-" if not np.isfinite(val) else f"{val:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.2, color="white" if np.isfinite(val) and abs(val) > 0.55 else "0.10")
        ax.tick_params(which="both", direction="in", top=True, right=True)
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label("rank correlation")
    savefig(fig, "prelim_metric_rank")


def plot_absorption_phase(rows: list[Row]) -> None:
    rows_use = sorted(rows, key=lambda item: item.z)
    x = np.concatenate([row.labs_hi_r200_df for row in rows_use])
    y = np.concatenate([row.a50_df for row in rows_use])
    val = np.concatenate([row.fesc_dtm for row in rows_use])
    weight = np.concatenate([row.nesc_dtm for row in rows_use])
    mass = np.concatenate([row.log_mhalo for row in rows_use])
    z = np.concatenate([np.full(row.gid.size, row.z) for row in rows_use])

    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(val) & (x > 0) & (val > 0)
    x = x[ok]
    y = y[ok]
    val = val[ok]
    weight = weight[ok]
    mass = mass[ok]
    z = z[ok]

    xlo, xhi = np.nanpercentile(x, [0.5, 99.5])
    ylo, yhi = np.nanpercentile(y, [0.5, 99.7])
    x_edges = np.linspace(max(0.02, xlo), min(0.75, xhi), 52)
    y_edges = np.linspace(max(0.25, ylo), min(0.505, yhi), 52)
    count = np.histogram2d(x, y, bins=[x_edges, y_edges])[0]
    esc = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=weight)[0]
    sum_val = np.histogram2d(x, y, bins=[x_edges, y_edges], weights=val)[0]
    mean_val = np.divide(sum_val, count, out=np.full_like(sum_val, np.nan), where=count >= 8)

    fig = plt.figure(figsize=(3.55, 3.55))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.06, 1.0], hspace=0.06)
    cax = fig.add_subplot(gs[0])
    ax = fig.add_subplot(gs[1])
    im = ax.pcolormesh(
        x_edges,
        y_edges,
        mean_val.T,
        cmap="cividis",
        norm=mcolors.Normalize(vmin=0.04, vmax=0.17),
        shading="auto",
        rasterized=True,
    )
    levels_count = enclosed_contour_levels(count)
    if levels_count.size:
        ax.contour(0.5 * (x_edges[:-1] + x_edges[1:]), 0.5 * (y_edges[:-1] + y_edges[1:]), count.T, levels=levels_count, colors="white", linewidths=0.7)
    levels_esc = enclosed_contour_levels(esc)
    if levels_esc.size:
        ax.contour(0.5 * (x_edges[:-1] + x_edges[1:]), 0.5 * (y_edges[:-1] + y_edges[1:]), esc.T, levels=levels_esc, colors="0.05", linestyles="--", linewidths=0.75)

    track_edges = np.linspace(x_edges[0], x_edges[-1], 13)
    for lo, hi, color, label in MASS_LINES:
        m = (mass >= lo) & (mass < hi)
        centers, _p16, med, _p84, _n = binned_median(x[m], y[m], track_edges, min_count=35)
        good = np.isfinite(med)
        if np.any(good):
            ax.plot(centers[good], med[good], color=color, lw=1.15, label=label)

    ax.text(0.05, 0.94, rf"${np.nanmin(z):.1f}\leq z\leq{np.nanmax(z):.1f}$", transform=ax.transAxes, ha="left", va="top")
    ax.text(0.05, 0.07, "white: halo density\nblack dashed: escaped photons", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.2, color="0.10")
    ax.set_xlabel(r"$\langle \ell_{\rm abs,HI}\rangle_{\dot N}/R_{200}$")
    ax.set_ylabel(r"$A_{50}^{\rm dustfree}$")
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.legend(loc="lower right", fontsize=5.9, handlelength=1.5, borderpad=0.15)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label(r"$f_{\rm esc}^{\rm DTM}$", labelpad=1.0)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(direction="in", labelsize=6.5, pad=1.0)
    savefig(fig, "prelim_absorption_channel_phase")


def plot_profiles(rows: list[Row]) -> None:
    chosen = [row for row in sorted(rows, key=lambda item: item.z) if row.snap in {57, 80, 121}]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(7.05, 2.0 * len(chosen)), sharex="col", constrained_layout=True)
    if len(chosen) == 1:
        axes = axes[None, :]
    r = np.linspace(0.0075, 1.4925, 100)

    for i, row in enumerate(chosen):
        high = row.fesc_resid_df >= np.nanpercentile(row.fesc_resid_df, 90)
        low = row.fesc_resid_df <= np.nanpercentile(row.fesc_resid_df, 10)
        colors = {"high": "#0072B2", "low": "#D55E00"}
        labels = {"high": "high fixed-M escape", "low": "low fixed-M escape"}

        ax = axes[i, 0]
        for name, mask, ls in [("high", high, "-"), ("low", low, "--")]:
            prof = row.radial_profile_df[mask]
            if prof.shape[0] < 5:
                continue
            p16, med, p84 = np.nanpercentile(prof, [16, 50, 84], axis=0)
            ax.fill_between(r, p16, p84, color=colors[name], alpha=0.11, lw=0)
            ax.plot(r, med, color=colors[name], ls=ls, lw=1.25, label=labels[name])
        ax.axhline(1.0, color="0.55", lw=0.65, ls=":")
        ax.set_ylabel(rf"$z={row.z:.1f}$" + "\n" + r"$I(R)/\langle I\rangle$")
        ax.set_yscale("log")
        ax.set_ylim(0.18, 7.0)
        if i == len(chosen) - 1:
            ax.set_xlabel(r"$R/R_{200}$")
        if i == 0:
            ax.legend(loc="upper right", fontsize=6.3)

        ax = axes[i, 1]
        centers = row.bin_energy_centers_ev
        for name, mask, ls in [("high", high, "-"), ("low", low, "--")]:
            labs = row.bin_labs_r200_df[mask]
            if labs.shape[0] < 5:
                continue
            p16, med, p84 = np.nanpercentile(labs, [16, 50, 84], axis=0)
            good = np.isfinite(med) & (med > 0)
            ax.fill_between(centers[good], p16[good], p84[good], color=colors[name], alpha=0.10, lw=0)
            ax.plot(centers[good], med[good], color=colors[name], ls=ls, lw=1.25)
        ax.axvspan(13.6, 24.59, color="0.88", zorder=0)
        ax.set_xscale("log")
        ax.set_ylabel(r"$\ell_{\rm abs}/R_{200}$")
        ax.set_ylim(0.0, 0.62)
        if i == len(chosen) - 1:
            ax.set_xlabel(r"$E$ [eV]")

    for ax in axes.ravel():
        ax.tick_params(which="both", direction="in", top=True, right=True)
    savefig(fig, "prelim_radial_energy_profiles")


def write_summary(rows: list[Row]) -> None:
    lines = [
        "Geometry exploration summary",
        "=" * 36,
        "Sample: common DTM+dustfree massive angular-map haloes.",
        "Residuals are relative to a running median in halo mass.",
        "",
        "snap z N rho(A50,resid) rho(labsHI,resid) rho(radialR50,resid) rho(faceEdge,resid) rho(Rhalf*,resid) rho(SFRhalf,resid)",
    ]
    for row in sorted(rows, key=lambda item: item.z):
        lines.append(
            f"{row.snap:03d} {row.z:5.2f} {len(row.gid):6,d} "
            f"{spearman_like(row.a50_df, row.fesc_resid_df):8.3f} "
            f"{spearman_like(row.labs_hi_r200_df, row.fesc_resid_df):8.3f} "
            f"{spearman_like(row.radial_r50_df, row.fesc_resid_df):8.3f} "
            f"{spearman_like(row.face_edge_df, row.fesc_resid_df):8.3f} "
            f"{spearman_like(row.rstar_half_r200, row.fesc_resid_df):8.3f} "
            f"{spearman_like(row.sfr_half_frac, row.fesc_resid_df):8.3f}"
        )
        high = row.fesc_resid_df >= np.nanpercentile(row.fesc_resid_df, 90)
        low = row.fesc_resid_df <= np.nanpercentile(row.fesc_resid_df, 10)
        lines.append(
            "    high/low medians: "
            f"A50 {np.nanmedian(row.a50_df[high]):.3f}/{np.nanmedian(row.a50_df[low]):.3f}; "
            f"labsHI {np.nanmedian(row.labs_hi_r200_df[high]):.3f}/{np.nanmedian(row.labs_hi_r200_df[low]):.3f}; "
            f"R50rad {np.nanmedian(row.radial_r50_df[high]):.3f}/{np.nanmedian(row.radial_r50_df[low]):.3f}; "
            f"Rhalf* {np.nanmedian(row.rstar_half_r200[high]):.3f}/{np.nanmedian(row.rstar_half_r200[low]):.3f}; "
            f"SFRhalf {np.nanmedian(row.sfr_half_frac[high]):.3f}/{np.nanmedian(row.sfr_half_frac[low]):.3f}"
        )
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[write] {SUMMARY_PATH}", flush=True)


def main() -> None:
    setup_style()
    rows = load_rows(rebuild=False)
    plot_metric_rank(rows)
    plot_absorption_phase(rows)
    plot_profiles(rows)
    write_summary(rows)


if __name__ == "__main__":
    main()
