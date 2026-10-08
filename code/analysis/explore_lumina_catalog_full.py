#!/usr/bin/env python3
"""
Full streaming audit of the Lumina LyC catalogs.

The catalogs are large enough that the useful unit of work is a resumable
snapshot/variant checkpoint.  This script therefore writes compact NPZ/CSV
products under figures/catalog_audit_full and builds plots/reports from those
products.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py

try:
    import hdf5plugin  # noqa: F401
except Exception:
    pass

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm


ROOT = Path(__file__).resolve().parents[2]
CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
OUT_DIR = ROOT / "figures" / "catalog_audit_full"

F_ESC_CLOUD = 0.18
CHUNK = 1_000_000
STAR_CHUNK = 4_000_000
MAP_CHUNK = 4096
MAX_SAMPLE = 120_000

MASS_EDGES = np.arange(6.5, 13.85, 0.05)
MASS_CENTERS = 0.5 * (MASS_EDGES[:-1] + MASS_EDGES[1:])
MSTAR_EDGES = np.arange(2.0, 12.4, 0.05)
SFR_EDGES = np.arange(-6.0, 4.55, 0.05)
SSFR_EDGES = np.arange(-14.5, -6.0, 0.05)
NDOT_EDGES = np.arange(44.0, 58.55, 0.05)
FESC_EDGES = np.linspace(0.0, 0.205, 206)
FESC_RAW_EDGES = np.linspace(0.0, 1.05, 211)
ABS_EDGES = np.linspace(0.0, 1.05, 211)
RATIO_EDGES = np.linspace(0.0, 1.35, 271)
AGE_EDGES = np.r_[np.linspace(0.0, 30.0, 151), np.linspace(31.0, 300.0, 270)]
ANGULAR_EDGES = {
    "mean": np.linspace(0.0, 0.205, 206),
    "cv": np.linspace(0.0, 1.5, 151),
    "a50": np.linspace(0.0, 1.0, 201),
    "gini": np.linspace(0.0, 1.0, 201),
    "fcov_tau1": np.linspace(0.0, 1.0, 201),
}
ENERGY_LABELS = [
    "13.6-24.6eV",
    "24.6-54.4eV",
    ">54.4eV",
]


@dataclass(frozen=True)
class CatalogFile:
    snap: int
    variant: str
    path: Path
    z: float
    h: float
    n_halo: int
    size_gb: float


class OnlineSummary:
    def __init__(self, max_sample: int = MAX_SAMPLE, seed: int = 12345):
        self.max_sample = max_sample
        self.rng = np.random.default_rng(seed)
        self.n_total = 0
        self.n_finite = 0
        self.n_nan_or_inf = 0
        self.n_zero = 0
        self.n_pos = 0
        self.n_neg = 0
        self.vmin = np.inf
        self.vmax = -np.inf
        self.sum = 0.0
        self.sumsq = 0.0
        self.samples: list[np.ndarray] = []

    def update(self, arr: np.ndarray) -> None:
        vals = np.asarray(arr)
        self.n_total += int(vals.size)
        if vals.size == 0:
            return
        if np.issubdtype(vals.dtype, np.number):
            flat = vals.reshape(-1)
            if np.issubdtype(flat.dtype, np.floating):
                finite = np.isfinite(flat)
                good = flat[finite].astype(np.float64, copy=False)
            else:
                good = flat.astype(np.float64, copy=False)
                finite = np.ones(flat.size, dtype=bool)
            self.n_finite += int(good.size)
            self.n_nan_or_inf += int(flat.size - good.size)
            if good.size == 0:
                return
            self.n_zero += int(np.count_nonzero(good == 0.0))
            self.n_pos += int(np.count_nonzero(good > 0.0))
            self.n_neg += int(np.count_nonzero(good < 0.0))
            self.vmin = min(self.vmin, float(np.min(good)))
            self.vmax = max(self.vmax, float(np.max(good)))
            self.sum += float(np.sum(good, dtype=np.float64))
            self.sumsq += float(np.sum(good * good, dtype=np.float64))
            self._sample(good)

    def _sample(self, vals: np.ndarray) -> None:
        if self.max_sample <= 0 or vals.size == 0:
            return
        current = sum(x.size for x in self.samples)
        if current < self.max_sample:
            take = min(vals.size, self.max_sample - current)
            if take == vals.size:
                self.samples.append(np.asarray(vals, dtype=np.float64))
            else:
                idx = self.rng.choice(vals.size, size=take, replace=False)
                self.samples.append(np.asarray(vals[idx], dtype=np.float64))
            current += take
        if current >= self.max_sample and self.rng.random() < 0.08:
            sample = self.sample_array()
            if sample.size > self.max_sample:
                idx = self.rng.choice(sample.size, size=self.max_sample, replace=False)
                self.samples = [sample[idx]]

    def sample_array(self) -> np.ndarray:
        if not self.samples:
            return np.empty(0, dtype=np.float64)
        sample = np.concatenate(self.samples)
        if sample.size > self.max_sample:
            idx = self.rng.choice(sample.size, size=self.max_sample, replace=False)
            sample = sample[idx]
        return sample

    def as_dict(self) -> dict[str, Any]:
        mean = self.sum / self.n_finite if self.n_finite else np.nan
        var = self.sumsq / self.n_finite - mean * mean if self.n_finite else np.nan
        std = math.sqrt(max(var, 0.0)) if np.isfinite(var) else np.nan
        sample = self.sample_array()
        qs = np.full(9, np.nan)
        log_qs = np.full(9, np.nan)
        if sample.size:
            qs = np.nanquantile(sample, [0.001, 0.01, 0.05, 0.16, 0.5, 0.84, 0.95, 0.99, 0.999])
            pos = sample[sample > 0.0]
            if pos.size:
                log_qs = np.nanquantile(np.log10(pos), [0.001, 0.01, 0.05, 0.16, 0.5, 0.84, 0.95, 0.99, 0.999])
        return {
            "n_total": self.n_total,
            "n_finite": self.n_finite,
            "n_nan_or_inf": self.n_nan_or_inf,
            "n_zero": self.n_zero,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "min": self.vmin if self.n_finite else np.nan,
            "max": self.vmax if self.n_finite else np.nan,
            "mean": mean,
            "std": std,
            "sample_n": int(sample.size),
            "q001": qs[0],
            "q01": qs[1],
            "q05": qs[2],
            "q16": qs[3],
            "q50": qs[4],
            "q84": qs[5],
            "q95": qs[6],
            "q99": qs[7],
            "q999": qs[8],
            "log10_pos_q001": log_qs[0],
            "log10_pos_q01": log_qs[1],
            "log10_pos_q05": log_qs[2],
            "log10_pos_q16": log_qs[3],
            "log10_pos_q50": log_qs[4],
            "log10_pos_q84": log_qs[5],
            "log10_pos_q95": log_qs[6],
            "log10_pos_q99": log_qs[7],
            "log10_pos_q999": log_qs[8],
        }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.linewidth": 0.85,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "legend.frameon": False,
            "savefig.dpi": 220,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_dirs() -> None:
    for sub in [
        OUT_DIR,
        OUT_DIR / "dataset_summary",
        OUT_DIR / "science",
        OUT_DIR / "paired_dust",
        OUT_DIR / "stars",
        OUT_DIR / "maps",
        OUT_DIR / "figures",
        OUT_DIR / "tables",
    ]:
        sub.mkdir(parents=True, exist_ok=True)


def parse_catalog_name(path: Path) -> tuple[int, str] | None:
    match = re.match(r"ion_(\d{3})_(dtm|dustfree)\.hdf5$", path.name)
    if not match:
        return None
    return int(match.group(1)), match.group(2)


def discover_catalogs() -> list[CatalogFile]:
    rows: list[CatalogFile] = []
    for path in sorted(CATALOG_DIR.glob("ion_*_*.hdf5")):
        parsed = parse_catalog_name(path)
        if parsed is None:
            continue
        snap, variant = parsed
        with h5py.File(path, "r") as handle:
            z = float(handle.attrs["Redshift"])
            h = float(handle.attrs["HubbleParam"])
            n_halo = int(handle["gid"].shape[0]) if "gid" in handle else -1
        rows.append(CatalogFile(snap, variant, path, z, h, n_halo, path.stat().st_size / 1024**3))
    return rows


def write_inventory(catalogs: list[CatalogFile], force: bool = False) -> None:
    out_csv = OUT_DIR / "tables" / "catalog_inventory.csv"
    out_json = OUT_DIR / "tables" / "dataset_inventory.json"
    if out_csv.exists() and out_json.exists() and not force:
        print("[inventory] exists, skipping", flush=True)
        return
    rows = []
    ds_rows = []
    for cat in catalogs:
        with h5py.File(cat.path, "r") as handle:
            names: list[tuple[str, tuple[int, ...], str]] = []

            def visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    names.append((name, tuple(int(x) for x in obj.shape), str(obj.dtype)))

            handle.visititems(visit)
            rows.append(
                {
                    "snap": cat.snap,
                    "variant": cat.variant,
                    "file": cat.path.name,
                    "z": cat.z,
                    "h": cat.h,
                    "n_halo": cat.n_halo,
                    "size_gb": cat.size_gb,
                    "n_datasets": len(names),
                }
            )
            for name, shape, dtype in names:
                ds_rows.append(
                    {
                        "snap": cat.snap,
                        "variant": cat.variant,
                        "file": cat.path.name,
                        "dataset": name,
                        "shape": list(shape),
                        "dtype": dtype,
                    }
                )
    write_csv(out_csv, rows)
    out_json.write_text(json.dumps(ds_rows, indent=2), encoding="utf-8")
    print(f"[inventory] wrote {out_csv} and {out_json}", flush=True)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    seen = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def dataset_kind(name: str, shape: tuple[int, ...], n_halo: int) -> str:
    if name == "gid" or name == "subhalo_id":
        return "halo_id"
    if len(shape) == 1 and shape[0] == n_halo:
        return "halo_scalar"
    if name.startswith("stars/"):
        return "star"
    if name.startswith("outside_only/"):
        return "outside_only"
    if name in {"map", "mu", "mu2", "radial_avg"} or name.startswith("bin_"):
        return "map_or_spectral"
    if name.startswith("dust/"):
        return "dust_curve"
    return "other"


def iter_dataset_chunks(ds: h5py.Dataset, chunk: int = CHUNK):
    shape = ds.shape
    if not shape:
        yield ds[()]
        return
    n = int(shape[0])
    step = chunk
    if len(shape) >= 2 and shape[1] >= 100:
        step = max(1, min(MAP_CHUNK, chunk))
    for start in range(0, n, step):
        stop = min(start + step, n)
        yield ds[start:stop]


def summarize_one_dataset(
    handle: h5py.File,
    name: str,
    seed: int,
    n_halo: int,
    max_sample: int = MAX_SAMPLE,
) -> dict[str, Any]:
    ds = handle[name]
    row: dict[str, Any] = {
        "dataset": name,
        "shape": "x".join(str(x) for x in ds.shape),
        "dtype": str(ds.dtype),
        "kind": dataset_kind(name, tuple(int(x) for x in ds.shape), n_halo),
    }
    if ds.dtype.kind in "USO":
        counter: Counter[str] = Counter()
        n_total = 0
        for chunk in iter_dataset_chunks(ds):
            flat = np.asarray(chunk).reshape(-1)
            n_total += int(flat.size)
            for value in flat:
                if isinstance(value, bytes):
                    key = value.decode("utf-8", errors="replace")
                else:
                    key = str(value)
                counter[key] += 1
        row.update(
            {
                "n_total": n_total,
                "n_unique": len(counter),
                "top_values": json.dumps(counter.most_common(12), ensure_ascii=False),
            }
        )
        return row

    if not np.issubdtype(ds.dtype, np.number):
        row["note"] = "non-numeric skipped"
        return row

    summary = OnlineSummary(max_sample=max_sample, seed=seed)
    for chunk in iter_dataset_chunks(ds):
        summary.update(np.asarray(chunk))
    row.update(summary.as_dict())
    return row


def build_dataset_summaries(catalogs: list[CatalogFile], force: bool = False) -> None:
    for cat in catalogs:
        out = OUT_DIR / "dataset_summary" / f"{cat.path.stem}.csv"
        if out.exists() and not force:
            print(f"[dataset] {cat.path.name} exists", flush=True)
            continue
        print(f"[dataset] {cat.path.name}", flush=True)
        rows: list[dict[str, Any]] = []
        with h5py.File(cat.path, "r", rdcc_nbytes=192 * 1024 * 1024) as handle:
            names: list[str] = []

            def visit(name: str, obj: Any) -> None:
                if isinstance(obj, h5py.Dataset):
                    names.append(name)

            handle.visititems(visit)
            for i, name in enumerate(names):
                t0 = time.time()
                try:
                    row = summarize_one_dataset(handle, name, seed=cat.snap * 1000 + i, n_halo=cat.n_halo)
                except Exception as exc:
                    row = {
                        "dataset": name,
                        "shape": "x".join(str(x) for x in handle[name].shape),
                        "dtype": str(handle[name].dtype),
                        "kind": dataset_kind(name, tuple(int(x) for x in handle[name].shape), cat.n_halo),
                        "error": repr(exc),
                    }
                row.update({"snap": cat.snap, "variant": cat.variant, "file": cat.path.name, "seconds": time.time() - t0})
                rows.append(row)
        write_csv(out, rows)
        print(f"[dataset] wrote {out}", flush=True)
    combine_dataset_summaries()


def combine_dataset_summaries() -> None:
    rows: list[dict[str, Any]] = []
    for path in sorted((OUT_DIR / "dataset_summary").glob("ion_*.csv")):
        with path.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            rows.extend(dict(row) for row in reader)
    if rows:
        write_csv(OUT_DIR / "tables" / "dataset_summary_all.csv", rows)


def safe_log10(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=np.float64)
    good = np.isfinite(values) & (values > 0.0)
    out[good] = np.log10(values[good])
    return out


def add_hist(payload: dict[str, np.ndarray], name: str, values: np.ndarray, edges: np.ndarray, weights: np.ndarray | None = None) -> None:
    if name not in payload:
        payload[name] = np.zeros(edges.size - 1, dtype=np.float64)
    valid = np.isfinite(values)
    if weights is not None:
        valid &= np.isfinite(weights)
        w = weights[valid]
    else:
        w = None
    if np.any(valid):
        payload[name] += np.histogram(values[valid], bins=edges, weights=w)[0]


def add_hist2d(
    payload: dict[str, np.ndarray],
    name: str,
    x: np.ndarray,
    y: np.ndarray,
    xedges: np.ndarray,
    yedges: np.ndarray,
    weights: np.ndarray | None = None,
) -> None:
    if name not in payload:
        payload[name] = np.zeros((xedges.size - 1, yedges.size - 1), dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    if weights is not None:
        valid &= np.isfinite(weights)
        w = weights[valid]
    else:
        w = None
    if np.any(valid):
        payload[name] += np.histogram2d(x[valid], y[valid], bins=[xedges, yedges], weights=w)[0]


def summarize_weighted_bins(values: np.ndarray, weights: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weight_sum = np.histogram(values[np.isfinite(values) & np.isfinite(weights)], bins=edges, weights=weights[np.isfinite(values) & np.isfinite(weights)])[0]
    count = np.histogram(values[np.isfinite(values)], bins=edges)[0]
    return weight_sum.astype(np.float64), count.astype(np.float64)


def process_scalar_science(cat: CatalogFile, force: bool = False) -> None:
    out = OUT_DIR / "science" / f"scalar_{cat.snap:03d}_{cat.variant}.npz"
    top_out = OUT_DIR / "tables" / f"top_halos_{cat.snap:03d}_{cat.variant}.csv"
    if out.exists() and top_out.exists() and not force:
        print(f"[science] snap{cat.snap:03d} {cat.variant} exists", flush=True)
        return

    print(f"[science] snap{cat.snap:03d} {cat.variant} z={cat.z:.3f}", flush=True)
    payload: dict[str, Any] = {
        "snap": np.asarray(cat.snap, dtype=np.int32),
        "z": np.asarray(cat.z, dtype=np.float64),
        "h": np.asarray(cat.h, dtype=np.float64),
        "n_halo": np.asarray(cat.n_halo, dtype=np.int64),
        "mass_edges": MASS_EDGES,
        "mstar_edges": MSTAR_EDGES,
        "sfr_edges": SFR_EDGES,
        "ssfr_edges": SSFR_EDGES,
        "ndot_edges": NDOT_EDGES,
        "fesc_edges": FESC_EDGES,
        "fesc_raw_edges": FESC_RAW_EDGES,
        "abs_edges": ABS_EDGES,
    }
    scalar_totals: dict[str, float] = Counter()
    top_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(cat.snap * 11 + (1 if cat.variant == "dustfree" else 0))
    sample_rows: list[np.ndarray] = []
    sample_target = 160_000
    sample_rate = min(1.0, sample_target / max(cat.n_halo, 1))

    with h5py.File(cat.path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        fields = ["gid", "M_200", "M_stars", "M_gas", "R_200", "SFR_200", "Ndot_int", "f_esc", "f_abs", "f_HI", "f_HeI", "f_HeII"]
        missing = [x for x in fields if x not in handle]
        if missing:
            raise RuntimeError(f"{cat.path.name} missing required scalar fields: {missing}")
        mass_unit = 1.0e10 / cat.h
        for start in range(0, cat.n_halo, CHUNK):
            stop = min(start + CHUNK, cat.n_halo)
            slc = slice(start, stop)
            gid = np.asarray(handle["gid"][slc], dtype=np.int64)
            mhalo = np.asarray(handle["M_200"][slc], dtype=np.float64) * mass_unit
            mstar = np.asarray(handle["M_stars"][slc], dtype=np.float64) * mass_unit
            mgas = np.asarray(handle["M_gas"][slc], dtype=np.float64) * mass_unit
            r200 = np.asarray(handle["R_200"][slc], dtype=np.float64) / cat.h / (1.0 + cat.z)
            sfr = np.asarray(handle["SFR_200"][slc], dtype=np.float64)
            ndot = np.asarray(handle["Ndot_int"][slc], dtype=np.float64)
            fesc_raw = np.asarray(handle["f_esc"][slc], dtype=np.float64)
            fesc = F_ESC_CLOUD * np.clip(fesc_raw, 0.0, 1.0)
            fabs = np.asarray(handle["f_abs"][slc], dtype=np.float64)
            fhi = np.asarray(handle["f_HI"][slc], dtype=np.float64)
            fhe1 = np.asarray(handle["f_HeI"][slc], dtype=np.float64)
            fhe2 = np.asarray(handle["f_HeII"][slc], dtype=np.float64)

            ndot_esc = ndot * fesc
            logm = safe_log10(mhalo)
            logmstar = safe_log10(mstar)
            logsfr = safe_log10(sfr)
            logndot = safe_log10(ndot)
            ssfr = np.divide(sfr, mstar, out=np.full_like(sfr, np.nan), where=mstar > 0.0)
            logssfr = safe_log10(ssfr)
            gas_frac = np.divide(mgas, mhalo, out=np.full_like(mgas, np.nan), where=mhalo > 0.0)
            star_frac = np.divide(mstar, mhalo, out=np.full_like(mstar, np.nan), where=mhalo > 0.0)
            sigma_sfr_r200 = np.divide(sfr, np.pi * r200**2, out=np.full_like(sfr, np.nan), where=r200 > 0.0)
            logsigma = safe_log10(sigma_sfr_r200)

            valid_phot = np.isfinite(ndot) & (ndot > 0.0)
            scalar_totals["n_valid_photon"] += int(np.count_nonzero(valid_phot))
            scalar_totals["ndot_int"] += float(np.nansum(ndot[valid_phot]))
            scalar_totals["ndot_esc"] += float(np.nansum(ndot_esc[valid_phot]))
            scalar_totals["ndot_abs"] += float(np.nansum(ndot[valid_phot] * np.clip(fabs[valid_phot], 0.0, None)))
            scalar_totals["sfr"] += float(np.nansum(sfr[np.isfinite(sfr) & (sfr > 0.0)]))
            scalar_totals["mhalo"] += float(np.nansum(mhalo[np.isfinite(mhalo) & (mhalo > 0.0)]))
            scalar_totals["mstar"] += float(np.nansum(mstar[np.isfinite(mstar) & (mstar > 0.0)]))
            scalar_totals["mgas"] += float(np.nansum(mgas[np.isfinite(mgas) & (mgas > 0.0)]))
            scalar_totals["n_sfr_pos"] += int(np.count_nonzero(np.isfinite(sfr) & (sfr > 0.0)))
            scalar_totals["n_mstar_pos"] += int(np.count_nonzero(np.isfinite(mstar) & (mstar > 0.0)))

            for name, values, edges in [
                ("hist_log_mhalo_count", logm, MASS_EDGES),
                ("hist_log_mstar_count", logmstar, MSTAR_EDGES),
                ("hist_log_sfr_count", logsfr, SFR_EDGES),
                ("hist_log_ssfr_count", logssfr, SSFR_EDGES),
                ("hist_log_ndot_count", logndot, NDOT_EDGES),
                ("hist_fesc_count", fesc, FESC_EDGES),
                ("hist_fesc_raw_count", fesc_raw, FESC_RAW_EDGES),
                ("hist_fabs_count", fabs, ABS_EDGES),
                ("hist_fhi_count", fhi, ABS_EDGES),
                ("hist_fhe1_count", fhe1, ABS_EDGES),
                ("hist_fhe2_count", fhe2, ABS_EDGES),
                ("hist_log_sigma_sfr_r200_count", logsigma, SFR_EDGES),
            ]:
                add_hist(payload, name, values, edges)

            for name, values, edges in [
                ("hist_log_mhalo_ndot_int", logm, MASS_EDGES),
                ("hist_log_mstar_ndot_int", logmstar, MSTAR_EDGES),
                ("hist_log_sfr_ndot_int", logsfr, SFR_EDGES),
                ("hist_log_ssfr_ndot_int", logssfr, SSFR_EDGES),
                ("hist_fesc_ndot_int", fesc, FESC_EDGES),
                ("hist_fabs_ndot_int", fabs, ABS_EDGES),
            ]:
                add_hist(payload, name, values, edges, weights=ndot)
            for name, values, edges in [
                ("hist_log_mhalo_ndot_esc", logm, MASS_EDGES),
                ("hist_log_mstar_ndot_esc", logmstar, MSTAR_EDGES),
                ("hist_log_sfr_ndot_esc", logsfr, SFR_EDGES),
                ("hist_log_ssfr_ndot_esc", logssfr, SSFR_EDGES),
                ("hist_fesc_ndot_esc", fesc, FESC_EDGES),
                ("hist_fabs_ndot_esc", fabs, ABS_EDGES),
            ]:
                add_hist(payload, name, values, edges, weights=ndot_esc)

            add_hist2d(payload, "hist2_mhalo_fesc_count", logm, fesc, MASS_EDGES, FESC_EDGES)
            add_hist2d(payload, "hist2_mhalo_fesc_ndot_int", logm, fesc, MASS_EDGES, FESC_EDGES, weights=ndot)
            add_hist2d(payload, "hist2_mhalo_fesc_ndot_esc", logm, fesc, MASS_EDGES, FESC_EDGES, weights=ndot_esc)
            add_hist2d(payload, "hist2_mstar_fesc_count", logmstar, fesc, MSTAR_EDGES, FESC_EDGES)
            add_hist2d(payload, "hist2_sfr_fesc_count", logsfr, fesc, SFR_EDGES, FESC_EDGES)
            add_hist2d(payload, "hist2_ndot_fesc_count", logndot, fesc, NDOT_EDGES, FESC_EDGES)
            add_hist2d(payload, "hist2_mhalo_fabs_ndot_int", logm, fabs, MASS_EDGES, ABS_EDGES, weights=ndot)
            add_hist2d(payload, "hist2_mhalo_fhi_ndot_int", logm, fhi, MASS_EDGES, ABS_EDGES, weights=ndot)
            add_hist2d(payload, "hist2_mhalo_gasfrac_count", logm, safe_log10(gas_frac), MASS_EDGES, np.arange(-7.0, 0.6, 0.05))
            add_hist2d(payload, "hist2_mhalo_starfrac_count", logm, safe_log10(star_frac), MASS_EDGES, np.arange(-9.0, -0.5, 0.05))
            payload.setdefault("gasfrac_edges", np.arange(-7.0, 0.6, 0.05))
            payload.setdefault("starfrac_edges", np.arange(-9.0, -0.5, 0.05))

            if "Ndot_esc_corr" in handle:
                ndot_esc_corr = np.asarray(handle["Ndot_esc_corr"][slc], dtype=np.float64)
                corr_ratio = np.divide(ndot_esc_corr, ndot_esc, out=np.full_like(ndot_esc, np.nan), where=ndot_esc > 0.0)
                add_hist(payload, "hist_corr_to_raw_esc_ratio", corr_ratio, np.linspace(0.0, 5.0, 251), weights=ndot_esc)
                payload.setdefault("corr_ratio_edges", np.linspace(0.0, 5.0, 251))

            # Deterministic random sample for later correlations and outlier tables.
            choose = rng.random(stop - start) < sample_rate
            if np.any(choose):
                sample_rows.append(
                    np.column_stack(
                        [
                            gid[choose],
                            logm[choose],
                            logmstar[choose],
                            logsfr[choose],
                            logssfr[choose],
                            logndot[choose],
                            fesc[choose],
                            fabs[choose],
                            fhi[choose],
                            fhe1[choose],
                            fhe2[choose],
                            safe_log10(gas_frac[choose]),
                            safe_log10(star_frac[choose]),
                            logsigma[choose],
                            safe_log10(ndot_esc[choose]),
                        ]
                    )
                )

            rank_metric = np.where(np.isfinite(ndot_esc), ndot_esc, -np.inf)
            if rank_metric.size:
                k = min(20, rank_metric.size)
                idx = np.argpartition(rank_metric, -k)[-k:]
                for j in idx:
                    if not np.isfinite(rank_metric[j]) or rank_metric[j] <= 0:
                        continue
                    top_rows.append(
                        {
                            "snap": cat.snap,
                            "variant": cat.variant,
                            "z": cat.z,
                            "gid": int(gid[j]),
                            "log_mhalo": float(logm[j]),
                            "log_mstar": float(logmstar[j]),
                            "log_sfr": float(logsfr[j]),
                            "log_ndot_int": float(logndot[j]),
                            "fesc_cloud": float(fesc[j]),
                            "fesc_raw": float(fesc_raw[j]),
                            "f_abs": float(fabs[j]),
                            "f_HI": float(fhi[j]),
                            "log_ndot_esc": float(np.log10(rank_metric[j])),
                        }
                    )

    sample = np.concatenate(sample_rows, axis=0) if sample_rows else np.empty((0, 15), dtype=np.float64)
    if sample.shape[0] > sample_target:
        rng = np.random.default_rng(cat.snap * 101)
        keep = rng.choice(sample.shape[0], sample_target, replace=False)
        sample = sample[keep]
    payload["sample_columns"] = np.asarray(
        [
            "gid",
            "log_mhalo",
            "log_mstar",
            "log_sfr",
            "log_ssfr",
            "log_ndot_int",
            "fesc_cloud",
            "f_abs",
            "f_HI",
            "f_HeI",
            "f_HeII",
            "log_gas_frac",
            "log_star_frac",
            "log_sigma_sfr_r200",
            "log_ndot_esc",
        ]
    )
    payload["sample"] = sample
    for key, value in scalar_totals.items():
        payload[f"total_{key}"] = np.asarray(value, dtype=np.float64)
    np.savez_compressed(out, **payload)

    top_rows = sorted(top_rows, key=lambda r: r["log_ndot_esc"], reverse=True)[:100]
    write_csv(top_out, top_rows)
    print(f"[science] wrote {out}", flush=True)


def process_all_scalar_science(catalogs: list[CatalogFile], force: bool = False) -> None:
    for cat in catalogs:
        process_scalar_science(cat, force=force)


def align_mode(dtm: h5py.File, dustfree: h5py.File) -> str:
    n_d = int(dtm["gid"].shape[0])
    n_f = int(dustfree["gid"].shape[0])
    if n_d == n_f:
        sample_idx = np.unique(np.linspace(0, n_d - 1, min(1000, n_d), dtype=np.int64))
        if np.array_equal(dtm["gid"][sample_idx], dustfree["gid"][sample_idx]):
            return "same_order"
    return "searchsorted"


def process_paired_dust(snap: int, force: bool = False) -> None:
    out = OUT_DIR / "paired_dust" / f"dust_pair_{snap:03d}.npz"
    if out.exists() and not force:
        print(f"[dust] snap{snap:03d} exists", flush=True)
        return
    dtm_path = CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"
    df_path = CATALOG_DIR / f"ion_{snap:03d}_dustfree.hdf5"
    if not dtm_path.exists() or not df_path.exists():
        return
    print(f"[dust] snap{snap:03d}", flush=True)
    payload: dict[str, Any] = {
        "snap": np.asarray(snap, dtype=np.int32),
        "mass_edges": MASS_EDGES,
        "sfr_edges": SFR_EDGES,
        "fesc_edges": FESC_EDGES,
        "ratio_edges": RATIO_EDGES,
    }
    totals: Counter[str] = Counter()
    with h5py.File(dtm_path, "r", rdcc_nbytes=256 * 1024 * 1024) as fd, h5py.File(
        df_path, "r", rdcc_nbytes=256 * 1024 * 1024
    ) as ff:
        z = float(fd.attrs["Redshift"])
        h = float(fd.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        n_d = int(fd["gid"].shape[0])
        mode = align_mode(fd, ff)
        payload["z"] = np.asarray(z, dtype=np.float64)
        payload["h"] = np.asarray(h, dtype=np.float64)
        payload["align_mode"] = np.asarray(mode)
        if mode == "searchsorted":
            gid_f = np.asarray(ff["gid"][:], dtype=np.int64)
            sorter = None
            if not np.all(gid_f[:-1] <= gid_f[1:]):
                sorter = np.argsort(gid_f)
                sorted_gid_f = gid_f[sorter]
            else:
                sorted_gid_f = gid_f
        else:
            gid_f = None
            sorter = None
            sorted_gid_f = None

        for start in range(0, n_d, CHUNK):
            stop = min(start + CHUNK, n_d)
            slc = slice(start, stop)
            gid = np.asarray(fd["gid"][slc], dtype=np.int64)
            mhalo = np.asarray(fd["M_200"][slc], dtype=np.float64) * mass_unit
            sfr = np.asarray(fd["SFR_200"][slc], dtype=np.float64)
            ndot = np.asarray(fd["Ndot_int"][slc], dtype=np.float64)
            f_dtm = F_ESC_CLOUD * np.clip(np.asarray(fd["f_esc"][slc], dtype=np.float64), 0.0, 1.0)
            f_abs = np.asarray(fd["f_abs"][slc], dtype=np.float64)
            if mode == "same_order":
                f_df = F_ESC_CLOUD * np.clip(np.asarray(ff["f_esc"][slc], dtype=np.float64), 0.0, 1.0)
                matched = np.ones(f_dtm.shape, dtype=bool)
            else:
                assert sorted_gid_f is not None and gid_f is not None
                loc = np.searchsorted(sorted_gid_f, gid)
                matched = (loc < sorted_gid_f.size) & (sorted_gid_f[loc] == gid)
                rows = loc.copy()
                if sorter is not None:
                    rows[matched] = sorter[rows[matched]]
                f_df = np.full_like(f_dtm, np.nan)
                if np.any(matched):
                    f_df[matched] = F_ESC_CLOUD * np.clip(np.asarray(ff["f_esc"][rows[matched]], dtype=np.float64), 0.0, 1.0)

            esc_dtm = ndot * f_dtm
            esc_df = ndot * f_df
            ratio = np.divide(f_dtm, f_df, out=np.full_like(f_dtm, np.nan), where=f_df > 0.0)
            dust_loss = np.clip(esc_df - esc_dtm, 0.0, None)
            logm = safe_log10(mhalo)
            logsfr = safe_log10(sfr)
            valid = matched & np.isfinite(ndot) & (ndot > 0.0) & np.isfinite(f_dtm) & np.isfinite(f_df)
            totals["n_dtm"] += int(gid.size)
            totals["n_matched"] += int(np.count_nonzero(valid))
            totals["ndot_int"] += float(np.nansum(ndot[valid]))
            totals["esc_dtm"] += float(np.nansum(esc_dtm[valid]))
            totals["esc_df"] += float(np.nansum(esc_df[valid]))
            totals["dust_loss"] += float(np.nansum(dust_loss[valid]))
            totals["f_abs_weighted_sum"] += float(np.nansum(ndot[valid] * f_abs[valid]))

            add_hist(payload, "hist_ratio_count", ratio[valid], RATIO_EDGES)
            add_hist(payload, "hist_ratio_ndot_int", ratio[valid], RATIO_EDGES, weights=ndot[valid])
            add_hist(payload, "hist_ratio_esc_df", ratio[valid], RATIO_EDGES, weights=esc_df[valid])
            add_hist(payload, "hist_log_mhalo_dust_loss", logm[valid], MASS_EDGES, weights=dust_loss[valid])
            add_hist(payload, "hist_log_mhalo_esc_dtm", logm[valid], MASS_EDGES, weights=esc_dtm[valid])
            add_hist(payload, "hist_log_mhalo_esc_df", logm[valid], MASS_EDGES, weights=esc_df[valid])
            add_hist(payload, "hist_log_sfr_dust_loss", logsfr[valid], SFR_EDGES, weights=dust_loss[valid])
            add_hist(payload, "hist_fesc_df_dust_loss", f_df[valid], FESC_EDGES, weights=dust_loss[valid])
            add_hist2d(payload, "hist2_mhalo_fescdf_dust_loss", logm[valid], f_df[valid], MASS_EDGES, FESC_EDGES, weights=dust_loss[valid])
            add_hist2d(payload, "hist2_mhalo_ratio_count", logm[valid], ratio[valid], MASS_EDGES, RATIO_EDGES)
            add_hist2d(payload, "hist2_mhalo_ratio_esc_df", logm[valid], ratio[valid], MASS_EDGES, RATIO_EDGES, weights=esc_df[valid])

    for key, value in totals.items():
        payload[f"total_{key}"] = np.asarray(value, dtype=np.float64)
    np.savez_compressed(out, **payload)
    print(f"[dust] wrote {out}", flush=True)


def process_all_paired_dust(snaps: list[int], force: bool = False) -> None:
    for snap in snaps:
        process_paired_dust(snap, force=force)


def process_star_file(cat: CatalogFile, force: bool = False) -> None:
    out = OUT_DIR / "stars" / f"stars_{cat.snap:03d}_{cat.variant}.npz"
    if out.exists() and not force:
        print(f"[stars] snap{cat.snap:03d} {cat.variant} exists", flush=True)
        return
    print(f"[stars] snap{cat.snap:03d} {cat.variant}", flush=True)
    payload: dict[str, Any] = {
        "snap": np.asarray(cat.snap, dtype=np.int32),
        "variant": np.asarray(cat.variant),
        "z": np.asarray(cat.z, dtype=np.float64),
        "age_edges_myr": AGE_EDGES,
        "ndot_edges": NDOT_EDGES,
    }
    with h5py.File(cat.path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        if "stars" not in handle or "stars/Ndot_esc" not in handle:
            payload["status"] = np.asarray("no_stars")
            np.savez_compressed(out, **payload)
            return
        n = int(handle["stars/Ndot_esc"].shape[0])
        has_age = "stars/age_star" in handle and int(handle["stars/age_star"].shape[0]) == n
        has_int = "stars/Ndot_int" in handle and int(handle["stars/Ndot_int"].shape[0]) == n
        has_src = "stars/Ndot_src" in handle and int(handle["stars/Ndot_src"].shape[0]) == n
        has_mass = "stars/m_init_star" in handle and int(handle["stars/m_init_star"].shape[0]) == n
        totals: Counter[str] = Counter()
        for start in range(0, n, STAR_CHUNK):
            stop = min(start + STAR_CHUNK, n)
            slc = slice(start, stop)
            ndot_esc = np.asarray(handle["stars/Ndot_esc"][slc], dtype=np.float64)
            ndot_int = np.asarray(handle["stars/Ndot_int"][slc], dtype=np.float64) if has_int else np.full_like(ndot_esc, np.nan)
            ndot_src = np.asarray(handle["stars/Ndot_src"][slc], dtype=np.float64) if has_src else np.full_like(ndot_esc, np.nan)
            age_myr = np.asarray(handle["stars/age_star"][slc], dtype=np.float64) * 1.0e3 if has_age else np.full_like(ndot_esc, np.nan)
            mass = np.asarray(handle["stars/m_init_star"][slc], dtype=np.float64) if has_mass else np.full_like(ndot_esc, np.nan)
            valid_esc = np.isfinite(ndot_esc) & (ndot_esc > 0.0)
            valid_int = np.isfinite(ndot_int) & (ndot_int > 0.0)
            totals["n_rows"] += int(ndot_esc.size)
            totals["n_esc_pos"] += int(np.count_nonzero(valid_esc))
            totals["n_int_pos"] += int(np.count_nonzero(valid_int))
            totals["ndot_esc"] += float(np.nansum(ndot_esc[valid_esc]))
            totals["ndot_int"] += float(np.nansum(ndot_int[valid_int]))
            totals["ndot_src"] += float(np.nansum(ndot_src[np.isfinite(ndot_src) & (ndot_src > 0.0)]))
            if has_age:
                valid_age = np.isfinite(age_myr) & (age_myr >= 0.0)
                add_hist(payload, "hist_age_count", age_myr[valid_age], AGE_EDGES)
                add_hist(payload, "hist_age_ndot_esc", age_myr[valid_age], AGE_EDGES, weights=np.clip(ndot_esc[valid_age], 0.0, None))
                add_hist(payload, "hist_age_ndot_int", age_myr[valid_age], AGE_EDGES, weights=np.clip(ndot_int[valid_age], 0.0, None))
                totals["age_esc_weighted_sum"] += float(np.nansum(age_myr[valid_age] * np.clip(ndot_esc[valid_age], 0.0, None)))
                totals["age_int_weighted_sum"] += float(np.nansum(age_myr[valid_age] * np.clip(ndot_int[valid_age], 0.0, None)))
                for limit in [1.0, 3.0, 5.0, 10.0, 30.0]:
                    young = valid_age & (age_myr <= limit)
                    totals[f"esc_age_le_{limit:g}"] += float(np.nansum(np.clip(ndot_esc[young], 0.0, None)))
                    totals[f"int_age_le_{limit:g}"] += float(np.nansum(np.clip(ndot_int[young], 0.0, None)))
            add_hist(payload, "hist_log_ndot_esc_count", safe_log10(ndot_esc), NDOT_EDGES)
            add_hist(payload, "hist_log_ndot_int_count", safe_log10(ndot_int), NDOT_EDGES)
            add_hist(payload, "hist_log_ndot_esc_weighted_esc", safe_log10(ndot_esc), NDOT_EDGES, weights=np.clip(ndot_esc, 0.0, None))
            if has_mass:
                add_hist(payload, "hist_log_minit_count", safe_log10(mass), np.arange(0.0, 9.1, 0.05))
                payload.setdefault("minit_edges", np.arange(0.0, 9.1, 0.05))
        for key, value in totals.items():
            payload[f"total_{key}"] = np.asarray(value, dtype=np.float64)
        payload["has_age"] = np.asarray(has_age)
        payload["has_int"] = np.asarray(has_int)
        payload["has_src"] = np.asarray(has_src)
        payload["has_mass"] = np.asarray(has_mass)
    np.savez_compressed(out, **payload)
    print(f"[stars] wrote {out}", flush=True)


def process_all_stars(catalogs: list[CatalogFile], force: bool = False, variants: set[str] | None = None) -> None:
    for cat in catalogs:
        if variants is not None and cat.variant not in variants:
            continue
        process_star_file(cat, force=force)


def half_flux_area_fraction(maps: np.ndarray) -> np.ndarray:
    positive = np.clip(maps, 0.0, None)
    total = np.sum(positive, axis=1)
    out = np.full(positive.shape[0], np.nan, dtype=np.float64)
    ok = total > 0.0
    if not np.any(ok):
        return out
    sorted_vals = np.sort(positive[ok], axis=1)[:, ::-1]
    cdf = np.cumsum(sorted_vals, axis=1)
    need = 0.5 * total[ok]
    idx = np.argmax(cdf >= need[:, None], axis=1) + 1
    out[ok] = idx / positive.shape[1]
    return out


def gini_rows(maps: np.ndarray) -> np.ndarray:
    x = np.sort(np.clip(maps, 0.0, None), axis=1)
    n = x.shape[1]
    total = np.sum(x, axis=1)
    weights = np.arange(1, n + 1, dtype=np.float64)
    out = np.full(x.shape[0], np.nan, dtype=np.float64)
    ok = total > 0.0
    out[ok] = (2.0 * np.sum(x[ok] * weights, axis=1) / (n * total[ok])) - (n + 1.0) / n
    return out


def process_map_file(cat: CatalogFile, force: bool = False) -> None:
    out = OUT_DIR / "maps" / f"maps_{cat.snap:03d}_{cat.variant}.npz"
    if out.exists() and not force:
        print(f"[maps] snap{cat.snap:03d} {cat.variant} exists", flush=True)
        return
    print(f"[maps] snap{cat.snap:03d} {cat.variant}", flush=True)
    payload: dict[str, Any] = {
        "snap": np.asarray(cat.snap, dtype=np.int32),
        "variant": np.asarray(cat.variant),
        "z": np.asarray(cat.z, dtype=np.float64),
        "mass_edges": MASS_EDGES,
        "fesc_edges": FESC_EDGES,
    }
    for key, edges in ANGULAR_EDGES.items():
        payload[f"{key}_edges"] = edges

    with h5py.File(cat.path, "r", rdcc_nbytes=256 * 1024 * 1024) as handle:
        if "map" not in handle or "massive_gid" not in handle:
            payload["status"] = np.asarray("no_map")
            np.savez_compressed(out, **payload)
            print(f"[maps] snap{cat.snap:03d} {cat.variant}: no map", flush=True)
            return
        gids = np.asarray(handle["gid"][:], dtype=np.int64)
        massive_gid = np.asarray(handle["massive_gid"][:], dtype=np.int64)
        loc = np.searchsorted(gids, massive_gid)
        matched = (loc < gids.size) & (gids[loc] == massive_gid)
        mass_unit = 1.0e10 / cat.h
        mhalo = np.full(massive_gid.size, np.nan)
        sfr = np.full(massive_gid.size, np.nan)
        ndot = np.full(massive_gid.size, np.nan)
        scalar_fesc = np.full(massive_gid.size, np.nan)
        if np.any(matched):
            mhalo[matched] = np.asarray(handle["M_200"][loc[matched]], dtype=np.float64) * mass_unit
            sfr[matched] = np.asarray(handle["SFR_200"][loc[matched]], dtype=np.float64)
            ndot[matched] = np.asarray(handle["Ndot_int"][loc[matched]], dtype=np.float64)
            scalar_fesc[matched] = F_ESC_CLOUD * np.clip(np.asarray(handle["f_esc"][loc[matched]], dtype=np.float64), 0.0, 1.0)
        logm = safe_log10(mhalo)
        maps_ds = handle["map"]
        nmap = int(maps_ds.shape[0])
        all_metrics: dict[str, list[np.ndarray]] = {key: [] for key in ["mean", "sigma", "cv", "a50", "gini", "fcov_tau1", "top10_over_mean", "min", "max"]}
        totals: Counter[str] = Counter()
        for start in range(0, nmap, MAP_CHUNK):
            stop = min(start + MAP_CHUNK, nmap)
            raw = np.asarray(maps_ds[start:stop], dtype=np.float64)
            cloud = F_ESC_CLOUD * np.clip(raw, 0.0, 1.0)
            mean = np.mean(cloud, axis=1)
            sigma = np.std(cloud, axis=1)
            cv = np.divide(sigma, mean, out=np.full_like(mean, np.nan), where=mean > 0.0)
            a50 = half_flux_area_fraction(cloud)
            gini = gini_rows(cloud)
            fcov_tau1 = np.mean(raw < math.exp(-1.0), axis=1)
            sorted_cloud = np.sort(cloud, axis=1)
            top10 = np.mean(sorted_cloud[:, -max(1, cloud.shape[1] // 10) :], axis=1)
            top10_over_mean = np.divide(top10, mean, out=np.full_like(mean, np.nan), where=mean > 0.0)
            metrics = {
                "mean": mean,
                "sigma": sigma,
                "cv": cv,
                "a50": a50,
                "gini": gini,
                "fcov_tau1": fcov_tau1,
                "top10_over_mean": top10_over_mean,
                "min": np.min(cloud, axis=1),
                "max": np.max(cloud, axis=1),
            }
            local = slice(start, stop)
            for key, values in metrics.items():
                all_metrics[key].append(values)
            for key in ["mean", "cv", "a50", "gini", "fcov_tau1"]:
                add_hist(payload, f"hist_{key}_count", metrics[key], ANGULAR_EDGES[key])
                add_hist(payload, f"hist_{key}_ndot_int", metrics[key], ANGULAR_EDGES[key], weights=ndot[local])
            add_hist2d(payload, "hist2_mhalo_mean_count", logm[local], mean, MASS_EDGES, FESC_EDGES)
            add_hist2d(payload, "hist2_mhalo_a50_count", logm[local], a50, MASS_EDGES, ANGULAR_EDGES["a50"])
            add_hist2d(payload, "hist2_mhalo_cv_count", logm[local], cv, MASS_EDGES, ANGULAR_EDGES["cv"])
            totals["n_map"] += int(mean.size)
            totals["ndot_int"] += float(np.nansum(ndot[local][np.isfinite(ndot[local]) & (ndot[local] > 0.0)]))
            totals["ndot_esc_mapmean"] += float(np.nansum(ndot[local] * mean))

        for key, chunks in all_metrics.items():
            payload[key] = np.concatenate(chunks) if chunks else np.empty(0)
        payload["massive_gid"] = massive_gid
        payload["log_mhalo"] = logm
        payload["sfr"] = sfr
        payload["ndot_int"] = ndot
        payload["scalar_fesc"] = scalar_fesc

        if "bin_edges_eV" in handle:
            payload["bin_edges_eV"] = np.asarray(handle["bin_edges_eV"][:], dtype=np.float64)
        for name in ["bin_Ndot", "bin_f_esc", "bin_f_abs", "bin_f_src", "bin_l_abs", "bin_Ndot_outside", "bin_f_esc_corr"]:
            if name in handle:
                ds = handle[name]
                arr_sum = np.zeros(ds.shape[1], dtype=np.float64)
                weighted = np.zeros(ds.shape[1], dtype=np.float64)
                for start in range(0, int(ds.shape[0]), MAP_CHUNK):
                    stop = min(start + MAP_CHUNK, int(ds.shape[0]))
                    arr = np.asarray(ds[start:stop], dtype=np.float64)
                    arr_sum += np.nansum(arr, axis=0)
                    if name.startswith("bin_f_") or name == "bin_l_abs":
                        w = np.asarray(handle["bin_Ndot"][start:stop], dtype=np.float64) if "bin_Ndot" in handle else np.ones_like(arr)
                        weighted += np.nansum(arr * w, axis=0)
                payload[f"{name}_sum"] = arr_sum
                payload[f"{name}_ndot_weighted_sum"] = weighted
        for key, value in totals.items():
            payload[f"total_{key}"] = np.asarray(value, dtype=np.float64)
        payload["status"] = np.asarray("ok")
    np.savez_compressed(out, **payload)
    print(f"[maps] wrote {out}", flush=True)


def process_all_maps(catalogs: list[CatalogFile], force: bool = False, variants: set[str] | None = None) -> None:
    for cat in catalogs:
        if variants is not None and cat.variant not in variants:
            continue
        process_map_file(cat, force=force)


def npz_scalar(path: Path, key: str, default: float = np.nan) -> float:
    try:
        data = np.load(path, allow_pickle=True)
        return float(data[key])
    except Exception:
        return default


def hist_quantile(edges: np.ndarray, hist: np.ndarray, q: float) -> float:
    total = np.nansum(hist)
    if total <= 0:
        return np.nan
    cdf = np.cumsum(hist) / total
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(np.interp(q, cdf, centers))


def load_science_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((OUT_DIR / "science").glob("scalar_*_*.npz")):
        data = np.load(path, allow_pickle=True)
        snap = int(data["snap"])
        variant = path.stem.split("_")[-1]
        total_int = float(data.get("total_ndot_int", np.nan))
        total_esc = float(data.get("total_ndot_esc", np.nan))
        rows.append(
            {
                "snap": snap,
                "variant": variant,
                "z": float(data["z"]),
                "n_halo": int(data["n_halo"]),
                "ndot_int": total_int,
                "ndot_esc": total_esc,
                "global_fesc": total_esc / total_int if total_int > 0 else np.nan,
                "median_log_mhalo_count": hist_quantile(data["mass_edges"], data["hist_log_mhalo_count"], 0.5),
                "median_log_mhalo_esc": hist_quantile(data["mass_edges"], data["hist_log_mhalo_ndot_esc"], 0.5),
                "median_fesc_count": hist_quantile(data["fesc_edges"], data["hist_fesc_count"], 0.5),
                "median_fesc_esc_weighted": hist_quantile(data["fesc_edges"], data["hist_fesc_ndot_esc"], 0.5),
            }
        )
    return rows


def make_plots() -> None:
    setup_style()
    figdir = OUT_DIR / "figures"
    rows = load_science_rows()
    if rows:
        write_csv(OUT_DIR / "tables" / "scalar_science_summary.csv", rows)
        dtm = sorted([r for r in rows if r["variant"] == "dtm"], key=lambda x: x["z"], reverse=True)
        dustfree = sorted([r for r in rows if r["variant"] == "dustfree"], key=lambda x: x["z"], reverse=True)

        fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.2), constrained_layout=True)
        ax = axes[0, 0]
        for subset, color, label in [(dtm, "#be123c", "DTM"), (dustfree, "#2563eb", "dustfree")]:
            z = np.array([r["z"] for r in subset])
            ax.plot(z, np.array([r["ndot_int"] for r in subset]) / 500.0**3, marker="o", color="0.25", lw=1.2, alpha=0.45)
            ax.plot(z, np.array([r["ndot_esc"] for r in subset]) / 500.0**3, marker="s", color=color, label=label)
        ax.set_yscale("log")
        ax.set_xlim(max(r["z"] for r in rows) + 0.4, min(r["z"] for r in rows) - 0.25)
        ax.set_xlabel("Redshift")
        ax.set_ylabel(r"$\dot N$ density [s$^{-1}$ cMpc$^{-3}$]")
        ax.set_title("global budget")
        ax.legend()

        ax = axes[0, 1]
        for subset, color, label in [(dtm, "#be123c", "DTM"), (dustfree, "#2563eb", "dustfree")]:
            z = np.array([r["z"] for r in subset])
            ax.plot(z, [r["global_fesc"] for r in subset], marker="o", color=color, label=label)
        ax.set_xlim(max(r["z"] for r in rows) + 0.4, min(r["z"] for r in rows) - 0.25)
        ax.set_xlabel("Redshift")
        ax.set_ylabel(r"$\langle f_{\rm esc}\rangle_{\dot N}$")
        ax.set_title("global photon-weighted escape")

        ax = axes[1, 0]
        for subset, color, label in [(dtm, "#be123c", "DTM"), (dustfree, "#2563eb", "dustfree")]:
            z = np.array([r["z"] for r in subset])
            ax.plot(z, [r["median_log_mhalo_count"] for r in subset], marker="o", ls="--", color=color, alpha=0.55)
            ax.plot(z, [r["median_log_mhalo_esc"] for r in subset], marker="s", color=color, label=f"{label}, escaped-weighted")
        ax.set_xlim(max(r["z"] for r in rows) + 0.4, min(r["z"] for r in rows) - 0.25)
        ax.set_xlabel("Redshift")
        ax.set_ylabel(r"median $\log M_{\rm halo}$")
        ax.set_title("halo population vs escaped budget")
        ax.legend(fontsize=7)

        ax = axes[1, 1]
        for subset, color, label in [(dtm, "#be123c", "DTM"), (dustfree, "#2563eb", "dustfree")]:
            z = np.array([r["z"] for r in subset])
            ax.plot(z, [r["median_fesc_count"] for r in subset], marker="o", ls="--", color=color, alpha=0.55)
            ax.plot(z, [r["median_fesc_esc_weighted"] for r in subset], marker="s", color=color, label=label)
        ax.set_xlim(max(r["z"] for r in rows) + 0.4, min(r["z"] for r in rows) - 0.25)
        ax.set_xlabel("Redshift")
        ax.set_ylabel(r"median $f_{\rm esc}$")
        ax.set_title("catalog median vs escaped-weighted median")
        ax.legend(fontsize=7)
        fig.savefig(figdir / "fig01_global_scalar_overview.png", bbox_inches="tight")
        plt.close(fig)

        # Faceted phase space for representative DTM snapshots.
        reps = [24, 36, 48, 57, 80, 92, 97, 116, 121, 126, 131]
        paths = [OUT_DIR / "science" / f"scalar_{snap:03d}_dtm.npz" for snap in reps if (OUT_DIR / "science" / f"scalar_{snap:03d}_dtm.npz").exists()]
        ncols = 4
        nrows = math.ceil(len(paths) / ncols)
        if paths:
            fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.65 * nrows), constrained_layout=True, squeeze=False)
            for ax, path in zip(axes.ravel(), paths):
                data = np.load(path, allow_pickle=True)
                grid = np.asarray(data["hist2_mhalo_fesc_ndot_esc"], dtype=float)
                share = grid / np.nansum(grid) if np.nansum(grid) > 0 else grid
                im = ax.pcolormesh(data["mass_edges"], data["fesc_edges"], share.T, cmap="magma", norm=LogNorm(vmin=1e-5, vmax=max(1e-2, np.nanmax(share))))
                ax.set_title(f"snap{int(data['snap']):03d}  z={float(data['z']):.2f}")
                ax.set_xlabel(r"$\log M_{\rm halo}$")
                ax.set_ylabel(r"$f_{\rm esc}$")
            for ax in axes.ravel()[len(paths) :]:
                ax.axis("off")
            fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.78, label="escaped-budget share per bin")
            fig.savefig(figdir / "fig02_mhalo_fesc_escaped_budget_facets.png", bbox_inches="tight")
            plt.close(fig)

    dust_paths = sorted((OUT_DIR / "paired_dust").glob("dust_pair_*.npz"))
    if dust_paths:
        rows_dust = []
        for path in dust_paths:
            data = np.load(path, allow_pickle=True)
            esc_dtm = float(data.get("total_esc_dtm", np.nan))
            esc_df = float(data.get("total_esc_df", np.nan))
            rows_dust.append(
                {
                    "snap": int(data["snap"]),
                    "z": float(data["z"]),
                    "dtm_over_dustfree_esc": esc_dtm / esc_df if esc_df > 0 else np.nan,
                    "dust_loss_frac": 1.0 - esc_dtm / esc_df if esc_df > 0 else np.nan,
                    "matched_frac": float(data.get("total_n_matched", np.nan)) / float(data.get("total_n_dtm", np.nan)),
                    "mean_fabs_ndot": float(data.get("total_f_abs_weighted_sum", np.nan)) / float(data.get("total_ndot_int", np.nan)),
                }
            )
        rows_dust = sorted(rows_dust, key=lambda x: x["z"], reverse=True)
        write_csv(OUT_DIR / "tables" / "paired_dust_summary.csv", rows_dust)
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.8), constrained_layout=True)
        z = np.array([r["z"] for r in rows_dust])
        axes[0].plot(z, [r["dtm_over_dustfree_esc"] for r in rows_dust], marker="o", color="#be123c")
        axes[0].set_xlim(np.nanmax(z) + 0.4, np.nanmin(z) - 0.25)
        axes[0].set_xlabel("Redshift")
        axes[0].set_ylabel(r"$\dot N_{\rm esc}^{\rm DTM}/\dot N_{\rm esc}^{\rm dustfree}$")
        axes[0].set_title("global dust suppression")
        sample_paths = [p for p in dust_paths if int(np.load(p, allow_pickle=True)["snap"]) in {57, 80, 97, 121, 126, 131}]
        for path in sample_paths:
            data = np.load(path, allow_pickle=True)
            ratio = np.divide(data["hist_log_mhalo_esc_dtm"], data["hist_log_mhalo_esc_df"], out=np.full_like(data["hist_log_mhalo_esc_dtm"], np.nan), where=data["hist_log_mhalo_esc_df"] > 0)
            axes[1].plot(0.5 * (data["mass_edges"][:-1] + data["mass_edges"][1:]), ratio, lw=1.1, label=f"z={float(data['z']):.1f}")
        axes[1].set_xlabel(r"$\log M_{\rm halo}$")
        axes[1].set_ylabel("DTM/dustfree escaped ratio")
        axes[1].set_ylim(0.45, 1.08)
        axes[1].set_title("dust suppression by halo mass")
        axes[1].legend(fontsize=6, ncol=2)
        fig.savefig(figdir / "fig03_dust_suppression.png", bbox_inches="tight")
        plt.close(fig)

    star_paths = sorted((OUT_DIR / "stars").glob("stars_*_dtm.npz"))
    if star_paths:
        star_rows = []
        fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
        for path in star_paths:
            data = np.load(path, allow_pickle=True)
            if not bool(data.get("has_age", False)):
                continue
            hist = np.asarray(data["hist_age_ndot_esc"], dtype=float)
            total = np.nansum(hist)
            centers = 0.5 * (data["age_edges_myr"][:-1] + data["age_edges_myr"][1:])
            if total > 0:
                ax.plot(centers, hist / total, lw=1.1, label=f"z={float(data['z']):.1f}")
            row = {"snap": int(data["snap"]), "z": float(data["z"]), "n_rows": int(data.get("total_n_rows", 0))}
            esc_total = float(data.get("total_ndot_esc", np.nan))
            int_total = float(data.get("total_ndot_int", np.nan))
            row["mean_age_esc_myr"] = float(data.get("total_age_esc_weighted_sum", np.nan)) / esc_total if esc_total > 0 else np.nan
            row["mean_age_int_myr"] = float(data.get("total_age_int_weighted_sum", np.nan)) / int_total if int_total > 0 else np.nan
            for limit in [1.0, 3.0, 5.0, 10.0, 30.0]:
                row[f"esc_frac_age_le_{limit:g}"] = float(data.get(f"total_esc_age_le_{limit:g}", np.nan)) / esc_total if esc_total > 0 else np.nan
            star_rows.append(row)
        if star_rows:
            write_csv(OUT_DIR / "tables" / "star_age_summary_dtm.csv", sorted(star_rows, key=lambda x: x["z"], reverse=True))
        ax.set_xlim(0, 80)
        ax.set_xlabel("stellar age [Myr]")
        ax.set_ylabel("escaped-photon age PDF")
        ax.set_title("DTM escaped photons by stellar age")
        ax.legend(fontsize=6, ncol=2)
        fig.savefig(figdir / "fig04_star_age_escaped_pdf.png", bbox_inches="tight")
        plt.close(fig)

    map_paths = sorted((OUT_DIR / "maps").glob("maps_*_dtm.npz"))
    if map_paths:
        map_rows = []
        fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), constrained_layout=True)
        for path in map_paths:
            data = np.load(path, allow_pickle=True)
            if str(data.get("status", "ok")) == "no_map" or "mean" not in data:
                continue
            z = float(data["z"])
            row = {
                "snap": int(data["snap"]),
                "z": z,
                "n_map": int(data["mean"].size),
                "mean_fesc_p50": float(np.nanmedian(data["mean"])),
                "cv_p50": float(np.nanmedian(data["cv"])),
                "a50_p50": float(np.nanmedian(data["a50"])),
                "gini_p50": float(np.nanmedian(data["gini"])),
                "fcov_tau1_p50": float(np.nanmedian(data["fcov_tau1"])),
            }
            map_rows.append(row)
            axes[0].scatter(z, row["mean_fesc_p50"], color="#be123c", s=18)
            axes[1].scatter(z, row["a50_p50"], color="#2563eb", s=18)
            axes[2].scatter(z, row["cv_p50"], color="#047857", s=18)
        if map_rows:
            write_csv(OUT_DIR / "tables" / "map_anisotropy_summary_dtm.csv", sorted(map_rows, key=lambda x: x["z"], reverse=True))
            for ax in axes:
                ax.set_xlim(max([r["z"] for r in map_rows]) + 0.4, min([r["z"] for r in map_rows]) - 0.25)
                ax.set_xlabel("Redshift")
            axes[0].set_ylabel("median map mean fesc")
            axes[1].set_ylabel("median A50")
            axes[2].set_ylabel("median sigma/mean")
            axes[0].set_title("map mean")
            axes[1].set_title("half-flux area")
            axes[2].set_title("anisotropy amplitude")
            fig.savefig(figdir / "fig05_map_anisotropy_evolution.png", bbox_inches="tight")
        plt.close(fig)


def write_report() -> None:
    rows = load_science_rows()
    dust_path = OUT_DIR / "tables" / "paired_dust_summary.csv"
    star_path = OUT_DIR / "tables" / "star_age_summary_dtm.csv"
    map_path = OUT_DIR / "tables" / "map_anisotropy_summary_dtm.csv"
    lines = [
        "# Lumina LyC Full Catalog Audit",
        "",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Products",
        "",
        "- `tables/catalog_inventory.csv`: catalog file sizes, redshifts, halo counts.",
        "- `tables/dataset_summary_all.csv`: streamed per-dataset distributions and sampled quantiles.",
        "- `tables/scalar_science_summary.csv`: global scalar/derived LyC budget summary.",
        "- `tables/paired_dust_summary.csv`: DTM versus dustfree matched-catalog summary.",
        "- `tables/star_age_summary_dtm.csv`: per-star escaped-photon age summary where age fields exist.",
        "- `tables/map_anisotropy_summary_dtm.csv`: massive-halo angular map metrics.",
        "- `figures/*.png`: compact overview plots.",
        "",
        "## Initial Highlights",
        "",
    ]
    if rows:
        dtm = sorted([r for r in rows if r["variant"] == "dtm"], key=lambda x: x["z"], reverse=True)
        if dtm:
            early = dtm[0]
            late = dtm[-1]
            peak = max(dtm, key=lambda x: x["ndot_esc"])
            lines += [
                f"- DTM snapshots span z={early['z']:.2f} to z={late['z']:.2f}; escaped emissivity peaks in this catalog set near z={peak['z']:.2f}.",
                f"- Global photon-weighted DTM fesc changes from {early['global_fesc']:.3f} at z={early['z']:.2f} to {late['global_fesc']:.3f} at z={late['z']:.2f}.",
                f"- The count-median halo mass and escaped-photon-weighted halo mass are separated; at z={late['z']:.2f}, escaped photons have median logM={late['median_log_mhalo_esc']:.2f}.",
            ]
    if dust_path.exists():
        with dust_path.open("r", encoding="utf-8") as handle:
            dust_rows = list(csv.DictReader(handle))
        if dust_rows:
            strongest = min(dust_rows, key=lambda r: float(r["dtm_over_dustfree_esc"]) if r["dtm_over_dustfree_esc"] else np.inf)
            lines.append(
                f"- Strongest integrated dust suppression appears at z={float(strongest['z']):.2f}: DTM/dustfree escaped ratio {float(strongest['dtm_over_dustfree_esc']):.3f}."
            )
    if star_path.exists():
        with star_path.open("r", encoding="utf-8") as handle:
            star_rows = list(csv.DictReader(handle))
        if star_rows:
            rows_ok = [r for r in star_rows if r.get("esc_frac_age_le_10")]
            if rows_ok:
                vals = [float(r["esc_frac_age_le_10"]) for r in rows_ok]
                lines.append(f"- In snapshots with valid stellar ages, age<10 Myr contributes {np.nanmin(vals):.3f}-{np.nanmax(vals):.3f} of escaped DTM star-particle photons.")
    if map_path.exists():
        with map_path.open("r", encoding="utf-8") as handle:
            map_rows = list(csv.DictReader(handle))
        if map_rows:
            a50 = [float(r["a50_p50"]) for r in map_rows]
            lines.append(f"- Massive-halo maps have median A50 in the range {np.nanmin(a50):.3f}-{np.nanmax(a50):.3f}, so escape is anisotropic but not usually pencil-beam dominated.")
    lines += [
        "",
        "## Figures",
        "",
        "- `fig01_global_scalar_overview.png`",
        "- `fig02_mhalo_fesc_escaped_budget_facets.png`",
        "- `fig03_dust_suppression.png`",
        "- `fig04_star_age_escaped_pdf.png`",
        "- `fig05_map_anisotropy_evolution.png`",
        "",
    ]
    (OUT_DIR / "catalog_audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] wrote {OUT_DIR / 'catalog_audit_report.md'}", flush=True)


def main() -> None:
    global CATALOG_DIR, OUT_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--snaps", nargs="+", type=int, default=None, help="Optional snapshot filter, e.g. --snaps 024 057 121")
    parser.add_argument("--variants", nargs="+", default=None, choices=["dtm", "dustfree"], help="Optional catalog variant filter")
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["inventory", "dataset", "science", "dust", "stars", "maps", "plots", "report"],
        choices=["inventory", "dataset", "science", "dust", "stars", "maps", "plots", "report"],
    )
    parser.add_argument("--star-variants", nargs="+", default=["dtm"], choices=["dtm", "dustfree"])
    parser.add_argument("--map-variants", nargs="+", default=["dtm"], choices=["dtm", "dustfree"])
    args = parser.parse_args()

    CATALOG_DIR = args.catalog_dir
    OUT_DIR = args.out_dir

    ensure_dirs()
    catalogs = discover_catalogs()
    if args.snaps is not None:
        keep_snaps = set(args.snaps)
        catalogs = [cat for cat in catalogs if cat.snap in keep_snaps]
    if args.variants is not None:
        keep_variants = set(args.variants)
        catalogs = [cat for cat in catalogs if cat.variant in keep_variants]
    snaps = sorted({cat.snap for cat in catalogs})
    print(f"[start] {len(catalogs)} catalog files, snaps={snaps}", flush=True)

    if "inventory" in args.stages:
        write_inventory(catalogs, force=args.force)
    if "dataset" in args.stages:
        build_dataset_summaries(catalogs, force=args.force)
    if "science" in args.stages:
        process_all_scalar_science(catalogs, force=args.force)
    if "dust" in args.stages:
        process_all_paired_dust(snaps, force=args.force)
    if "stars" in args.stages:
        process_all_stars(catalogs, force=args.force, variants=set(args.star_variants))
    if "maps" in args.stages:
        process_all_maps(catalogs, force=args.force, variants=set(args.map_variants))
    if "plots" in args.stages:
        make_plots()
    if "report" in args.stages:
        write_report()
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
