#!/usr/bin/env python3
"""Count selected halos in THESAN/Lumina escape-fraction catalogs.

Usage
-----
python count_fesc_catalogs.py /path/to/fesc/catalogs
python count_fesc_catalogs.py /path/to/ion_*.hdf5

For THESAN-1 public fesc catalogs, each ``ion_*.hdf5`` file contains one
snapshot/output.  The length of ``M_200`` (or, equivalently, ``f_esc``) is the
number of selected halos in that catalog.
"""

from __future__ import annotations

import argparse
import glob
import os

import h5py
import numpy as np


FIELDS = ("M_200", "f_esc", "Ndot_int")


def iter_paths(inputs: list[str]) -> list[str]:
    paths: list[str] = []
    for item in inputs:
        if os.path.isdir(item):
            paths.extend(glob.glob(os.path.join(item, "ion_*.hdf5")))
        else:
            matches = glob.glob(item)
            paths.extend(matches if matches else [item])
    return sorted(set(paths))


def count_catalog(path: str) -> dict[str, object]:
    with h5py.File(path, "r") as f:
        redshift = float(f.attrs.get("Redshift", np.nan))
        ngroups_total = f.attrs.get("Ngroups_Total", np.nan)
        nsubgroups_total = f.attrs.get("Nsubgroups_Total", np.nan)

        counts = {field: int(f[field].shape[0]) for field in FIELDS if field in f}
        if not counts:
            raise KeyError(f"{path} has none of {FIELDS}")

        n_selected = counts.get("M_200", next(iter(counts.values())))

        logm_min = np.nan
        logm_max = np.nan
        if "M_200" in f and n_selected > 0:
            m200 = np.asarray(f["M_200"][:], dtype=np.float64)
            # THESAN public fesc catalogs store M_200 in Msun. Lumina catalogs
            # store 1e10 Msun/h; use the units attribute when available.
            units = f["M_200"].attrs.get("units", b"")
            if isinstance(units, str):
                units_str = units
            else:
                units_str = units.decode("utf-8", errors="ignore")
            if "1e10" in units_str:
                h = float(f.attrs.get("HubbleParam", 0.6774))
                m200 = m200 * 1.0e10 / h
            positive = m200[m200 > 0]
            if positive.size:
                logm_min = float(np.log10(positive.min()))
                logm_max = float(np.log10(positive.max()))

    return {
        "path": path,
        "z": redshift,
        "n_selected": n_selected,
        "ngroups_total": int(ngroups_total) if np.isfinite(ngroups_total) else None,
        "nsubgroups_total": int(nsubgroups_total) if np.isfinite(nsubgroups_total) else None,
        "logm_min": logm_min,
        "logm_max": logm_max,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", help="Catalog directories, files, or glob patterns")
    args = parser.parse_args()

    paths = iter_paths(args.inputs)
    if not paths:
        raise SystemExit("No catalog files found.")

    rows = []
    for path in paths:
        try:
            rows.append(count_catalog(path))
        except Exception as exc:
            print(f"SKIP {path}: {type(exc).__name__}: {exc}")

    rows.sort(key=lambda row: (np.nan_to_num(row["z"], nan=-1.0), row["path"]), reverse=True)

    print(f"{'file':<28} {'z':>7} {'N_selected':>14} {'Ngroups':>12} {'Nsubgroups':>12} {'logM range':>19}")
    print("-" * 96)
    for row in rows:
        name = os.path.basename(str(row["path"]))
        z = row["z"]
        logm = ""
        if np.isfinite(row["logm_min"]) and np.isfinite(row["logm_max"]):
            logm = f"{row['logm_min']:.2f}-{row['logm_max']:.2f}"
        print(
            f"{name:<28} {z:7.3f} {row['n_selected']:14,} "
            f"{row['ngroups_total'] if row['ngroups_total'] is not None else '-':>12} "
            f"{row['nsubgroups_total'] if row['nsubgroups_total'] is not None else '-':>12} "
            f"{logm:>19}"
        )


if __name__ == "__main__":
    main()
