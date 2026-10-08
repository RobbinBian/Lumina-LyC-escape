#!/usr/bin/env python3
"""Prepare stratified GID lists for Fig. 12 sightline-statistics supplements.

The public/merged catalogs only store angular maps for the pipeline-time
massive-halo subset.  To make a THESAN-style sightline-statistics figure over a
wider halo-mass range, this script selects a stratified sample of additional
halos in fixed halo-mass bins.  Existing massive-map halos are counted toward
the per-bin target and are not selected for reprocessing.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np


CATALOG_DIR = Path("/home/yuanbian/orcd/pool/LyC/catalogs_newgc")
# 2026-08-19: tables_newgc. gid is a group-catalogue index, so a runlist
# built against the old catalogue names different haloes.
SOURCE_TABLES_DIR = Path("/home/yuanbian/project/LyC/tables_newgc")
OUT_DIR = Path("/home/yuanbian/orcd/pool/LyC/tables_fig12_supplement")

SNAPS = (36, 57, 80, 121)
TARGET_PER_BIN = 1000
LOGM_EDGES = np.arange(8.0, 12.5 + 0.5, 0.5)
RNG_SEED = 20260624


def catalog_path(snap: int) -> Path:
    return CATALOG_DIR / f"ion_{snap:03d}_dtm.hdf5"


def load_runlist(snap: int) -> np.ndarray:
    npy = SOURCE_TABLES_DIR / f"runlist_snap{snap:03d}.npy"
    if npy.exists():
        return np.asarray(np.load(npy), dtype=np.int64)
    tsv = SOURCE_TABLES_DIR / f"runlist_snap{snap:03d}.tsv"
    if not tsv.exists():
        raise FileNotFoundError(f"No runlist for snap{snap:03d}: {npy} or {tsv}")
    gids: list[int] = []
    with tsv.open("r", encoding="utf-8") as handle:
        header = handle.readline()
        for line in handle:
            if line.strip():
                gids.append(int(line.split()[0]))
    return np.asarray(gids, dtype=np.int64)


def sorted_intersection_mask(values: np.ndarray, sorted_targets: np.ndarray) -> np.ndarray:
    if sorted_targets.size == 0:
        return np.zeros(values.shape, dtype=bool)
    idx = np.searchsorted(sorted_targets, values)
    ok = idx < sorted_targets.size
    out = np.zeros(values.shape, dtype=bool)
    out[ok] = sorted_targets[idx[ok]] == values[ok]
    return out


def choose_targets_for_snapshot(snap: int, rng: np.random.Generator) -> tuple[list[str], np.ndarray]:
    path = catalog_path(snap)
    with h5py.File(path, "r") as handle:
        z = float(handle.attrs["Redshift"])
        h = float(handle.attrs["HubbleParam"])
        mass_unit = 1.0e10 / h
        gid = np.asarray(handle["gid"], dtype=np.int64)
        log_mhalo = np.log10(np.asarray(handle["M_200"], dtype=np.float64) * mass_unit)
        existing_map_gid = (
            np.asarray(handle["massive_gid"], dtype=np.int64)
            if "massive_gid" in handle
            else np.array([], dtype=np.int64)
        )

    runlist = np.sort(load_runlist(snap))
    in_runlist = sorted_intersection_mask(gid, runlist)
    existing_map_gid = np.sort(existing_map_gid)
    has_existing_map = sorted_intersection_mask(gid, existing_map_gid)
    finite = np.isfinite(log_mhalo)

    selected: list[np.ndarray] = []
    rows = [
        "snap\tz\tlogM_lo\tlogM_hi\tN_runlist\tN_existing_map\tN_selected_new"
    ]
    for lo, hi in zip(LOGM_EDGES[:-1], LOGM_EDGES[1:]):
        in_bin = finite & in_runlist & (log_mhalo >= lo) & (log_mhalo < hi)
        existing = in_bin & has_existing_map
        need = max(TARGET_PER_BIN - int(np.count_nonzero(existing)), 0)
        pool = gid[in_bin & ~has_existing_map]
        if need > 0 and pool.size > 0:
            take = min(need, pool.size)
            chosen = rng.choice(pool, size=take, replace=False)
            selected.append(np.sort(chosen.astype(np.int64)))
        else:
            take = 0
        rows.append(
            f"{snap:03d}\t{z:.6f}\t{lo:.1f}\t{hi:.1f}\t"
            f"{int(np.count_nonzero(in_bin))}\t"
            f"{int(np.count_nonzero(existing))}\t{take}"
        )

    if selected:
        selected_gids = np.sort(np.unique(np.concatenate(selected).astype(np.int64)))
    else:
        selected_gids = np.array([], dtype=np.int64)
    return rows, selected_gids


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)
    all_summary_rows: list[str] = []

    commands = [
        "# Example supplement commands. Replace task-id/num-tasks with SLURM array values.",
        "# Use a separate tables-dir/catalogs-dir so main pipeline done logs and partials are untouched.",
    ]

    for snap in SNAPS:
        rows, gids = choose_targets_for_snapshot(snap, rng)
        all_summary_rows.extend(rows[1:] if all_summary_rows else rows)

        gid_txt = OUT_DIR / f"fig12_supplement_snap{snap:03d}_gids.txt"
        np.savetxt(gid_txt, gids, fmt="%d")

        # Keep a supplement-local runlist so pipeline done logs are isolated
        # from the production catalogs while --gid-file intersection still works.
        np.save(OUT_DIR / f"runlist_snap{snap:03d}.npy", gids)

        commands.append(
            "python /home/yuanbian/project/LyC/code/pipeline/pipeline_halo.py "
            f"--snap {snap:03d} "
            f"--gid-file {gid_txt} "
            "--task-id ${SLURM_ARRAY_TASK_ID:-0} --num-tasks ${NUM_TASKS:-1} "
            "--dtm auto --force-detailed-output "
            f"--tables-dir {OUT_DIR} "
            "--catalogs-dir /home/yuanbian/orcd/pool/LyC/catalogs_fig12_supplement "
            "--output-dir /home/yuanbian/orcd/pool/LyC/output_fig12_supplement "
            "--config-dir /home/yuanbian/project/LyC/run_configs_fig12_supplement "
            "--n-parallel 1"
        )

    summary = OUT_DIR / "fig12_supplement_target_summary.tsv"
    summary.write_text("\n".join(all_summary_rows) + "\n", encoding="utf-8")
    (OUT_DIR / "fig12_supplement_commands.sh").write_text(
        "\n".join(commands) + "\n", encoding="utf-8"
    )

    print(f"[write] {summary}")
    print(f"[write] {OUT_DIR / 'fig12_supplement_commands.sh'}")
    for snap in SNAPS:
        gid_txt = OUT_DIR / f"fig12_supplement_snap{snap:03d}_gids.txt"
        n = int(np.loadtxt(gid_txt, dtype=np.int64, ndmin=1).size) if gid_txt.stat().st_size else 0
        print(f"[write] {gid_txt} ({n:,} gids)")


if __name__ == "__main__":
    main()
