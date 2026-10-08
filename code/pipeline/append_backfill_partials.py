#!/usr/bin/env python3
"""Merge backfill partial files into an existing merged catalog, preserving
global gid-sorted order (which downstream analysis relies on via searchsorted).

Strategy: full sorted rebuild, not in-place append --
  1. Load every per-halo dataset from the existing catalog.
  2. Load all partial files from the backfill partial dir; drop gids already
     present in the catalog.
  3. Fetch halo properties (M_200, R_200, M_stars, M_gas, SFR_200,
     subhalo_id) for the new gids via merge_catalog.get_halo_properties.
  4. Concatenate, argsort by gid, and rewrite EVERYTHING to a tmp file:
     per-halo scalars, L_hat/L_flag, massive_gid-keyed blocks
     (bin_*, map, mu, mu2, radial_avg). The flat stars group is the one
     exception: its blocks are NOT reordered. Block order there is the
     pipeline's processing order and block i belongs to halo stars/gid[i],
     so new blocks are appended and the old labels kept verbatim.
  5. Fill correction-layer columns (\*_corr, Ndot_outside) with NaN for new
     rows -- rerun correct_outside_stars afterwards to regenerate them.
  6. Atomic replace; original kept as .pre_backfill_bak until verified.

Usage: python append_backfill_partials.py --snap 116 --variant dtm
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CATALOGS_DIR, get_simpath  # noqa: E402
from merge_catalog import get_halo_properties  # noqa: E402

HALO_PROP_KEYS = ["M_200", "R_200", "M_stars", "M_gas", "SFR_200", "subhalo_id"]
MASSIVE_KEYS = ["bin_L", "bin_Ndot", "bin_f_esc", "bin_f_abs", "bin_f_src",
                "bin_l_abs", "bin_f_esc_corr", "bin_Ndot_outside",
                "radial_avg", "map", "mu", "mu2"]


def _absent(gids: np.ndarray, sorted_excl: np.ndarray) -> np.ndarray:
    """Vectorised "gid is not in sorted_excl" mask.

    Replaces a per-element `g not in exclude` test against a Python set. That
    test made every append scale as O(rows in catalog x partial files) in pure
    Python: snap126 (18.2M-row catalog, 4028 partials) spent >4.5 h in this
    loop just to conclude nothing was new. The same cost hits every remaining
    finishing chain (136/102/106 are all tens of millions of rows), so this is
    on the paper's critical path.
    """
    if sorted_excl.size == 0:
        return np.ones(gids.size, dtype=bool)
    idx = np.searchsorted(sorted_excl, gids)
    np.clip(idx, 0, sorted_excl.size - 1, out=idx)
    return sorted_excl[idx] != gids


def load_partials(pdir: Path, exclude):
    """Return (per-halo dict incl gid, massive dict, stars dict) from partials.

    `exclude` is the set of gids already in the catalog; accepts a set or an
    array (it is normalised to a sorted array for vectorised membership).
    """
    sorted_excl = np.sort(np.fromiter(exclude, dtype=np.int64, count=len(exclude))
                          if isinstance(exclude, (set, frozenset))
                          else np.asarray(exclude, dtype=np.int64))
    rows = {}          # gid -> {col: value}
    massive = {}       # gid -> {field: 1d array}
    stars = {}         # gid -> {field: 1d array}
    files = sorted(glob.glob(str(pdir / "partial_*.hdf5")))
    n_dup = 0
    for file_i, fn in enumerate(files, start=1):
        try:
            f = h5py.File(fn, "r")
        except OSError:
            print(f"  [WARN] unreadable partial skipped: {fn}", flush=True)
            continue
        with f:
            gids = np.asarray(f["gid"], dtype=np.int64)
            keep = _absent(gids, sorted_excl)
            keep_idx = np.flatnonzero(keep)
            if keep_idx.size:
                scalar_keys = [k for k in f.keys()
                               if k not in ("gid", "massive_gid", "bin_edges_eV",
                                            "stars", "dust")
                               and not k.startswith("massive_")
                               and k not in MASSIVE_KEYS
                               and getattr(f[k], "shape", (None,))[:1] == (len(gids),)]
                data = {k: np.asarray(f[k][keep_idx]) for k in scalar_keys}
                for local_i, i in enumerate(keep_idx):
                    g = int(gids[i])
                    if g in rows:
                        n_dup += 1
                        continue
                    rows[g] = {k: data[k][local_i] for k in scalar_keys}
            if "massive_gid" in f:
                mg = np.asarray(f["massive_gid"], dtype=np.int64)
                mkeep = np.flatnonzero(_absent(mg, sorted_excl))
                if mkeep.size:
                    mdata = {k: np.asarray(f[k][mkeep]) for k in MASSIVE_KEYS if k in f}
                    for local_j, j in enumerate(mkeep):
                        g = int(mg[j])
                        if g in massive:
                            continue
                        massive[g] = {k: v[local_j] for k, v in mdata.items()}
            if "stars" in f:
                sg = np.asarray(f["stars/gid"], dtype=np.int64)
                skeep = np.flatnonzero(_absent(sg, sorted_excl))
                if skeep.size:
                    off = np.asarray(f["stars/offset"], dtype=np.int64)
                    sfields = [k for k in f["stars"].keys()
                               if k not in ("gid", "offset")]
                    sdata = {k: np.asarray(f["stars"][k]) for k in sfields}
                    for j in skeep:
                        g = int(sg[j])
                        if g in stars:
                            continue
                        s0, s1 = off[j], off[j + 1]
                        stars[g] = {k: v[s0:s1] for k, v in sdata.items()}
        if file_i % 100 == 0 or file_i == len(files):
            print(
                f"  scanned {file_i:,}/{len(files):,} partial files; "
                f"new halos {len(rows):,}, massive {len(massive):,}, "
                f"with stars {len(stars):,}, dup-skipped {n_dup:,}",
                flush=True,
            )
    print(f"  partials: {len(files)} files, {len(rows):,} new halos, "
          f"{len(massive):,} massive, {len(stars):,} with stars, dup-skipped {n_dup}",
          flush=True)
    return rows, massive, stars


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--snap", type=int, required=True)
    p.add_argument("--variant", required=True, choices=("dtm", "dustfree"))
    p.add_argument("--simpath", type=str, default=None)
    p.add_argument("--catalogs-dir", type=str, default=None,
                   help="Override catalog dir (validation runs on a copy)")
    p.add_argument("--partials-dir", type=str, default=None,
                   help="Override partial dir (default: <catalogs-dir>/partial_snapNNN_<variant>)")
    args = p.parse_args()
    snap, var = args.snap, args.variant
    cdir = Path(args.catalogs_dir or CATALOGS_DIR)

    cat_path = cdir / f"ion_{snap:03d}_{var}.hdf5"
    pdir = (Path(args.partials_dir) if args.partials_dir
            else cdir / f"partial_snap{snap:03d}_{var}")
    if not pdir.is_dir():
        print(f"[ERROR] no partial dir: {pdir}")
        sys.exit(1)

    print(f"[append] snap={snap} variant={var}", flush=True)
    with h5py.File(cat_path, "r") as f:
        old_gid = np.asarray(f["gid"], dtype=np.int64)
    exclude = set(old_gid.tolist())
    rows, massive, stars = load_partials(pdir, exclude)
    if not rows:
        print("[append] nothing new to merge; done.")
        return

    new_gids = np.array(sorted(rows.keys()), dtype=np.int64)
    simpath = args.simpath or get_simpath(snap)
    print(f"  fetching halo properties for {len(new_gids):,} new gids ...", flush=True)
    props = get_halo_properties(simpath, snap, new_gids.tolist())

    tmp_path = cat_path.with_suffix(".hdf5.tmp_backfill")
    bak_path = cat_path.with_suffix(".hdf5.pre_backfill_bak")

    with h5py.File(cat_path, "r") as src, h5py.File(tmp_path, "w") as dst:
        # global attrs
        for k, v in src.attrs.items():
            dst.attrs[k] = v

        N_old = len(old_gid)
        N_new = len(new_gids)
        all_gid = np.concatenate([old_gid, new_gids])
        order = np.argsort(all_gid, kind="stable")
        print(f"  rebuilding: {N_old:,} + {N_new:,} = {N_old+N_new:,} rows", flush=True)

        def col_from_rows(name, old_arr):
            """Assemble the new-portion column for per-halo dataset `name`."""
            if name in HALO_PROP_KEYS:
                vals = np.asarray(props[name])
                return vals
            sample = rows[int(new_gids[0])]
            if name in sample:
                return np.array([rows[int(g)][name] for g in new_gids])
            # corr layer & anything partials don't carry: NaN/appropriate fill
            if np.issubdtype(old_arr.dtype, np.floating):
                fill = np.nan
            elif np.issubdtype(old_arr.dtype, np.integer):
                fill = -1
            else:
                fill = ""
            shape = (N_new,) + old_arr.shape[1:]
            return np.full(shape, fill, dtype=old_arr.dtype)

        # ---- per-halo datasets (first dim == N_old), except special ----
        special = {"gid", "massive_gid", "bin_edges_eV"}
        massive_old_len = src["massive_gid"].shape[0] if "massive_gid" in src else 0
        for name in src.keys():
            obj = src[name]
            if isinstance(obj, h5py.Group):
                continue
            if name in special or name in MASSIVE_KEYS:
                continue
            if obj.shape[:1] != (N_old,):
                # not per-halo (unknown length) — copy verbatim
                dst.create_dataset(name, data=obj[...])
                continue
            old_arr = obj[...]
            new_part = col_from_rows(name, old_arr)
            if new_part.dtype != old_arr.dtype and old_arr.dtype.kind != "O":
                new_part = new_part.astype(old_arr.dtype, copy=False)
            merged = np.concatenate([old_arr, new_part])[order]
            if old_arr.dtype.kind == "O" or h5py.check_string_dtype(obj.dtype):
                dt = h5py.string_dtype()
                dst.create_dataset(name, data=merged.astype(object), dtype=dt)
            else:
                dst.create_dataset(name, data=merged)
        dst.create_dataset("gid", data=all_gid[order])

        # ---- bin_edges_eV verbatim ----
        if "bin_edges_eV" in src:
            dst.create_dataset("bin_edges_eV", data=src["bin_edges_eV"][...])

        # ---- massive blocks ----
        if massive_old_len or massive:
            mg_old = (np.asarray(src["massive_gid"], dtype=np.int64)
                      if massive_old_len else np.array([], dtype=np.int64))
            mg_new = np.array(sorted(massive.keys()), dtype=np.int64)
            mg_all = np.concatenate([mg_old, mg_new])
            morder = np.argsort(mg_all, kind="stable")
            dst.create_dataset("massive_gid", data=mg_all[morder])
            for k in MASSIVE_KEYS:
                if massive_old_len and k in src:
                    old_m = src[k][...]
                elif massive:
                    sample = next(iter(massive.values()))
                    if k not in sample:
                        continue
                    old_m = np.zeros((0,) + np.asarray(sample[k]).shape,
                                     dtype=np.asarray(sample[k]).dtype)
                else:
                    continue
                if mg_new.size:
                    sample = massive[int(mg_new[0])]
                    if k in sample:
                        new_m = np.stack([massive[int(g)][k] for g in mg_new])
                    else:
                        new_m = np.full((len(mg_new),) + old_m.shape[1:],
                                        np.nan, dtype=old_m.dtype)
                else:
                    new_m = np.zeros((0,) + old_m.shape[1:], dtype=old_m.dtype)
                dst.create_dataset(k, data=np.concatenate([old_m, new_m])[morder])

        # ---- stars group: append new blocks, never reorder old ones ----
        # stars/ is a CSR-style store whose block order is the pipeline's
        # processing order, NOT the main-table row order: block i belongs to
        # halo stars/gid[i]. The previous version of this code copied old
        # block `row_idx` for merged row `row_idx` and labelled it with the
        # sorted main-table gid, which silently repaired nothing and scrambled
        # everything -- it is the same label/data mismatch that had to be
        # undone across seven snapshots with repair_stars_gid_by_pid.py.
        # Since block order carries no meaning, the safe merge is to leave the
        # old blocks and their labels untouched and append the new ones.
        if "stars" in src:
            s = src["stars"]
            old_off = np.asarray(s["offset"], dtype=np.int64)
            old_sgid = np.asarray(s["gid"], dtype=np.int64)
            n_blk_old = old_sgid.size
            n_star_old = int(old_off[-1])

            per_star, per_block = [], []
            for k in s.keys():
                if k in ("gid", "offset"):
                    continue
                (per_star if s[k].shape[0] == n_star_old else per_block).append(k)

            sfields = per_star
            cnt_new = np.array(
                [len(stars[int(g)][sfields[0]]) if int(g) in stars else 0
                 for g in new_gids], dtype=np.int64)
            new_off = np.concatenate(
                [old_off, n_star_old + np.cumsum(cnt_new)])

            grp = dst.create_group("stars")
            grp.create_dataset("gid", data=np.concatenate([old_sgid, new_gids]))
            grp.create_dataset("offset", data=new_off)
            for k in sfields:
                old_flat = np.asarray(s[k])
                parts = [old_flat]
                for g in new_gids:
                    g = int(g)
                    if g in stars:
                        parts.append(np.asarray(
                            stars[g].get(k, np.zeros(len(stars[g][sfields[0]]),
                                                    dtype=old_flat.dtype))))
                grp.create_dataset(k, data=np.concatenate(parts))
            # provenance columns the repair leaves behind: extend, don't drop
            for k in per_block:
                old_b = np.asarray(s[k])
                fill = (new_gids.astype(old_b.dtype) if k == "gid_pre_relabel"
                        else np.zeros(N_new, dtype=old_b.dtype))
                grp.create_dataset(k, data=np.concatenate([old_b, fill]))
            for k, v in s.attrs.items():
                grp.attrs[k] = v

        # ---- groups copied verbatim (dust, outside_only pre-corr rerun) ----
        for name in src.keys():
            if isinstance(src[name], h5py.Group) and name != "stars":
                src.copy(src[name], dst, name=name)

    os.replace(cat_path, bak_path)
    os.replace(tmp_path, cat_path)
    print(f"[append] DONE: {cat_path}")
    print(f"[append] original preserved at {bak_path}")
    print(f"[append] REMINDER: rerun recompute_mstars + correct_outside_stars "
          f"for snap {snap} to regenerate M_stars and the corr layer for the "
          f"{len(new_gids):,} appended rows.")


if __name__ == "__main__":
    main()
