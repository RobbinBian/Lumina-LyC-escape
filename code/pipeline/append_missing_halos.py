#!/usr/bin/env python3
"""
Append missing halos from retry partial files to the backup catalog.

For each catalog (DTM, dustfree):
  1. Read backup catalog (ion_121_{label}.hdf5.bak)  - has N_orig halos with stars
  2. Read retry partial files (partial_0000..0049/0099)  - has N_new halos
  3. Identify gids in retry NOT in backup
  4. Write merged catalog to ion_121_{label}.hdf5

Handles stars offset recalculation correctly.
"""

import os, sys, glob
import numpy as np
import h5py
import hdf5plugin  # noqa

CATALOGS_DIR = "/orcd/pool/008/yuanbian/LyC/catalogs"

SCALAR_KEYS = ['f_esc', 'f_abs', 'f_HI', 'f_HeI', 'f_HeII',
               'f_esc_HI', 'f_esc_HeI', 'f_esc_HeII',
               'f_src', 'l_abs', 'L_int', 'Ndot_int',
               'L_flag', 'L_hat']

STARS_KEYS = ['Ndot_esc', 'Ndot_int', 'Ndot_src', 'age_star',
              'm_init_star', 'particle_ids']

def append_catalog(label, partial_dir, max_task_id):
    bak_path = os.path.join(CATALOGS_DIR, f"ion_121_{label}.hdf5.bak")
    out_path = os.path.join(CATALOGS_DIR, f"ion_121_{label}.hdf5")

    print(f"\n=== {label.upper()} ===")

    # --- Load backup gid set ---
    print(f"Reading backup: {bak_path}")
    with h5py.File(bak_path, 'r') as bak:
        bak_gids = bak['gid'][:]
    bak_gid_set = set(bak_gids.tolist())
    print(f"  Backup: {len(bak_gids):,} halos")

    # --- Load new halos from retry partials ---
    new_data = {k: [] for k in SCALAR_KEYS + ['gid']}
    new_massive = []
    new_stars_gid = []
    new_stars_Ndot_esc = []
    new_stars_Ndot_int = []
    new_stars_Ndot_src = []
    new_stars_age = []
    new_stars_minit = []
    new_stars_pids = []
    new_stars_offset = []  # per-halo [start, end] -> rebuilt as cumulative
    n_stars_so_far = 0

    for tid in range(max_task_id + 1):
        f = os.path.join(partial_dir, f"partial_{tid:04d}.hdf5")
        if not os.path.exists(f):
            continue
        with h5py.File(f, 'r') as hf:
            gids = hf['gid'][:]
            for i, g in enumerate(gids):
                if int(g) in bak_gid_set:
                    continue  # already in backup
                new_data['gid'].append(int(g))
                for k in SCALAR_KEYS:
                    if k in hf:
                        val = hf[k][i] if hf[k].ndim == 1 else hf[k][i, :]
                        new_data[k].append(val)

                # Stars
                if 'stars' in hf:
                    off = hf['stars/offset'][:]
                    s0 = int(off[i])
                    s1 = int(off[i + 1])
                    n_stars = s1 - s0
                    if n_stars > 0:
                        new_stars_gid.append(int(g))
                        new_stars_offset.append(n_stars_so_far)
                        for sk in STARS_KEYS:
                            key = f'stars/{sk}'
                            if key in hf:
                                chunk = hf[key][s0:s1]
                                locals_map = {
                                    'Ndot_esc': new_stars_Ndot_esc,
                                    'Ndot_int': new_stars_Ndot_int,
                                    'Ndot_src': new_stars_Ndot_src,
                                    'age_star': new_stars_age,
                                    'm_init_star': new_stars_minit,
                                    'particle_ids': new_stars_pids,
                                }
                                locals_map[sk].append(chunk)
                        n_stars_so_far += n_stars

    n_new = len(new_data['gid'])
    print(f"  New halos from retry: {n_new:,}")
    if n_new == 0:
        print("  Nothing to add. Restoring backup.")
        import shutil
        shutil.copy2(bak_path, out_path)
        return

    # --- Merge and write ---
    print(f"  Writing merged catalog to {out_path}")
    import shutil
    shutil.copy2(bak_path, out_path)  # start from backup

    with h5py.File(out_path, 'a') as out:
        n_orig = len(out['gid'][:])

        # Append scalar fields
        for k in ['gid'] + SCALAR_KEYS:
            if k not in new_data or not new_data[k]:
                continue
            if k not in out:
                continue
            arr = np.array(new_data[k])
            old = out[k][:]
            merged = np.concatenate([old, arr])
            del out[k]
            out.create_dataset(k, data=merged, compression='lzf')

        # Append stars
        if new_stars_gid:
            n_new_stars = n_stars_so_far
            print(f"  Appending stars for {len(new_stars_gid):,} halos ({n_new_stars:,} particles)")
            sg = out['stars']
            old_gid = sg['gid'][:]
            old_off = sg['offset'][:]
            n_old_stars = int(old_off[-1])

            # New offset array: shift new offsets by n_old_stars
            new_off_arr = np.array(new_stars_offset + [n_stars_so_far], dtype=np.int64) + n_old_stars
            merged_gid = np.concatenate([old_gid, np.array(new_stars_gid, dtype=np.int64)])
            merged_off = np.concatenate([old_off, new_off_arr[1:]])  # skip duplicate 0

            del sg['gid']; sg.create_dataset('gid', data=merged_gid, compression='lzf')
            del sg['offset']; sg.create_dataset('offset', data=merged_off, compression='lzf')

            star_map = {
                'Ndot_esc': new_stars_Ndot_esc,
                'Ndot_int': new_stars_Ndot_int,
                'Ndot_src': new_stars_Ndot_src,
                'age_star': new_stars_age,
                'm_init_star': new_stars_minit,
                'particle_ids': new_stars_pids,
            }
            for sk, chunks in star_map.items():
                if not chunks or f'stars/{sk}' not in out:
                    continue
                old_arr = out[f'stars/{sk}'][:]
                new_arr = np.concatenate(chunks)
                merged_arr = np.concatenate([old_arr, new_arr])
                del out[f'stars/{sk}']
                out[f'stars'].create_dataset(sk, data=merged_arr, compression='lzf')

    # Verify
    with h5py.File(out_path, 'r') as out:
        n_final = len(out['gid'][:])
    print(f"  Final: {n_final:,} halos (orig {len(bak_gids):,} + new {n_new:,})")


if __name__ == '__main__':
    append_catalog(
        'dtm',
        os.path.join(CATALOGS_DIR, 'partial_snap121_dtm'),
        max_task_id=49
    )
    append_catalog(
        'dustfree',
        os.path.join(CATALOGS_DIR, 'partial_snap121_dustfree'),
        max_task_id=99
    )
    print("\nDone.")
