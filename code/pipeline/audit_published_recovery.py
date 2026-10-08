#!/usr/bin/env python3
"""Read-only membership and independent BPASS coverage audit after publication."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np

from merge_recovered_catalog import file_state, same_file_state
from prepare_rt_recovery import identity


def contains(sorted_ids, values):
    pos = np.searchsorted(sorted_ids, values)
    match = pos < len(sorted_ids)
    match[match] = sorted_ids[pos[match]] == values[match]
    return match


def coverage(host, photons, main, outer, eligible):
    for label, ids in [('source census', host), ('main RT', main), ('outer', outer)]:
        if ids.ndim != 1 or np.any(ids < 0) or np.any(ids[1:] <= ids[:-1]):
            raise ValueError(f'Invalid or duplicate {label} IDs')
    if photons.shape != host.shape or not np.isfinite(photons).all() or np.any(photons < 0):
        raise ValueError('Invalid independent source rates')
    if contains(main, outer).any():
        raise ValueError('Main and outer populations overlap')
    if not contains(host, main).all() or not contains(host, outer).all():
        raise ValueError('Catalogue contains hosts absent from source census')
    missing = ~(contains(main, host) | contains(outer, host))
    total = float(np.sum(photons, dtype=np.float64))
    if total <= 0:
        raise ValueError('Empty intrinsic photon budget')
    absent = float(np.sum(photons[missing], dtype=np.float64))
    return dict(N_RT=len(main), N_out=len(outer),
                N_miss=int(np.count_nonzero(~contains(main, eligible))),
                uncovered_source_hosts=int(np.count_nonzero(missing)),
                all_source_Ndot_bpass=total, missing_Ndot_bpass=absent,
                F_miss_int_percent=100*absent/total), missing


def high_mass_coverage(root, snap, host, photons, missing):
    gids = []
    path = root/f'simtree/above/fof_subhalo_tab_{snap:03d}.hdf5'
    with h5py.File(path, 'r') as f:
        ds = f['Group/Group_M_Crit200']
        h = float(f['Header'].attrs.get('HubbleParam', 0.6766))
        for lo in range(0, len(ds), 4_000_000):
            mass = ds[lo:lo+4_000_000].astype(np.float64)*1e10/h
            gids.append(np.flatnonzero(mass >= 10**12.5) + lo)
    gids = np.concatenate(gids)
    gids = gids[contains(host, gids)]
    rows = np.searchsorted(host, gids)
    total = float(np.sum(photons[rows], dtype=np.float64))
    absent = float(np.sum(photons[rows][missing[rows]], dtype=np.float64))
    return dict(threshold_M200_Msun=10**12.5, source_hosts=len(rows),
                missing_hosts=int(np.count_nonzero(missing[rows])),
                F_miss_int_percent=100*absent/total if total else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--catalogs', type=Path, required=True)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--parent', type=Path, required=True)
    args = ap.parse_args()
    publication = json.loads((args.campaign/'publication.json').read_text())
    if publication['status'] != 'complete':
        raise RuntimeError('Publication must finish before auditing')
    parent = json.loads(args.parent.read_text())
    published = {r['name']: r for r in publication['files']}
    expected = {Path(r['path']).name: r for r in parent['input_catalogues']}
    snaps = sorted({int(name.split('_')[1]) for name in expected})
    old_audit = args.root/'figures/halo_selection_verification_20260909'
    out = args.campaign/'coverage'
    out.mkdir(exist_ok=True)
    report = dict(status='auditing', snapshots=[], definitions=dict(
        N_miss='Previously particle-audited RT-eligible omissions still absent from main RT',
        F_miss_int_percent='100 * independent MUV/BPASS rate of all hosts absent from main and outside_only / rate of all MUV hosts'))
    for snap in snaps:
        muv = args.catalogs/f'muv_{snap:03d}.hdf5'
        muv_state = file_state(muv)
        with h5py.File(muv, 'r') as f:
            host, photons = f['gid'][:], f['Ndot_bpass'][:]
            z = float(f.attrs['Redshift'])
        eligible = np.load(old_audit/f'reconciliation_{snap:03d}_rt_missing.npy')
        counts = []
        reference = None
        for model in ('dtm', 'dustfree'):
            path = args.catalogs/f'ion_{snap:03d}_{model}.hdf5'
            before = file_state(path)
            if path.name in published:
                record = published[path.name]
                if not same_file_state(before, record['published']):
                    raise RuntimeError(f'Published file changed: {path}')
                journal = json.loads(Path(str(path)+'.recovery-publication.json').read_text())
                if journal['backup_policy'] != 'none' or journal['rollback'] is not None:
                    raise RuntimeError(f'Unexpected retained-backup policy: {path}')
                for alias in journal['published_aliases']:
                    if not Path(alias['path']).samefile(path):
                        raise RuntimeError(f'Broken published hardlink: {alias}')
                if record['added_rows'] != len(eligible):
                    raise RuntimeError(f'Recovery row count mismatch: {path}')
            elif identity(path) != expected[path.name]:
                raise RuntimeError(f'Unmodified catalogue changed: {path}')
            with h5py.File(path, 'r') as f:
                main_ids = f['gid'][:]
                outer = np.sort(f['outside_only/gid'][:])
            stats, missing = coverage(host, photons, main_ids, outer, eligible)
            if stats['N_miss']:
                raise RuntimeError(f'Eligible RT halos still missing: {path}')
            if reference is not None:
                if not np.array_equal(main_ids, reference[0]) or not np.array_equal(outer, reference[1]):
                    raise RuntimeError(f'Dust model memberships differ: {snap}')
            else:
                reference = main_ids, outer
            if file_state(path) != before:
                raise RuntimeError(f'Catalogue changed during audit: {path}')
            counts.append(stats)
        if counts[0] != counts[1] or file_state(muv) != muv_state:
            raise RuntimeError(f'Inconsistent coverage inputs: {snap}')
        row = dict(snap=snap, redshift=z, recovered_halos=len(eligible), **counts[0])
        row['high_mass'] = high_mass_coverage(args.root, snap, host, photons, missing)
        np.savez_compressed(out/f'uncovered_{snap:03d}.npz', gid=host[missing], Ndot_bpass=photons[missing])
        report['snapshots'].append(row)
        (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(row), flush=True)
    recovered = sum(r['recovered_halos'] for r in report['snapshots'])
    if 2*recovered != publication['added_model_rows']:
        raise RuntimeError('Total recovered model-row mismatch')
    report.update(status='complete', recovered_halos=recovered,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
