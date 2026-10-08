#!/usr/bin/env python3
"""Read-only mass-dependent source-census coverage and native RT budgets."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'figures/halo_selection_verification_20260909'
CAT = Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc')
CHUNK = 1_000_000
LABELS = ['M200<=0', '0<M200<1e9', '1e9<=M200<1e10', '1e10<=M200<1e11',
          '1e11<=M200<1e12', '1e12<=M200<10^12.5', 'M200>=10^12.5']
EDGES = np.array([1e9, 1e10, 1e11, 1e12, 10.**12.5])


def source(path):
    stat = path.stat()
    return {'path': str(path.resolve()), 'size_bytes': stat.st_size,
            'mtime_utc': datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()}


def empty():
    return {'n': np.zeros(7, dtype=np.int64), 'intrinsic': np.zeros(7), 'escaped': np.zeros(7)}


def accumulate(acc, mass, intrinsic, escaped=None):
    assert np.all(np.isfinite(mass))
    ibin = np.where(mass > 0., np.searchsorted(EDGES, mass, side='right') + 1, 0)
    acc['n'] += np.bincount(ibin, minlength=7)
    acc['intrinsic'] += np.bincount(ibin, weights=intrinsic, minlength=7)
    if escaped is not None:
        acc['escaped'] += np.bincount(ibin, weights=escaped, minlength=7)


def serial(acc):
    return {key: array.tolist() for key, array in acc.items()}


def native_budget(snap, model):
    path = CAT / f'ion_{snap:03d}_{model}.hdf5'
    total, main, outside = empty(), empty(), empty()
    with h5py.File(path, 'r') as f:
        unit = 1.e10 / float(f.attrs['HubbleParam'])
        for start in range(0, len(f['M_200']), CHUNK):
            sl = slice(start, start + CHUNK)
            mass = np.asarray(f['M_200'][sl], dtype=np.float64) * unit
            ndot = f['Ndot_int'][sl]
            fesc = f['f_esc'][sl]
            ndout = f['Ndot_outside'][sl]
            ndout = np.where(np.isfinite(ndout) & (ndout > 0.), ndout, 0.)
            intrinsic = ndot + ndout
            valid = np.isfinite(intrinsic) & (intrinsic > 0.) & np.isfinite(fesc)
            escaped = .18 * (ndot * np.clip(fesc, 0., 1.) + ndout)
            accumulate(main, mass[valid], intrinsic[valid], escaped[valid])
        if 'outside_only' in f:
            g = f['outside_only']
            for start in range(0, len(g['M_200']), CHUNK):
                sl = slice(start, start + CHUNK)
                mass = np.asarray(g['M_200'][sl], dtype=np.float64) * unit
                intrinsic, escaped = g['Ndot_int_corr'][sl], g['Ndot_esc_corr'][sl]
                valid = np.isfinite(intrinsic) & (intrinsic > 0.) & np.isfinite(escaped)
                accumulate(outside, mass[valid], intrinsic[valid], escaped[valid])
    for key in total:
        total[key] = main[key] + outside[key]
    existing = json.loads((OUT / f'budget_ion_{snap:03d}_{model}.json').read_text())
    expected = existing['modes']['global_corrected']['all']
    for key in total:
        assert abs(float(total[key].sum()) / expected[key] - 1.) < 1.e-12
    return {'source': source(path), 'global': serial(total), 'main': serial(main), 'outside_only': serial(outside)}


def source_census(snap):
    path = CAT / f'muv_{snap:03d}.hdf5'
    masterpath = ROOT / 'simtree/above' / f'fof_subhalo_tab_{snap:03d}.hdf5'
    total = empty()
    handles = []
    with h5py.File(path, 'r') as muv:
        try:
            master = h5py.File(masterpath, 'r')
            handles.append(master)
            unit = 1.e10 / float(master['Parameters'].attrs['HubbleParam'])
            z = float(master['Header'].attrs['Redshift'])
            massds = master['Group/Group_M_Crit200']
            masspath = masterpath
            if massds.is_virtual and len(massds.virtual_sources()) == 1:
                vsource = massds.virtual_sources()[0]
                masspath = (masterpath.parent / vsource.file_name).resolve()
                actual = h5py.File(masspath, 'r')
                handles.append(actual)
                massds = actual[vsource.dset_name]
            last_gid = -1
            for start in range(0, len(muv['gid']), CHUNK):
                gids = muv['gid'][start:start+CHUNK]
                rates = muv['Ndot_bpass'][start:start+CHUNK]
                assert gids[0] > last_gid and np.all(gids[1:] > gids[:-1])
                last_gid = int(gids[-1])
                for first in range(int(gids[0]), int(gids[-1]) + 1, 2*CHUNK):
                    stop = min(first+2*CHUNK, int(gids[-1])+1)
                    lo, hi = np.searchsorted(gids, [first, stop])
                    if hi == lo:
                        continue
                    mass = np.asarray(massds[first:stop], dtype=np.float64)[gids[lo:hi]-first] * unit
                    weights = rates[lo:hi]
                    valid = np.isfinite(weights) & (weights > 0.)
                    accumulate(total, mass[valid], weights[valid])
        finally:
            for f in reversed(handles):
                f.close()
    return {'source': source(path), 'mass_source': source(masspath), 'redshift': z, 'all_positive_sources': serial(total)}


def missing_sources(snap):
    path = OUT / f'reconciliation_{snap:03d}_rt_missing.csv'
    mass, rate = [], []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            assert row['category'] == 'eligible_RT_omission'
            mass.append(float(row['M200_Msun']))
            rate.append(float(row['Ndot_bpass_fof']))
    acc = empty()
    accumulate(acc, np.asarray(mass), np.asarray(rate))
    return {'source': source(path), 'eligible_rt_omissions': serial(acc)}


def write_table(rows):
    lines = ['# Mass-dependent source coverage', '',
             'Missing rates and their denominators both use the independent MUV/BPASS source census. Native COLT photon sums are provided separately and must not be substituted into these coverage ratios.',
             'Missing objects are the independently classified eligible RT omissions; gas-poor and outside-only populations are not classified as RT omissions.', '',
             '|snapshot|z|M200 bin (Msun)|source-census N|missing N|missing count %|missing intrinsic %|native DTM catalog N|native DTM escaped rate|',
             '|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        a = row['census']['all_positive_sources']
        m = row['missing']['eligible_rt_omissions']
        n = row['native']['dtm']['global']
        for i, label in enumerate(LABELS):
            count_fraction = f"{100*m['n'][i]/a['n'][i]:.6f}" if a['n'][i] else '--'
            rate_fraction = f"{100*m['intrinsic'][i]/a['intrinsic'][i]:.6f}" if a['intrinsic'][i] else '--'
            lines.append(f"|{row['snapshot']:03d}|{row['census']['redshift']:.4f}|{label}|{a['n'][i]}|{m['n'][i]}|{count_fraction}|{rate_fraction}|{n['n'][i]}|{n['escaped'][i]:.8e}|")
    (OUT / 'mass_coverage_summary.md').write_text('\n'.join(lines) + '\n')


def main():
    rows = []
    for snap in (121, 106, 86):
        started = time.monotonic()
        row = {'snapshot': snap, 'bin_labels': LABELS, 'missing': missing_sources(snap),
               'native': {model: native_budget(snap, model) for model in ('dtm', 'dustfree')},
               'census': source_census(snap)}
        row['elapsed_seconds'] = time.monotonic() - started
        rows.append(row)
        (OUT / f'mass_coverage_{snap:03d}.json').write_text(json.dumps(row, indent=2)+'\n')
        (OUT / 'mass_coverage_all.json').write_text(json.dumps(rows, indent=2)+'\n')
        write_table(rows)
        print(f"snapshot {snap:03d} completed in {row['elapsed_seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
