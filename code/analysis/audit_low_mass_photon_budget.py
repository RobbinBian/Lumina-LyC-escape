#!/usr/bin/env python3
"""Read-only, chunked audit of low-M200 contributions to current LyC catalogs.

Global convention follows plot_global_emissivity_overview.py: main intrinsic
= Ndot_int + positive finite Ndot_outside; main escaped = .18 *
(Ndot_int * clip(f_esc, 0, 1) + Ndot_outside). outside_only uses the stored
Ndot_int_corr and Ndot_esc_corr without another .18 factor.
Mass-cut sensitivity is not a numerical-convergence test.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import h5py
import numpy as np

CHUNK = 1_000_000
CLOUD = 0.18
LIMIT = 1.e9
CATEGORIES = ('all', 'positive_below_1e9', 'nonpositive', 'nonfinite', 'atleast_1e9')


def empty():
    return {name: {'n': 0, 'intrinsic': 0., 'escaped': 0.} for name in CATEGORIES}


def masks(mass):
    finite = np.isfinite(mass)
    return {'all': np.ones(len(mass), dtype=bool),
            'positive_below_1e9': finite & (mass > 0.) & (mass < LIMIT),
            'nonpositive': finite & (mass <= 0.),
            'nonfinite': ~finite,
            'atleast_1e9': finite & (mass >= LIMIT)}


def add(accum, mass, intrinsic, escaped, valid):
    for key, mask in masks(mass).items():
        take = mask & valid
        accum[key]['n'] += int(np.count_nonzero(take))
        accum[key]['intrinsic'] += float(np.sum(intrinsic[take], dtype=np.float64))
        accum[key]['escaped'] += float(np.sum(escaped[take], dtype=np.float64))


def decorate(accum):
    for row in accum.values():
        for quantity in ('n', 'intrinsic', 'escaped'):
            row[quantity + '_fraction'] = row[quantity] / accum['all'][quantity] if accum['all'][quantity] else None
    return accum


def read_file(path):
    started = time.monotonic()
    stat = path.stat()
    modes = {key: empty() for key in ('main_uncorrected', 'main_corrected', 'outside_only', 'global_corrected')}
    counts = {name: 0 for name in CATEGORIES}
    diagnostics = {'negative_main_intrinsic_rows': 0, 'fesc_outside_0_1_rows': 0,
                   'nonfinite_fesc_rows': 0, 'invalid_main_corrected_rows': 0,
                   'negative_or_nonfinite_outside_rows': 0,
                   'outside_correction_max_relative_error': 0.}
    with h5py.File(path, 'r') as handle:
        z = float(handle.attrs['Redshift'])
        mass_unit = 1.e10 / float(handle.attrs.get('HubbleParam', 1.))
        nmain = len(handle['M_200'])
        for start in range(0, nmain, CHUNK):
            stop = min(nmain, start + CHUNK)
            mass = np.asarray(handle['M_200'][start:stop], dtype=np.float64) * mass_unit
            ndot = np.asarray(handle['Ndot_int'][start:stop], dtype=np.float64)
            fesc = np.asarray(handle['f_esc'][start:stop], dtype=np.float64)
            ndout = np.asarray(handle['Ndot_outside'][start:stop], dtype=np.float64) if 'Ndot_outside' in handle else np.zeros_like(ndot)
            for key, mask in masks(mass).items():
                counts[key] += int(np.count_nonzero(mask))
            diagnostics['negative_main_intrinsic_rows'] += int(np.count_nonzero(ndot < 0.))
            diagnostics['fesc_outside_0_1_rows'] += int(np.count_nonzero(np.isfinite(fesc) & ((fesc < 0.) | (fesc > 1.))))
            diagnostics['nonfinite_fesc_rows'] += int(np.count_nonzero(~np.isfinite(fesc)))
            diagnostics['negative_or_nonfinite_outside_rows'] += int(np.count_nonzero(~np.isfinite(ndout) | (ndout < 0.)))
            ndout = np.where(np.isfinite(ndout) & (ndout > 0.), ndout, 0.)
            rawvalid = np.isfinite(ndot) & (ndot > 0.) & np.isfinite(fesc)
            rawesc = CLOUD * ndot * np.clip(fesc, 0., 1.)
            add(modes['main_uncorrected'], mass, ndot, rawesc, rawvalid)
            total = ndot + ndout
            valid = np.isfinite(total) & (total > 0.) & np.isfinite(fesc)
            diagnostics['invalid_main_corrected_rows'] += int(np.count_nonzero(~valid))
            esc = CLOUD * (ndot * np.clip(fesc, 0., 1.) + ndout)
            add(modes['main_corrected'], mass, total, esc, valid)
        noutside = 0
        if 'outside_only' in handle:
            oo = handle['outside_only']
            noutside = len(oo['M_200'])
            for start in range(0, noutside, CHUNK):
                stop = min(noutside, start + CHUNK)
                mass = np.asarray(oo['M_200'][start:stop], dtype=np.float64) * mass_unit
                ndot = np.asarray(oo['Ndot_int_corr'][start:stop], dtype=np.float64)
                esc = np.asarray(oo['Ndot_esc_corr'][start:stop], dtype=np.float64)
                valid = np.isfinite(ndot) & (ndot > 0.) & np.isfinite(esc)
                if np.any(valid):
                    err = np.max(np.abs(esc[valid] / (CLOUD * ndot[valid]) - 1.))
                    diagnostics['outside_correction_max_relative_error'] = max(float(err), diagnostics['outside_correction_max_relative_error'])
                add(modes['outside_only'], mass, ndot, esc, valid)
    for cat in CATEGORIES:
        for quantity in ('n', 'intrinsic', 'escaped'):
            modes['global_corrected'][cat][quantity] = modes['main_corrected'][cat][quantity] + modes['outside_only'][cat][quantity]
    elapsed = time.monotonic() - started
    return {'source': str(path.resolve()), 'mtime_utc': datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            'size_bytes': stat.st_size, 'snapshot': int(path.name.split('_')[1]),
            'model': path.name.split('_')[2].split('.')[0], 'redshift': z,
            'mass_threshold_msun': LIMIT, 'cloud_escape_fraction': CLOUD,
            'n_main_rows': nmain, 'n_outside_only_rows': noutside,
            'main_mass_counts_all_rows': counts,
            'main_low_mass_number_fraction_all_rows': counts['positive_below_1e9'] / nmain,
            'modes': {key: decorate(value) for key, value in modes.items()},
            'diagnostics': diagnostics, 'elapsed_seconds': elapsed,
            'scalar_rows_per_second': (nmain + noutside) / elapsed}


def write_summary(results, path):
    lines = ['# Current catalog low-mass photon budget audit', '',
             'Mass is M_200 * 1e10 / HubbleParam in Msun; low mass means 0 < M_200 < 1e9 Msun.',
             'Global totals include the main-row outside-source correction and outside_only objects.',
             'These fractions measure sensitivity to an imposed mass cut, not numerical convergence.', '',
             '|model|snap|z|N main|main low %|global intrinsic low %|global escaped low %|global escaped nonpositive mass %|raw main intrinsic low %|raw main escaped low %|',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for result in results:
        glob = result['modes']['global_corrected']
        raw = result['modes']['main_uncorrected']['positive_below_1e9']
        low = glob['positive_below_1e9']
        lines.append(f"|{result['model']}|{result['snapshot']:03d}|{result['redshift']:.4f}|{result['n_main_rows']}|{100 * result['main_low_mass_number_fraction_all_rows']:.6f}|{100 * low['intrinsic_fraction']:.6f}|{100 * low['escaped_fraction']:.6f}|{100 * glob['nonpositive']['escaped_fraction']:.6f}|{100 * raw['intrinsic_fraction']:.6f}|{100 * raw['escaped_fraction']:.6f}|")
    path.write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog-dir', type=Path, default=Path('/orcd/pool/008/yuanbian/LyC/catalogs_newgc'))
    parser.add_argument('--output-dir', type=Path, default=Path('figures/halo_selection_verification_20260909'))
    parser.add_argument('--snapshots', nargs='+', type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.catalog_dir.glob('ion_*_dtm.hdf5')) + sorted(args.catalog_dir.glob('ion_*_dustfree.hdf5'))
    if args.snapshots:
        paths = [path for path in paths if int(path.name.split('_')[1]) in args.snapshots]
    results = []
    for path in paths:
        result = read_file(path)
        results.append(result)
        (args.output_dir / f'budget_{path.stem}.json').write_text(json.dumps(result, indent=2) + '\n')
        (args.output_dir / 'budget_all.json').write_text(json.dumps(results, indent=2) + '\n')
        write_summary(results, args.output_dir / 'budget_summary.md')
        low = result['modes']['global_corrected']['positive_below_1e9']
        print(f"{path.name} z={result['redshift']:.4f} N={result['n_main_rows']:,} low_count={100 * result['main_low_mass_number_fraction_all_rows']:.4f}% int={100 * low['intrinsic_fraction']:.4f}% esc={100 * low['escaped_fraction']:.4f}% time={result['elapsed_seconds']:.1f}s", flush=True)


if __name__ == '__main__':
    main()
