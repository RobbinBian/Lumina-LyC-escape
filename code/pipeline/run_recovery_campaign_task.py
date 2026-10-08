"""Run one isolated recovery task and require complete two-model partials."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import h5py
import numpy as np

from prepare_rt_recovery import identity


def pipeline_command(manifest, task, python=sys.executable):
    home, storage = Path(manifest['campaign']), Path(manifest['storage'])
    return [python, '-u', manifest['pipeline'], '--snap', str(task['snap']), '--dtm', 'both',
            '--gid-file', task['gid_file'], '--task-id', str(task['index']),
            '--n-parallel', str(task['n_parallel']), '--prescreen-batch-size', '1',
            '--checkpoint-every', str(task['checkpoint_every']), '--batch-size', '0',
            '--simpath', manifest['simpath'], '--colt-exe', manifest['colt_exe'],
            '--tables-dir', str(home / 'tables'), '--catalogs-dir', str(storage / 'catalogs'),
            '--ics-dir', str(storage / 'ics' / f'task_{task["index"]:04d}'),
            '--output-dir', str(storage / 'output' / f'task_{task["index"]:04d}'),
            '--config-dir', str(storage / 'configs' / f'task_{task["index"]:04d}')]


def validate_partials(catalogs, task):
    expected = np.sort(np.asarray(task['gids'], dtype=np.int64))
    report = {}
    for model in ('dtm', 'dustfree'):
        folder = Path(catalogs) / f'partial_snap{task["snap"]:03d}_{model}'
        stem = f'partial_{task["index"]:04d}'
        files = sorted(folder.glob(stem + '_*.hdf5'))
        if (folder / (stem + '.hdf5')).exists():
            files.append(folder / (stem + '.hdf5'))
        rows, massive_count, star_count = [], 0, 0
        for path in files:
            with h5py.File(path, 'r') as f:
                gid = np.asarray(f['gid'], dtype=np.int64)
                rows.extend(gid.tolist())
                ndot = np.asarray(f['Ndot_int'])
                if ndot.shape != gid.shape or not np.isfinite(ndot).all() or np.any(ndot <= 0):
                    raise ValueError(f'Invalid photon rate: {path}')
                source = np.asarray(f['f_src'])
                if source.shape != gid.shape or not np.isfinite(source).all() or np.any(source <= 0):
                    raise ValueError(f'Invalid emitted packet weight: {path}')
                # Native COLT estimates are normalized to the expected source
                # rate, so the sampled source weight is not exactly unity.
                tolerance = 1e-8 * np.maximum(1., source)
                accounted = np.zeros_like(source)
                for key in ('f_esc', 'f_HI', 'f_HeI', 'f_HeII', 'f_abs'):
                    value = np.asarray(f[key])
                    if value.shape != gid.shape or not np.isfinite(value).all() or np.any((value < -tolerance) | (value > source + tolerance)):
                        raise ValueError(f'Invalid {key}: {path}')
                    accounted += value
                if not np.allclose(accounted, source, rtol=1e-8, atol=1e-8):
                    raise ValueError(f'Photon packet weights do not close: {path}')
                if 'stars' not in f:
                    raise ValueError(f'Missing stellar output: {path}')
                sg, offsets = np.asarray(f['stars/gid']), np.asarray(f['stars/offset'])
                if not np.array_equal(np.sort(sg), np.sort(gid)):
                    raise ValueError(f'Incomplete stellar halo indices: {path}')
                if len(offsets) != len(sg) + 1 or offsets[0] != 0 or np.any(np.diff(offsets) <= 0):
                    raise ValueError(f'Invalid stellar offsets: {path}')
                for key, ds in f['stars'].items():
                    if key not in ('gid', 'offset') and len(ds) != offsets[-1]:
                        raise ValueError(f'Invalid stellar field length: {path}:{key}')
                for key in ('Ndot_int', 'Ndot_esc'):
                    values = np.asarray(f['stars'][key])
                    if not np.isfinite(values).all() or np.any(values < 0):
                        raise ValueError(f'Invalid stellar photon rate: {path}:{key}')
                star_count += int(offsets[-1])
                if 'massive_gid' in f:
                    mg = np.asarray(f['massive_gid'])
                    if not np.isin(mg, gid).all() or len(np.unique(mg)) != len(mg):
                        raise ValueError(f'Invalid massive indices: {path}')
                    for key in ('bin_Ndot', 'bin_f_esc', 'map', 'mu', 'radial_avg'):
                        values = np.asarray(f[key])
                        if len(values) != len(mg) or not np.isfinite(values).all():
                            raise ValueError(f'Invalid detailed output: {path}:{key}')
                    massive_count += len(mg)
        actual = np.sort(np.asarray(rows, dtype=np.int64))
        if not np.array_equal(actual, expected):
            missing = np.setdiff1d(expected, actual)
            raise ValueError(f'{model}: incomplete or duplicate coverage; expected {len(expected)}, got {len(actual)}, missing {missing[:10].tolist()}')
        if task['group'] == 'pilot_massive' and massive_count != len(expected):
            raise ValueError(f'{model}: massive pilot lacks detailed output')
        report[model] = dict(halos=len(actual), massive_halos=massive_count,
                             stars=star_count, files=[str(p) for p in files])
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    ap.add_argument('--task-index', type=int, required=True)
    ap.add_argument('--validate-only', action='store_true')
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.task_index < 0 or args.task_index >= len(manifest['tasks']):
        ap.error('Task index outside manifest')
    task = manifest['tasks'][args.task_index]
    if task['index'] != args.task_index:
        raise ValueError('Manifest task index mismatch')
    if hashlib.sha256(Path(task['gid_file']).read_bytes()).hexdigest() != task['gid_sha256']:
        raise ValueError('Task GID file changed since preparation')
    if not np.array_equal(np.load(task['gid_file']), task['gids']):
        raise ValueError('Task GID file differs from manifest')
    output = Path(manifest['campaign']) / 'validation' / f'task_{task["index"]:04d}.json'
    result = dict(task_index=task['index'], snap=task['snap'], group=task['group'],
                  expected_halos=len(task['gids']), started_utc=datetime.now(timezone.utc).isoformat())
    try:
        if not args.validate_only:
            for before in manifest['runtime_assets']:
                if identity(before['path']) != before:
                    raise ValueError(f'Runtime input changed: {before["path"]}')
            if shutil.disk_usage(manifest['storage']).free < 40 * 1024**3:
                raise RuntimeError('Recovery storage has less than 40 GiB free')
            cmd = pipeline_command(manifest, task)
            print('[RECOVERY]', json.dumps(dict(task=task, command=cmd)), flush=True)
            subprocess.run(cmd, check=True)
        result['models'] = validate_partials(Path(manifest['storage']) / 'catalogs', task)
        result['status'] = 'validated'
    except Exception as exc:
        result.update(status='failed', error=str(exc))
        raise
    finally:
        result['finished_utc'] = datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(result, indent=2) + '\n')
        print('[RECOVERY RESULT]', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
