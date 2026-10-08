#!/usr/bin/env python3
"""Recheck published science values before refreshing a changed file timestamp."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np

from merge_recovered_catalog import (
    _attributes_equal, _classification, _digest_values, _read_sparse_rows,
    _rows, _same, _strict_ids, dataset_digest, file_state, same_file_state,
)


def _data_digest(ds, indices=None, length=None):
    digest = hashlib.sha256()
    n = len(indices) if indices is not None else length
    for start in range(0, n, _rows(ds)):
        stop = min(n, start + _rows(ds))
        values = ds[start:stop] if indices is None else _read_sparse_rows(ds, indices[start:stop])
        _digest_values(values, digest)
    return digest.hexdigest()


def revalidate(path):
    path = Path(path)
    journal = json.loads(Path(str(path)+'.recovery-publication.json').read_text())
    current = file_state(path)
    for key in ('path', 'inode', 'size'):
        if current[key] != journal['published'][key]:
            raise ValueError(f'File identity changed beyond timestamp: {key}')
    recovered = Path(journal['inputs']['recovered']['path'])
    recovered_state = file_state(recovered)
    if not same_file_state(recovered_state, journal['inputs']['recovered']):
        raise ValueError('Recovery reference changed')
    checked = []
    with h5py.File(path, 'r') as f, h5py.File(recovered, 'r') as r:
        if _classification(f) != journal['classes'] or not _attributes_equal(f, r):
            raise ValueError('Published schema or root attributes changed')
        positions, retained = {}, {}
        for kind, key in [('main', 'gid'), ('massive', 'massive_gid')]:
            if key not in f:
                continue
            full, added = _strict_ids(f[key], key), _strict_ids(r[key], key)
            pos = np.searchsorted(full, added)
            if np.any(pos >= len(full)) or not np.array_equal(full[pos], added):
                raise ValueError(f'Recovered membership changed: {key}')
            keep = np.ones(len(full), dtype=bool)
            keep[pos] = False
            positions[kind], retained[kind] = pos, np.flatnonzero(keep)
        if len(retained['main']) != journal['original_rows'] or len(f['gid']) != journal['final_rows']:
            raise ValueError('Published row counts changed')
        for name, expected in journal['original_dataset_sha256'].items():
            key = name.lstrip('/').split('/')[0]
            kind = journal['classes'][key]
            ds = f[name]
            if kind in ('main', 'massive'):
                actual = _data_digest(ds, retained[kind])
            elif kind == 'stars':
                old_length = len(ds) - len(r[name]) + int(name.endswith('/offset'))
                actual = _data_digest(ds, length=old_length)
            else:
                actual = dataset_digest(ds)
            if actual != expected:
                raise ValueError(f'Original values changed: {name}')
            checked.append(name)
            print(f'[RECHECK] {name}', flush=True)
        for name, kind in journal['classes'].items():
            if kind in ('main', 'massive'):
                if not _attributes_equal(f[name], r[name]) or f[name].dtype != r[name].dtype:
                    raise ValueError(f'Recovered field metadata changed: {name}')
                for start in range(0, len(r[name]), _rows(r[name])):
                    rows = positions[kind][start:start+_rows(r[name])]
                    if not _same(_read_sparse_rows(f[name], rows), r[name][start:start+len(rows)]):
                        raise ValueError(f'Recovered values changed: {name}')
            elif kind == 'stars':
                if not _attributes_equal(f[name], r[name]) or set(f[name]) != set(r[name]):
                    raise ValueError('Stellar group schema changed')
                for field, ds in r[name].items():
                    current_ds = f[name][field]
                    if not _attributes_equal(current_ds, ds) or current_ds.dtype != ds.dtype:
                        raise ValueError(f'Stellar field metadata changed: {field}')
                    skip = int(field == 'offset')
                    old_length = len(current_ds) - len(ds) + skip
                    shift = int(current_ds[old_length-1]) if skip else 0
                    for start in range(skip, len(ds), _rows(ds)):
                        expect = ds[start:start+_rows(ds)]
                        if skip:
                            expect = expect + shift
                        at = old_length + start - skip
                        if not _same(current_ds[at:at+len(expect)], expect):
                            raise ValueError(f'Recovered stellar values changed: {field}')
            elif name in r:
                if not _attributes_equal(f[name], r[name]):
                    raise ValueError(f'Copied metadata changed: {name}')
    if file_state(path) != current or file_state(recovered) != recovered_state:
        raise RuntimeError('Input changed during content revalidation')
    return dict(validated=True, checked_unix=time.time(),
                originally_published=journal['published'], published=current,
                recovered=recovered_state, original_datasets_checked=checked,
                recovered_rows=journal['recovered_rows'])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--file', type=Path, required=True)
    ap.add_argument('--campaign', type=Path, required=True)
    args = ap.parse_args()
    report = revalidate(args.file)
    dest = args.campaign/(args.file.name+'.revalidation.json')
    dest.write_text(json.dumps(report, indent=2)+'\n')
    checkpoint = args.campaign/'publication.json'
    publication = json.loads(checkpoint.read_text())
    entry = next(r for r in publication['files'] if r['name'] == args.file.name)
    entry['identity_before_revalidation'] = entry['published']
    entry['published'] = report['published']
    entry['content_revalidation'] = str(dest)
    temp = checkpoint.with_suffix('.tmp')
    temp.write_text(json.dumps(publication, indent=2)+'\n')
    temp.replace(checkpoint)
    print(json.dumps(dict(validated=True, report=str(dest))), flush=True)


if __name__ == '__main__':
    main()
