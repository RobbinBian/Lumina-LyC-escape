"""Revalidate completed partials and prepare a missing-only recovery campaign."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from prepare_rt_recovery import identity
from run_recovery_campaign_task import validate_partials


def available_gids(catalogs, task, model):
    folder = Path(catalogs) / f'partial_snap{task["snap"]:03d}_{model}'
    stem = f'partial_{task["index"]:04d}'
    paths = sorted(folder.glob(stem + '_*.hdf5'))
    if (folder / (stem + '.hdf5')).exists():
        paths.append(folder / (stem + '.hdf5'))
    rows = []
    for path in paths:
        with h5py.File(path, 'r') as f:
            rows.extend(np.asarray(f['gid'], dtype=np.int64).tolist())
    gids = np.sort(np.asarray(rows, dtype=np.int64))
    if len(np.unique(gids)) != len(gids) or not np.isin(gids, task['gids']).all():
        raise ValueError(f'Duplicate or foreign recovery rows: task {task["index"]}, {model}')
    return gids


def audit_campaign(manifest):
    reports, missing = [], {}
    catalogs = Path(manifest['storage']) / 'catalogs'
    for task in manifest['tasks']:
        dtm = available_gids(catalogs, task, 'dtm')
        dustfree = available_gids(catalogs, task, 'dustfree')
        if not np.array_equal(dtm, dustfree):
            raise ValueError(f'One-model-only results require separate repair: task {task["index"]}')
        absent = np.setdiff1d(task['gids'], dtm).tolist()
        present_task = dict(task, gids=dtm.tolist())
        validated = validate_partials(catalogs, present_task)
        reports.append(dict(task_index=task['index'], snap=task['snap'],
                            expected_halos=len(task['gids']), available_halos=len(dtm),
                            missing_gids=absent, models=validated,
                            status='complete' if not absent else 'partial'))
        missing.setdefault(task['snap'], []).extend(absent)
        if len(reports) % 50 == 0:
            print(f'Audited {len(reports)}/{len(manifest["tasks"])} tasks', flush=True)
    return reports, {s: sorted(g) for s, g in missing.items() if g}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--parent', type=Path, required=True)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--storage', type=Path, required=True)
    args = ap.parse_args()
    original = json.loads(args.parent.read_text())
    for before in original['input_catalogues']:
        if identity(before['path']) != before:
            raise ValueError(f'Production catalogue changed: {before["path"]}')
    if args.campaign.exists() or args.storage.exists():
        raise FileExistsError('Retry paths must be new; original results are never overwritten')
    reports, missing = audit_campaign(original)
    args.campaign.mkdir(parents=True)
    args.storage.mkdir(parents=True)
    for name in ('tables', 'tasks', 'logs', 'validation'):
        (args.campaign / name).mkdir()
    tasks = []
    for snap, gids in sorted(missing.items()):
        ids = np.asarray(gids, dtype=np.int64)
        np.save(args.campaign / 'tables' / f'runlist_snap{snap:03d}.npy', ids)
        path = args.campaign / 'tasks' / f'task_{len(tasks):04d}.npy'
        np.save(path, ids)
        tasks.append(dict(index=len(tasks), snap=snap, gids=gids, group='retry',
                          n_parallel=1, checkpoint_every=1, gid_file=str(path.resolve()),
                          gid_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    assets = {item['path'] for item in original['runtime_assets']}
    assets.update(str(Path(__file__).with_name(name).resolve()) for name in
                  ('run_colt.py', 'build_ics.py', 'merge_catalog.py', 'prepare_rt_recovery_retry.py'))
    manifest = dict(original, campaign=str(args.campaign.resolve()), storage=str(args.storage.resolve()),
                    created_utc=datetime.now(timezone.utc).isoformat(), parent_manifest=str(args.parent.resolve()),
                    tasks=tasks, total_halos=sum(len(g) for g in missing.values()),
                    counts_by_snapshot={str(s): len(g) for s, g in missing.items()},
                    runtime_assets=[identity(p) for p in sorted(assets)])
    audit = dict(created_utc=manifest['created_utc'], original_targets=original['total_halos'],
                 available_halos=sum(r['available_halos'] for r in reports),
                 missing_halos=manifest['total_halos'], reports=reports,
                 validation='native packet closure against f_src; no values rescaled or clipped')
    (args.campaign / 'parent_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (args.campaign / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({k: v for k, v in audit.items() if k != 'reports'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
