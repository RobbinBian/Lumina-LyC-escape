"""Serially build and publish recovery catalogues with an explicit backup policy."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

import h5py

from merge_recovered_catalog import build, publish, file_state, same_file_state
from prepare_rt_recovery import identity


def write_report(path, report):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(report, indent=2) + '\n')
    temp.replace(path)


def existing_aliases(original):
    alias = original.parent.parent/'catalogs'/original.name
    if alias.is_symlink() or (alias.exists() and not alias.samefile(original)):
        raise ValueError(f'Production alias mismatch: {alias}')
    return [alias] if alias.exists() else []


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--storage', type=Path, required=True)
    ap.add_argument('--parent', type=Path, required=True)
    backup_mode = ap.add_mutually_exclusive_group(required=True)
    backup_mode.add_argument('--backup-dir', type=Path)
    backup_mode.add_argument('--no-backup', action='store_true')
    args = ap.parse_args()
    if args.backup_dir is not None:
        args.backup_dir.mkdir(parents=True, exist_ok=True)
    parent = json.loads(args.parent.read_text())
    originals = {Path(r['path']).name: r for r in parent['input_catalogues']}
    snaps = sorted({t['snap'] for t in parent['tasks']}, reverse=True)
    report_path = args.campaign / 'publication.json'
    report = (json.loads(report_path.read_text()) if report_path.exists() else
              dict(started_utc=datetime.now(timezone.utc).isoformat(), status='preflight', files=[]))
    done = {r['name']: r for r in report['files']}
    work = []
    for snap in snaps:
        prepared = json.loads((args.campaign/'preparation'/f'prepared_{snap:03d}.json').read_text())
        if prepared['status'] != 'corrected_recovery_ready':
            raise ValueError(f'Snapshot {snap} is not ready')
        for recovered in prepared['outputs']:
            new = Path(recovered['path'])
            source = originals[new.name]
            original = Path(source['path'])
            aliases = existing_aliases(original)
            if new.name in done:
                prior = done[new.name]
                if not same_file_state(file_state(original), prior['published']):
                    raise ValueError(f'Published catalogue changed: {original}')
                if prior.get('rollback') is not None and not same_file_state(file_state(prior['rollback']['path']), prior['rollback']):
                    raise ValueError(f'Rollback copy changed: {original}')
                continue
            if identity(original) != source or identity(new) != recovered:
                raise ValueError(f'Input changed: {original}')
            work.append((source, recovered, aliases, prepared['allowed_gids']))
    required = sum(source['size_bytes'] for source, _, _, _ in work)
    if args.backup_dir is not None and shutil.disk_usage(args.backup_dir).free < required * 1.05 + 20 * 1024**3:
        raise RuntimeError('Insufficient rollback storage for remaining original catalogues')
    report['backup_policy'] = 'none' if args.no_backup else 'retain'
    report.pop('error', None)
    candidates = args.storage/'candidates'
    candidates.mkdir(parents=True, exist_ok=True)
    try:
        for source, recovered, aliases, allowed in work:
            original, new = Path(source['path']), Path(recovered['path'])
            candidate = candidates/original.name
            backup = args.backup_dir/original.name if args.backup_dir is not None else None
            report.update(status='building', current=original.name)
            write_report(report_path, report)
            if candidate.exists():
                validation = Path(str(candidate)+'.validation.json')
                if not validation.exists():
                    raise RuntimeError(f'Unvalidated candidate requires inspection: {candidate}')
                checked = json.loads(validation.read_text())
                if (not checked.get('validated') or
                        not same_file_state(checked['inputs']['recovered'], file_state(new)) or
                        not same_file_state(checked['inputs']['allowed_gids'], file_state(allowed))):
                    raise RuntimeError(f'Candidate was built from different recovery inputs: {candidate}')
            else:
                if shutil.disk_usage(args.storage).free < source['size_bytes'] * 1.3 + 20 * 1024**3:
                    raise RuntimeError('Insufficient working space for preserving union')
                build(original, new, allowed, candidate)
            report['status'] = 'publishing'
            write_report(report_path, report)
            publish(candidate, original, backup, aliases)
            publication = json.loads(Path(str(original)+'.recovery-publication.json').read_text())
            with h5py.File(original, 'r') as f:
                if len(f['gid']) != publication['final_rows']:
                    raise ValueError(f'Published row count mismatch: {original}')
            report['files'].append(dict(name=original.name, published=file_state(original),
                rollback=publication['rollback'], added_rows=publication['recovered_rows']))
            write_report(report_path, report)
        report.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
                      added_model_rows=sum(r['added_rows'] for r in report['files']))
        report.pop('current', None)
        write_report(report_path, report)
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        write_report(report_path, report)
        raise


if __name__ == '__main__':
    main()
