"""Build validated union candidates from staged recovery data, without publishing."""

import argparse
import json
from pathlib import Path
import shutil

from merge_recovered_catalog import build
from prepare_rt_recovery import identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snap', type=int, required=True)
    ap.add_argument('--campaign', type=Path, required=True)
    ap.add_argument('--storage', type=Path, required=True)
    ap.add_argument('--parent', type=Path, required=True)
    args = ap.parse_args()
    parent = json.loads(args.parent.read_text())
    report = json.loads((args.campaign / 'preparation' / f'prepared_{args.snap:03d}.json').read_text())
    if report['status'] != 'corrected_recovery_ready':
        raise ValueError('Recovery preparation not validated')
    originals = {Path(r['path']).name: r for r in parent['input_catalogues']}
    candidates = args.storage / 'candidates'
    candidates.mkdir(parents=True, exist_ok=True)
    for recovered in report['outputs']:
        path = Path(recovered['path'])
        source = originals[path.name]
        if identity(path) != recovered or identity(source['path']) != source:
            raise ValueError(f'Input changed after preparation: {path}')
        if shutil.disk_usage(args.storage).free < source['size_bytes'] * 1.3 + 20 * 1024**3:
            raise RuntimeError('Insufficient space for candidate plus safety margin')
        output = candidates / path.name
        print(f'Building preserving union: {output}', flush=True)
        build(source['path'], path, report['allowed_gids'], output)


if __name__ == '__main__':
    main()
