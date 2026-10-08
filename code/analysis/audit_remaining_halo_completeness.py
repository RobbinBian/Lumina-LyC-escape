#!/usr/bin/env python3
"""Complete raw-FoF verification of all 15 snapshots without changing caches."""
import json
import resource
import time

import numpy as np

from audit_halo_completeness import OUT, DENOM, load_npz, provenance, scan
from lyc_completeness import COMPLETENESS_CACHE


def main():
    cache = load_npz(COMPLETENESS_CACHE)
    denominator = load_npz(DENOM)
    already_scanned = {121, 106, 66}
    started = time.monotonic()
    for snap in map(int, cache['snaps']):
        if snap in already_scanned:
            continue
        row, _ = scan(snap, cache['mass_edges'], cache, denominator, compute_fine=False)
        relevant = (row['cache_comparisons']['selection_cache_all_hist'],
                    row['cache_comparisons']['selection_cache_selected_hist'])
        print(f"direct validation snap{snap:03d}: all and selected histograms identical = "
              f"{all(check['identical'] for check in relevant)}", flush=True)

    report = {'selection_cache': provenance(COMPLETENESS_CACHE),
              'definition': str(cache['definition']), 'snapshots': [],
              'newly_scanned_snapshots': [int(s) for s in cache['snaps'] if int(s) not in already_scanned],
              'previously_scanned_snapshots': sorted(already_scanned),
              'all_bins_match': True, 'all_selected_counts_match': True}
    lines = ['# Direct validation of all 15 selection-completeness snapshots', '',
             'Every snapshot was independently streamed from its current raw FoF M200 field and current runlist. Existing scans for 066, 106, and 121 were reused; the other twelve snapshots were read directly for this check. No cache values were changed.', '',
             '|snapshot|redshift|all FoF groups|runlist groups|all-group histogram matches|selected histogram matches|selected count matches|',
             '|---|---:|---:|---:|---|---|---|']
    for snap in map(int, cache['snaps']):
        prefix = f'snap{snap:03d}'
        details = json.loads((OUT / f'completeness_snap{snap:03d}.json').read_text())
        with np.load(OUT / f'completeness_snap{snap:03d}.npz', allow_pickle=False) as fresh:
            assert np.array_equal(fresh['mass_edges'], cache['mass_edges'])
            checks = {}
            for quantity in ('all_hist', 'selected_hist'):
                expected, actual = cache[f'{prefix}_{quantity}'], fresh[quantity]
                checks[quantity] = {'identical': bool(np.array_equal(actual, expected)),
                                    'different_bins': int(np.count_nonzero(actual != expected)),
                                    'max_absolute_bin_difference': float(np.max(np.abs(actual - expected)))}
            actual_curve = fresh['cum_comp']
            expected_curve = cache[f'{prefix}_cum_comp']
            checks['cumulative_curve_identical'] = bool(np.array_equal(actual_curve, expected_curve, equal_nan=True))
        selected_count_matches = int(cache[f'{prefix}_n_selected']) == details['counts']['selected']
        all_match = all(checks[q]['identical'] for q in ('all_hist', 'selected_hist'))
        report['all_bins_match'] &= all_match
        report['all_selected_counts_match'] &= selected_count_matches
        report['snapshots'].append({'snapshot': snap, 'redshift': details['redshift'],
                                    'checks': checks, 'selected_count_matches': selected_count_matches,
                                    'raw_counts': details['counts'],
                                    'fof_mass_field': details['fof_mass_field'],
                                    'runlist_source': details['runlist_source']})
        lines.append(f"|{snap:03d}|{details['redshift']:.6f}|{details['counts']['all']}|{details['counts']['selected']}|"
                     f"{checks['all_hist']['identical']}|{checks['selected_hist']['identical']}|{selected_count_matches}|")
    report['elapsed_seconds_for_remaining12'] = time.monotonic() - started
    report['peak_process_rss_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.
    (OUT / 'completeness_all15_validation.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT / 'completeness_all15_validation.md').write_text('\n'.join(lines) + '\n')
    summary = (f"All 15 snapshots: bins match={report['all_bins_match']}, "
               f"selected counts match={report['all_selected_counts_match']}; "
               f"remaining12 elapsed={report['elapsed_seconds_for_remaining12']:.1f}s, "
               f"peak process RSS={report['peak_process_rss_MiB']:.1f}MiB")
    print(summary, flush=True)
    with (OUT / 'completeness_report.md').open('a') as handle:
        handle.write('\n## Full snapshot verification\n\n' + summary + '. The detailed comparison and source provenance are in completeness_all15_validation.json.\n')


if __name__ == '__main__':
    main()
