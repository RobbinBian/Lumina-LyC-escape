#!/usr/bin/env python3
"""Summarize completed catalog scans and inventory affected historical products."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from audit_stellar_escape_normalization import OUT_DIR, ROOT, SNAPS


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def manuscript_basis(name):
    if 'source_property_density' in name:
        return 'Stellar Ndot_int weights; independently stored halo f_esc. No stellar Ndot_esc.'
    if any(key in name for key in ('fig21r', 'fig21s', 'fig21t')):
        return 'BPASS intrinsic luminosity weights and gas LOS integrals; no stellar Ndot_esc.'
    if any(key in name for key in ('representative_lyc', 'band_resolved')):
        return 'Independent spectral bin_Ndot and bin_f_esc outputs, plus angular maps where applicable.'
    if any(key in name for key in ('mu_profile', 'sightline_bias')):
        return 'Independent mu/map outputs and halo-level intrinsic rates.'
    if 'outside_source' in name:
        return 'Halo-budget cache plus outside intrinsic rates; no stellar escaped-rate sum.'
    if any(key in name for key in ('number_density', 'mstar_mhalo_relation')):
        return 'Catalog demographics and mass properties; no stellar escaped rates.'
    return 'Halo-level photon/escape/absorption fields or their derived caches; no stellar escaped-rate aggregation.'


def main():
    rows = []
    for snap in SNAPS:
        for variant in ('dustfree', 'dtm'):
            path = OUT_DIR / f'ion_{snap:03d}_{variant}.json'
            if not path.exists():
                raise RuntimeError(f'Incomplete audit: missing {path.name}')
            d = json.loads(path.read_text())
            if d.get('audit_version') != 2:
                raise RuntimeError(f'Stale classifier output: {path}')
            m, c = d['metrics'], d['mode_counts']
            young = np.asarray(d['young_fractions'])
            row = dict(snap=snap, variant=variant, z=d['metadata']['redshift'],
                       halos=m['blocks_scanned'], stars=m['stars_scanned'],
                       rate_halos=c['rate'], share_halos=c['share'], zero_halos=c['zero'],
                       share_halo_percent=100*c['share']/m['blocks_scanned'],
                       raw_escaped_fraction=m['total_raw_escaped_stars']/m['total_recovered_escaped_stars'],
                       validation_passed=d['validation_passed'],
                       intrinsic_closure_failures=m['intrinsic_closure_failures'],
                       escaped_closure_failures=m['escaped_closure_failures'],
                       max_intrinsic_relative_error=m['max_intrinsic_relative_error'],
                       max_escaped_fraction_error=m['max_escaped_fraction_error'])
            for j, age in enumerate(d['age_limits_myr']):
                row[f'raw_age_le_{age:g}_percent'] = 100*young[1, j]
                row[f'recovered_age_le_{age:g}_percent'] = 100*young[2, j]
                row[f'age_le_{age:g}_shift_pp'] = 100*(young[2, j]-young[1, j])
            rows.append(row)
    with (OUT_DIR / 'catalog_summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    main_path = ROOT / 'text/main.tex'
    main_text = main_path.read_text()
    current = []
    for match in re.finditer(r'\\includegraphics\[[^\]]*\]\{(fig/[^}]+)\}', main_text):
        path = ROOT / 'text' / match[1]
        current.append(dict(path=str(path.relative_to(ROOT)), line=main_text[:match.start()].count('\n')+1,
                            sha256=sha256(path) if path.exists() else None,
                            normalization_impact='No affected dependency found',
                            basis=manuscript_basis(path.name)))

    products = []
    patterns = {
        '*fig3_star_age_origin*': 'Uncorrected escaped-age CDF and contribution fractions',
        '*fig03_stellar_sources_dust*': 'Escaped-age panels (a)-(c); dust panel (d) independent',
        '*fig06a_redshift_halo_stellar_stack*': 'Top young-photon excess panel; lower halo-mass panels independent',
        '*fig06_halo_stellar_nested*': 'Historical composite: age panel (a) requires regeneration; other panels use halo statistics',
        '*young_star_photon_fraction*': 'Escaped young-star fractions; intrinsic curves independent',
        '*age_source_geometry_bridge*': 'Age-derived panel; unrelated scalar/geometry components independent',
        '*appendix_star_age_origin*': 'Archived escaped-age figure',
        '*fig04_star_age_escaped_pdf*': 'Escaped-age PDF from unnormalized global stellar weights',
        '*star_age_summary_dtm.csv': 'Age table from unnormalized global stellar weights',
        '*science_direction_screen_summary*': 'Only the per-star age section requires revalidation',
    }
    for base in (ROOT / 'figures', ROOT / 'text/fig'):
        for pattern, reason in patterns.items():
            for p in sorted(base.rglob(pattern)):
                if p.is_file():
                    products.append(dict(path=str(p.relative_to(ROOT)), reason=reason,
                                         included_in_main=any(q['path']==str(p.relative_to(ROOT)) for q in current),
                                         bytes=p.stat().st_size, sha256=sha256(p)))

    cache_comparison = []
    for name, variant, reference in (
        ('prelim_star_age_stats_dustfree_v1.npz', 'dustfree', 'raw'),
        ('prelim_star_age_stats_fixed_v1.npz', 'dustfree', 'recovered'),
        ('prelim_star_age_stats_no086_v1.npz', 'dtm', 'raw'),
    ):
        path = ROOT / 'figures/prelim_science' / name
        with np.load(path) as old:
            for i, snap in enumerate(old['snap']):
                result_path = OUT_DIR / f'ion_{int(snap):03d}_{variant}.json'
                if not result_path.exists():
                    continue
                d = json.loads(result_path.read_text())
                m = d['metrics']
                old_i = float(old['hist_int'][i].sum())
                old_e = float(old['hist_esc'][i].sum())
                current_e = m['total_raw_escaped_stars'] if reference == 'raw' else m['total_recovered_escaped_stars']
                cache_comparison.append(dict(cache=name, snap=int(snap), variant=variant,
                                             intrinsic_ratio=old_i/m['total_intrinsic_stars'],
                                             escaped_ratio_to_reference=old_e/current_e,
                                             reference=reference,
                                             cached_total_escaped=old_e,
                                             recovered_total_escaped=m['total_recovered_escaped_stars']))

    payload = dict(catalogs=rows, main_tex_sha256=sha256(main_path),
                   current_figures=current, affected_historical_products=products,
                   old_cache_comparisons=cache_comparison)
    (OUT_DIR / 'impact_inventory.json').write_text(json.dumps(payload, indent=2)+'\n')
    manifest = ['# Current Manuscript Figure Dependencies', '',
                'Scope: impact of mixed stars/Ndot_esc normalization only, not a certification of every other plotting or catalog convention.', '',
                '| File | main.tex line | Dependency basis |', '|---|---:|---|']
    for p in current:
        manifest.append(f'| {p["path"]} | {p["line"]} | {p["basis"]} |')
    (OUT_DIR / 'current_figure_dependencies.md').write_text('\n'.join(manifest)+'\n')
    lines = ['# Numerical Scan Results', '',
             'Rates in this audit are the un-clipped, inside-source COLT quantities. The ISM factor and outside-star correction are not applied. Age fractions are invariant to the common ISM factor.', '',
             f'Catalogs: {len(rows)}. Halo-variant-snapshot entries: {sum(r["halos"] for r in rows):,}. Stellar entries: {sum(r["stars"] for r in rows):,}.', '',
             '| Snapshot | Variant | z | Share-unit halos [%] | Raw/recovered escape [%] | <=3 Myr shift [pp] | <=10 Myr shift [pp] | Closure |',
             '|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f'| {r["snap"]:03d} | {r["variant"]} | {r["z"]:.3f} | {r["share_halo_percent"]:.3f} | {100*r["raw_escaped_fraction"]:.3f} | {r["age_le_3_shift_pp"]:+.3f} | {r["age_le_10_shift_pp"]:+.3f} | {"PASS" if r["validation_passed"] else "FAIL"} |')
    lines += ['', '## Existing Cache Comparisons', '',
              'A different intrinsic sum indicates a different historical population; its discrepancy is not attributable solely to normalization. The dustfree raw cache can be tested directly when the intrinsic sums agree.', '',
              '| Cache | Snapshot | Intrinsic/current | Escaped/reference | Reference |',
              '|---|---|---:|---:|---|']
    for r in cache_comparison:
        lines.append(f'| {r["cache"]} | {r["snap"]:03d} | {r["intrinsic_ratio"]:.10f} | {r["escaped_ratio_to_reference"]:.10f} | {r["reference"]} |')
    (OUT_DIR / 'numerical_results.md').write_text('\n'.join(lines)+'\n')
    print(f'Completed {len(rows)} catalogs; closure passes {sum(r["validation_passed"] for r in rows)}/{len(rows)}')
    print(f'Current main.tex figures: {len(current)}; historical products inventoried: {len(products)}; included historical products: {sum(p["included_in_main"] for p in products)}')
    for variant in ('dustfree', 'dtm'):
        subset = [r for r in rows if r['variant']==variant]
        for limit in (3, 5, 10, 30):
            worst=max(subset, key=lambda r: abs(r[f'age_le_{limit}_shift_pp']))
            print(variant, f'largest <= {limit} Myr shift',worst['snap'],worst[f'age_le_{limit}_shift_pp'])


if __name__ == '__main__':
    main()
