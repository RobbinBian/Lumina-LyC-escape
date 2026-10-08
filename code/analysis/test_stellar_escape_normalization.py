import h5py
import numpy as np

from audit_stellar_escape_normalization import audit_file, classify_blocks


def make_catalog(path):
    # Stellar block order differs from the sorted main-table order.
    with h5py.File(path, 'w') as f:
        f.attrs['Redshift'] = 7.5
        f['gid'] = [10, 20, 30, 40]
        f['Ndot_int'] = [1e50, 1e51, 2e50, 0.]
        f['f_esc'] = [.5, .8, 0., 0.]
        f['stars/gid'] = [20, 10, 40, 30]
        f['stars/offset'] = [0, 2, 4, 4, 5]
        f['stars/Ndot_int'] = [4e50, 6e50, 2e49, 8e49, 2e50]
        f['stars/Ndot_esc'] = [.2, .6, 1e49, 4e49, 0.]
        f['stars/age_star'] = [.001, .010, 0., .020, .003]
        f['stars/particle_ids'] = np.arange(5)


def test_recovers_shares_without_clipping_per_star_estimator():
    ni = np.array([1e50, 1e50, 1e50, 1e50])
    ne = np.array([.2, .6, 1.1e50, .1e50])
    modes, scale, si, se, invalid = classify_blocks(ni, ne, np.array([0, 2, 4]))
    np.testing.assert_array_equal(modes, [3, 2])
    np.testing.assert_allclose(se * scale / si, [.8, .6])
    assert invalid == 0


def test_full_scan_matches_halos_and_preserves_zero_entries(tmp_path):
    path = tmp_path / 'test.hdf5'
    make_catalog(path)
    result = audit_file(path, chunk_stars=2, chunk_halos=2)
    assert result['validation_passed']
    assert result['mode_counts'] == dict(empty=1, zero=1, rate=1, share=1, unclassified=0, invalid=0)
    assert result['metrics']['stars_scanned'] == 5
    np.testing.assert_allclose(result['metrics']['total_recovered_escaped_stars'], 8.5e50)
    np.testing.assert_allclose(result['young_fractions'][2][0], 2.1e50 / 8.5e50)


def test_chunk_invariance(tmp_path):
    path = tmp_path / 'test.hdf5'
    make_catalog(path)
    small = audit_file(path, chunk_stars=1, chunk_halos=1)
    large = audit_file(path, chunk_stars=100, chunk_halos=100)
    assert small['mode_counts'] == large['mode_counts']
    np.testing.assert_allclose(small['young_fractions'], large['young_fractions'])
    np.testing.assert_allclose(small['mean_age_myr'], large['mean_age_myr'])


def test_reports_bad_closure_without_changing_catalog(tmp_path):
    path = tmp_path / 'test.hdf5'
    make_catalog(path)
    with h5py.File(path, 'a') as f:
        f['f_esc'][0] = .7
    result = audit_file(path)
    assert not result['validation_passed']
    assert result['metrics']['escaped_closure_failures'] == 1
    assert result['input_unchanged']


def test_invalid_values_are_not_silently_repaired():
    modes, _, _, _, invalid = classify_blocks(np.array([1e50]), np.array([np.nan]), np.array([0, 1]))
    assert modes[0] == 5
    assert invalid == 1


def test_share_above_one_is_not_misclassified():
    modes, scale, si, se, _ = classify_blocks(np.array([2e53]), np.array([1.003]), np.array([0, 1]))
    assert modes[0] == 3
    np.testing.assert_allclose(se * scale / si, [1.003])
