import importlib.util
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_mu_profile_shape_multiredshift as m


def test_signed_profiles_preserve_hemisphere_asymmetry():
    signed = np.linspace(-0.99, 0.99, 100)
    raw = np.array([1 + 0.5 * signed, 1 - 0.5 * signed, np.ones(100)])
    valid, profiles = m.prepare_profiles(raw, np.array(['ok'] * 3),
                                        np.tile([0., 0., 1.], (3, 1)))
    assert valid.all() and profiles.shape == (3, 100)
    np.testing.assert_allclose(profiles.mean(axis=1), 1)
    assert [m.classify_shape(p) for p in profiles] == ['Rising', 'Falling', 'Flat']
    np.testing.assert_allclose(m.polar_ratios(profiles), 1)


def test_invalid_profiles_and_axes_are_not_flat():
    raw = np.ones((5, 100))
    raw[1] = 0
    raw[2, 4] = np.nan
    raw[3, 4] = -1
    flags = np.array([b'ok', b'ok', b'ok', b'ok', b'failed'])
    valid, profiles = m.prepare_profiles(raw, flags, np.tile([0., 0., 1.], (5, 1)))
    np.testing.assert_array_equal(valid, [True, False, False, False, False])
    assert profiles.shape == (1, 100)


def test_one_bright_hemisphere_is_not_flat():
    raw = np.array([[.02] * 50 + [.18] * 50])
    valid, profiles = m.prepare_profiles(raw, np.array(['ok']), np.array([[0., 0., 1.]]))
    assert valid[0]
    assert m.classify_shape(profiles[0]) == 'Rising'
    assert m.classify_shape(profiles[0, ::-1]) == 'Falling'
    np.testing.assert_allclose(m.polar_ratios(profiles), 1)


def test_shapes_and_polar_ratio():
    u = np.linspace(-.99, .99, 100)
    profiles = np.array([1 + .5*u**2, 1 - .5*u**2,
                         1 + .4*u, 1 - .4*u, np.ones(100)])
    assert [m.classify_shape(p/p.mean()) for p in profiles] == list(m.SHAPES)
    ratios = m.polar_ratios(np.array(profiles))
    np.testing.assert_allclose(ratios[[2, 3, 4]], 1)
    assert ratios[0] > 1 and ratios[1] < 1
    assert [m.classify_shape(p[::-1]/p.mean()) for p in profiles] == [
        'Bowl', 'Dome', 'Falling', 'Rising', 'Flat']
    np.testing.assert_allclose(m.polar_ratios(profiles[:, ::-1]), ratios)


def test_id_matching_handles_unsorted_and_missing_ids(tmp_path):
    with h5py.File(tmp_path/'small.hdf5', 'w') as f:
        f.attrs['HubbleParam'] = 1.
        for k, a in {'gid': [30, 10, 20], 'f_esc': [.3, .1, .2],
                     'Ndot_int': [3., 1., 2.], 'M_stars': [1., 1., 1.],
                     'M_200': [3., 1., 2.],
                     'L_flag': np.array([b'ok']*3), 'L_hat': [[0.,0.,1.]]*3}.items():
            f[k] = a
        result = m.matched_halo_values(f, np.array([10, 99, 30]))
        np.testing.assert_array_equal(result['valid'], [True, False, True])
        np.testing.assert_allclose(result['fesc'], [.054, .018])
        np.testing.assert_allclose(result['ndot'], [3, 1])


def test_block_reader_preserves_values_across_boundaries(tmp_path):
    values = np.arange(140000 * 3).reshape(140000, 3)
    positions = np.array([0, 65535, 65536, 131071, 139999])
    with h5py.File(tmp_path/'blocks.hdf5', 'w') as f:
        dataset = f.create_dataset('values', data=values)
        np.testing.assert_array_equal(m.read_selected(dataset, positions), values[positions])
        assert m.read_selected(dataset, np.array([], dtype=int)).shape == (0, 3)


def test_number_and_photon_fractions_differ():
    labels = np.array(['Flat', 'Flat', 'Rising'])
    result = m.summarize_classes(labels, np.array([.1, .1, .05]), np.array([1., 1., 10.]))
    i = m.SHAPES.index('Flat')
    assert result['counts'].sum() == 3
    np.testing.assert_allclose(result['number_fraction'][i], 2/3)
    np.testing.assert_allclose(result['nesc_fraction'][i], .2/.7)
    np.testing.assert_allclose(result['ndot_fraction'].sum(), 1)
    np.testing.assert_allclose(result['nesc_fraction'].sum(), 1)


def test_archived_summary_has_only_budget_and_profile_panels(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    path = m.ROOT / '_tmp_unlock_20260628/code/analysis/plot_mu_profile_shape_multiredshift.py'
    spec = importlib.util.spec_from_file_location('legacy_mu_panel_test', path)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    legacy.OUT_DIR = tmp_path
    mu = np.linspace(-.99, .99, 100)
    profiles = np.array([1 + k*.01*mu for k in range(5)])
    stats = {'redshift': np.array([5., 9.]), 'n_mu': np.array([125, 50]),
             'counts': np.array([[25]*5, [10]*5]),
             'ndot_fraction': np.full((2, 5), .2), 'mu_centers': mu,
             'fesc_q16': np.full((2, 5), .11), 'fesc_q50': np.full((2, 5), .13),
             'fesc_q84': np.full((2, 5), .15), 'fesc_ndot': np.full((2, 5), .12),
             'profile_q16': profiles-.03, 'median_profiles': profiles,
             'profile_q84': profiles+.03}
    close = legacy.plt.close
    monkeypatch.setattr(legacy.plt, 'close', lambda *args, **kwargs: None)
    monkeypatch.setattr(Figure, 'savefig', lambda *args, **kwargs: None)
    legacy.plot_summary(stats, mu_limits=(-1., 1.))
    fig = legacy.plt.gcf()
    try:
        assert len(fig.axes) == 2
        assert 'Redshift' in fig.axes[0].get_xlabel()
        assert fig.axes[1].get_xlim() == (-1., 1.)
        for k in range(5):
            np.testing.assert_array_equal(fig.axes[1].lines[k].get_ydata(), profiles[k])
        assert all('Halo' not in ax.get_ylabel() for ax in fig.axes)
    finally:
        close(fig)
