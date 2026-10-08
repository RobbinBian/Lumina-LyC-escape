"""Standalone regression checks for coherent inside/outside source weights."""

from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from showcase_box_means import compute_box_means, photon_rates


class ShowcaseRatesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.paths = [Path(self.temp.name) / (name + '.hdf5')
                      for name in ('catalog', 'tab', 'density', 'energy')]
        with h5py.File(self.paths[0], 'w') as f:
            f['gid'] = [-1, 0, 1, 5]
            f['Ndot_int'] = [1e99, 16, 32, 1e99]
            f['f_esc'] = [1, .5, .5, 1]
            f['Ndot_outside'] = [0., 2., 4., 0.]
            f['outside_only/gid'] = [2]
            f['outside_only/Ndot_outside'] = [30]
        with h5py.File(self.paths[1], 'w') as f:
            f['Group/GroupPos'] = np.zeros((3, 3))
            f.create_group('Header').attrs.update(BoxSize=2000., Redshift=6.)
        for path, field, values in (
            (self.paths[2], 'Density', np.arange(8).reshape(2, 2, 2) + 1.),
            (self.paths[3], 'IonEnergy', np.full((2, 2, 2), 12.)),
        ):
            with h5py.File(path, 'w') as f:
                f[field] = values
                f.create_group('Header').attrs.update(
                    BoxSize=2000., HubbleParam=1., NumPixels=2, Redshift=6.)

    def test_same_normalization_for_inside_and_outside_sources(self):
        with h5py.File(self.paths[0]) as f:
            escaped, intrinsic = photon_rates(f, slice(1, 3))
            np.testing.assert_allclose(escaped, [10, 20])
            np.testing.assert_allclose(intrinsic, [18, 36])
            np.testing.assert_allclose(photon_rates(f['outside_only']), [[30], [30]])

    def test_box_means_and_invalid_gid_exclusion(self):
        result = compute_box_means(*self.paths)
        self.assertEqual(result['gas_density_code'], 4.5)
        self.assertEqual(result['ion_energy_per_voxel'], 12.)
        self.assertEqual(result['escaped_emissivity'], 60 / 8)
        self.assertEqual(result['selected_counts'], {'root': 2, 'outside_only': 1})
        self.assertEqual(result['excluded_gid_counts'], {'root': 2, 'outside_only': 0})

    def test_no_outside_only_group(self):
        with h5py.File(self.paths[0], 'a') as f:
            del f['outside_only']
        self.assertEqual(compute_box_means(*self.paths)['escaped_emissivity'], 30 / 8)

    def test_invalid_selected_rates(self):
        for value in (-1., np.nan, np.inf):
            with self.subTest(value=value):
                with h5py.File(self.paths[0], 'a') as f:
                    f['Ndot_int'][1] = 0
                    f['Ndot_outside'][1] = value
                with self.assertRaisesRegex(ValueError, 'nonnegative'):
                    compute_box_means(*self.paths)

    def test_mismatched_redshift(self):
        with h5py.File(self.paths[3], 'a') as f:
            f['Header'].attrs['Redshift'] = 7.
        with self.assertRaisesRegex(ValueError, 'Redshift'):
            compute_box_means(*self.paths)


if __name__ == '__main__':
    unittest.main()
