"""Regression tests for the physical threshold represented by cumulative bins."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from lyc_completeness import load_completeness_curve


class CumulativeMassCoordinateTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'selection.npz'
        self.edges = np.array([8., 8.05, 8.10, 8.15])
        # At 10^8.10 Msun there are exactly ten groups, of which nine
        # are selected. The lower bins contain one and five selections.
        self.all_masses = np.repeat(10. ** np.array([8.01, 8.06, 8.11]), 10)
        self.selected_masses = np.repeat(10. ** np.array([8.01, 8.06, 8.11]), [1, 5, 9])
        self.curve = np.array([
            np.count_nonzero(self.selected_masses >= 10. ** edge)
            / np.count_nonzero(self.all_masses >= 10. ** edge)
            for edge in self.edges[:-1]
        ])
        np.savez(self.path, mass_edges=self.edges, snaps=np.array([1]),
                 snap001_cum_comp=self.curve)

    def tearDown(self):
        self.directory.cleanup()

    def test_selection_crossing_is_at_lower_mass_edge(self):
        edges, curve, threshold = load_completeness_curve(self.path)
        self.assertAlmostEqual(np.log10(threshold), 8.10, places=12)
        np.testing.assert_array_equal(edges, self.edges)
        np.testing.assert_array_equal(curve, self.curve)

    def test_explicit_center_coordinates_remain_available(self):
        _, _, threshold = load_completeness_curve(
            self.path, cumulative_at_lower_edges=False,
        )
        self.assertAlmostEqual(np.log10(threshold), 8.125, places=12)


if __name__ == '__main__':
    unittest.main()
