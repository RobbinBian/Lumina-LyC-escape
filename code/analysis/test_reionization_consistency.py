"""Checks for the native ion-abundance reduction and RHD optical depth."""
import tempfile
import json
import unittest
from pathlib import Path

import h5py
import numpy as np

from _build_rhd_electron_history import M_H, X_H, reduce_output
from extract_smith2026_tau import CACHE as SMITH_CACHE, TABLE_TAU, load_curve
from plot_reionization_consistency import (
    C_LIGHT, H0, MPC_CM, OMEGA_L, OMEGA_M, SIGMA_T, Y_HE,
    rhd_thomson_tau,
    LUMINA_TAU_TABLE, load_tabulated_tau,
)


class RhdHistoryTests(unittest.TestCase):
    def test_tabulated_reference_preserves_every_input_value(self):
        reference = load_tabulated_tau()
        raw = np.loadtxt(LUMINA_TAU_TABLE)
        self.assertEqual(raw.shape, (981, 2))
        np.testing.assert_array_equal(reference["z"], raw[:, 0])
        np.testing.assert_array_equal(reference["tau"], raw[:, 1])
        self.assertEqual(reference["z"][-1], 49.0)
        self.assertEqual(reference["tau"][-1], 0.0543742529)
        self.assertAlmostEqual(reference["tau"][-1], TABLE_TAU, delta=5e-5)

    def test_invalid_optical_depth_tables_raise(self):
        cases = (
            [[0, 0]],
            [[0, 0, 0], [1, 0.01, 0]],
            [[0, 0], [0, 0.01]],
            [[1, 0], [0, 0.01]],
            [[0, 0], [1, -0.01]],
            [[0, 0], [1, np.nan]],
            [[0, 0.01], [1, 0.02]],
            [[1, 0], [2, 0.01]],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tau.txt"
            for values in cases:
                with self.subTest(values=values):
                    np.savetxt(path, values)
                    with self.assertRaises(ValueError):
                        load_tabulated_tau(path)

    def test_published_reference_is_unscaled_and_limited_to_source_axes(self):
        reference = load_curve()
        self.assertEqual(reference["z"][0], 3.0)
        self.assertEqual(reference["z"][-1], 15.0)
        self.assertTrue(np.all(np.diff(reference["z"]) > 0))
        self.assertTrue(np.all(np.diff(reference["tau"]) >= 0))
        self.assertAlmostEqual(reference["tau"][-1], TABLE_TAU, delta=5e-5)
        with np.load(SMITH_CACHE, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            self.assertFalse(metadata["amplitude_rescaled"])
            xy = data["pdf_xy"]
        x_fit, y_fit = metadata["x_fit"], metadata["y_fit"]
        z_raw = np.exp((xy[:, 0] - x_fit[1]) / x_fit[0])
        expected = np.interp(np.log(reference["z"]), np.log(z_raw),
                             np.polyval(y_fit, xy[:, 1]))
        np.testing.assert_allclose(reference["tau"], expected, rtol=0, atol=1e-12)

    def test_grid_reduction_uses_native_helium_and_distinct_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "All_000.hdf5"
            with h5py.File(path, "w") as f:
                h = f.create_group("Header")
                h.attrs.update(Redshift=7.0, HubbleParam=0.7)
                rho = f.create_dataset("Density", data=[1.0, 3.0])
                rho.attrs.update(a_scaling=-3.0, h_scaling=2.0, to_cgs=2.0)
                for key, values in {
                    "HII_Fraction": [0.1, 0.8],
                    "HeII_Fraction": [0.01, 0.04],
                    "HeIII_Fraction": [0.02, 0.01],
                    "Volume": [3.0, 1.0],
                    "HII_VolumeFraction": [0.2, 0.6],
                }.items():
                    f.create_dataset(key, data=values)
            result = reduce_output(path)
        expected_ne = X_H / M_H * 2 * 0.7**2 * (0.15 + 3 * 0.86) / 2
        np.testing.assert_allclose(result["ne_comoving_cm3"], expected_ne)
        self.assertAlmostEqual(result["ne_comoving_cm3"], sum(
            result[f"ne_{ion}_comoving_cm3"] for ion in ("hii", "heii", "heiii")))
        self.assertAlmostEqual(result["q_hii_mass"], 0.625)
        self.assertAlmostEqual(result["q_hii_volume"], 0.3)

    def test_uniform_electron_history_matches_analytic_integral(self):
        nh = 1.9e-7
        yhe = Y_HE / (4 * X_H)
        z, tau = rhd_thomson_tau([3.0, 30.0], np.full(2, nh * (1 + yhe)), nh)

        def integral(a, b):
            e = lambda t: np.sqrt(OMEGA_M * (1 + t)**3 + OMEGA_L)
            return 2 * (e(b) - e(a)) / (3 * OMEGA_M * H0 * 1e5 / MPC_CM)

        expected = SIGMA_T * C_LIGHT * nh * (
            (1 + 2 * yhe) * integral(0, 3) + (1 + yhe) * integral(3, 30))
        self.assertEqual(tau[0], 0)
        self.assertTrue(np.all(np.diff(z) > 0))
        self.assertTrue(np.all(np.diff(tau) >= 0))
        self.assertAlmostEqual(tau[-1], expected, delta=1e-9)

    def test_low_redshift_completion_is_separate_from_measured_history(self):
        z, tau = rhd_thomson_tau([2.99, 3.01, 30.0], np.zeros(3), 1.9e-7)
        self.assertGreater(tau[z == 3][0], 0)
        np.testing.assert_array_equal(tau[z >= 3], np.full(np.sum(z >= 3), tau[z == 3][0]))

    def test_order_and_linear_scaling(self):
        z = np.array([2.99, 7.0, 10.0, 30.0])
        ne = np.array([2e-7, 1e-7, 1e-8, 1e-13])
        nh = 1.9e-7
        grid, tau = rhd_thomson_tau(z, ne, nh)
        other_grid, other_tau = rhd_thomson_tau(z[::-1], 2 * ne[::-1], 2 * nh)
        np.testing.assert_array_equal(grid, other_grid)
        np.testing.assert_allclose(other_tau, 2 * tau)

    def test_invalid_electron_histories_raise(self):
        for z, ne in (
            ([3.0, 3.0], [1.0, 1.0]),
            ([4.0, 5.0], [1.0, 1.0]),
            ([3.0, 30.0], [-1.0, 1.0]),
            ([3.0, 30.0], [np.nan, 1.0]),
            ([3.0, 30.0], [1.0]),
        ):
            with self.subTest(z=z, ne=ne), self.assertRaises(ValueError):
                rhd_thomson_tau(z, ne, 1.9e-7)


if __name__ == "__main__":
    unittest.main()
