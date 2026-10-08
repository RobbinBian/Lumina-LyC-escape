import unittest
from unittest.mock import patch

import numpy as np

import validate_los_full as V


class RayValidationTests(unittest.TestCase):
    def test_sphere_exit(self):
        origins = np.array([[0., 0., 0.], [.9, 0., 0.], [.9, 0., 0.]])
        directions = np.array([[1., 0., 0.], [1., 0., 0.], [-1., 0., 0.]])
        np.testing.assert_allclose(V.sphere_exit(origins, directions, 1.), [1., .1, 1.9])

    def uniform(self, clipped, step=.4, origin=.9):
        gas = (np.zeros((1, 3)), np.array([2.]), np.array([.3]), np.array([10.]), np.ones(1), np.ones(1))
        return V.integrate(*gas, np.array([[origin, 0., 0.]]), np.array([[1., 0., 0.]]), 1., 1., clipped, step)

    def test_uniform_column_and_temperature(self):
        cols, unfinished = self.uniform(True)
        np.testing.assert_allclose(cols[0], [.2, .06, 2., .2])
        np.testing.assert_allclose(V.aggregate(cols, np.ones(1), 1), [.2, .06, 10.])
        self.assertEqual(unfinished, 0)

    def test_legacy_excess_and_clipped_convergence(self):
        old, _ = self.uniform(False)
        new, _ = self.uniform(True)
        half, _ = self.uniform(True, .2)
        self.assertGreater(old[0, 0], new[0, 0])
        np.testing.assert_allclose(new, half)

    def test_outside_origin(self):
        old, _ = self.uniform(False, origin=1.1)
        self.assertGreater(old[0, 0], 0.)
        with self.assertRaises(ValueError):
            self.uniform(True, origin=1.1)

    def test_temperature_retains_mean_of_ratios(self):
        columns = np.array([[1., .5, 10., 1.], [9., 2., 180., 9.]])
        result = V.aggregate(columns, np.ones(1), 2)
        self.assertAlmostEqual(result[2], 15.)
        self.assertNotEqual(result[2], columns[:, 2].sum()/columns[:, 3].sum())

    def test_legacy_repeat_matches_original_integrator(self):
        p4 = {"GFM_StellarFormationTime": np.array([.1, .1]),
              "GFM_InitialMass": np.ones(2), "GFM_Metallicity": np.ones(2)*.01,
              "IntCoordinates": np.array([[2., 0., 0.], [12., 0., 0.]])}
        p0 = {"IntCoordinates": np.array([[0., 0., 0.], [25., 0., 0.]]),
              "Density": np.ones(2), "Masses": np.ones(2)*10,
              "HII_Fraction": np.array([.5, .9]), "InternalEnergy": np.ones(2)*10,
              "StarFormationRate": np.zeros(2)}
        meta = dict(gids=np.array([0]), z=5., h=.6766, box=2.**32,
                    pos=np.zeros((1, 3)), r200=np.array([10.]),
                    offt=np.zeros((1, 6), dtype=int), lent=np.array([[2, 0, 0, 0, 2, 0]]))
        uniform = np.random.default_rng(np.random.SeedSequence([V.SEED, 121, 0])).random(8)
        draws = np.searchsorted([.5, 1.], uniform)
        directions = []
        for star in np.unique(draws):
            rng = np.random.default_rng(np.random.SeedSequence([V.SEED, 121, 0, int(star), 1]))
            directions.append(rng.normal(size=(4, 3)))

        class FixedDraws:
            def choice(self, *args, **kwargs):
                return draws

            def normal(self, size):
                value = np.concatenate(directions)
                assert value.shape == size
                return value

        with patch.object(V.L, "N_DRAWS", 8), patch.object(V.L, "N_RAYS", 4), patch.object(V.L, "bilinear_lookup", return_value=np.ones(2)):
            new, unfinished, audit, status = V.trace(p0, p4, meta, 0, (), 121)
            old = V.L.trace_halo(p0, p4, meta, 0, (), FixedDraws())
        np.testing.assert_allclose(new[0], old[:3], rtol=1.e-12)
        self.assertEqual(status, "ok")
        self.assertEqual(unfinished.max(), 0)
        self.assertEqual(audit[0], .5)


if __name__ == "__main__":
    unittest.main()
