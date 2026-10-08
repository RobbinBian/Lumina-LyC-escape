import unittest

import numpy as np

import publish_validated_los as P


class PublicationTests(unittest.TestCase):
    def fixture(self):
        metas, merged = {}, {}
        for snap in (116, 121):
            ids = np.array([2, 0, 1]) if snap == 121 else np.array([1, 2, 0])
            lam = (ids+1.) * (.02 if snap == 121 else .01)
            metas[snap] = dict(pair=ids, figrow=ids, lam=lam, z=5. if snap == 116 else 4.75,
                               m200=np.ones(3)*1.e11, lbol=np.ones(3)*1.e43, gids=ids+snap*10)
            q = np.ones((3, 5, 3))
            q[:, 3, 0] = (ids+1)*1.e21
            q[:, 3, 1] = (ids+1)*1.e19
            q[:, 3, 2] = 1.e4
            q[0, 3, 2] = np.nan
            merged[snap] = dict(q=q, done=np.ones(3, bool), unfinished=np.zeros((3, 5), int), fingerprint="test")
        pairs = dict(dlam=np.full(3, np.log10(2.)), lm=np.ones((3, 2))*11., lsfr=np.zeros((3, 2)))
        old = dict(lam=np.array([.02, .04, .06]), lam_edges=np.logspace(-2.2, -.4, 19))
        manifest = dict(variants=list(P.V.VARIANTS), fingerprint="test", original_21r=3, paired_candidates=3)
        return metas, merged, pairs, old, manifest

    def test_corrected_variant_alignment_and_full_column_sample(self):
        r, t = P.cache_arrays(*self.fixture())
        self.assertEqual(len(r["lam"]), 3)
        self.assertEqual(len(t["dlam"]), 3)
        np.testing.assert_array_equal(t["NH"][:, 0], t["NH"][:, 1])
        np.testing.assert_allclose(r["NHI"], [1.e19, 2.e19, 3.e19])
        self.assertTrue(np.isnan(t["T"]).any())

    def test_wrong_fingerprint_rejected(self):
        args = self.fixture()
        args[1][116]["fingerprint"] = "wrong"
        with self.assertRaises(ValueError):
            P.cache_arrays(*args)

    def test_unfinished_ray_rejected(self):
        args = self.fixture()
        args[1][121]["unfinished"][0, 3] = 1
        with self.assertRaises(ValueError):
            P.cache_arrays(*args)

    def test_nonpositive_column_rejected(self):
        args = self.fixture()
        args[1][121]["q"][0, 3, 1] = 0.
        with self.assertRaises(ValueError):
            P.cache_arrays(*args)


if __name__ == "__main__":
    unittest.main()
