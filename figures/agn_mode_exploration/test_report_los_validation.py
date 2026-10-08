import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import report_los_validation as R
import validate_los_full as V


class ReportTests(unittest.TestCase):
    def test_incomplete_does_not_publish_conclusions(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "manifest.json").write_text(json.dumps(dict(targets={"116": 10, "121": 10}, fingerprint="test")))
            self.assertFalse(R.report(work))
            self.assertFalse((work / "report.md").exists())

    def test_duplicate_indices_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            part = dict(index=np.arange(2), done=np.ones(2, bool), q=np.ones((2, 5, 3)),
                        audit=np.zeros((2, len(V.AUDITS))), unfinished=np.zeros((2, 5), int),
                        status=np.full(2, "ok"), fingerprint="test")
            V.save_npz(work / "parts/snap116_0000.npz", **part)
            V.save_npz(work / "parts/snap116_0001.npz", **part)
            with self.assertRaises(ValueError):
                R.load_results(work, "116", 2, "test")

    def test_complete_report_recovers_known_response(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            n = 120
            rng = np.random.default_rng(1)
            dlam = rng.uniform(-.5, .5, n)
            lm = np.column_stack([np.full(n, 11.), 11 + rng.normal(0, .02, n)])
            lsfr = rng.normal(0, .1, (n, 2))
            manifest = dict(targets={"116": n, "121": n}, paired_candidates=n, fingerprint="test", sha256={})
            (work / "manifest.json").write_text(json.dumps(manifest))
            allq = []
            lam = np.repeat([.01, .1], n//2)
            for epoch, snap in enumerate((116, 121)):
                q = np.zeros((n, 5, 3))
                q[:, :, 0] = (1.e21 * 10**(epoch*.5*dlam))[:, None]
                q[:, :, 1] = (1.e19 * 10**(-epoch*.6*dlam))[:, None]
                q[:, :, 2] = 1.e4
                allq.append(q[:, 0])
                V.save_npz(work / f"targets_{snap}.npz", pair=np.arange(n), figrow=np.arange(n), m200=np.full(n, 1.e11), lam=lam)
                V.save_npz(work / f"parts/snap{snap}_0000.npz", index=np.arange(n), done=np.ones(n, bool), q=q,
                           audit=np.zeros((n, len(V.AUDITS))), unfinished=np.zeros((n, 5), int), status=np.full(n, "ok"), fingerprint="test")
            allq = np.stack(allq, axis=1)
            V.save_npz(work / "pairs.npz", dlam=dlam, lm=lm, lsfr=lsfr, old_k=np.arange(n), old_w=np.ones(n),
                       old_NH=allq[:, :, 0], old_NHI=allq[:, :, 1], old_T=allq[:, :, 2])
            V.save_npz(work / "figure21r_original.npz", NH=allq[:, 1, 0], NHI=allq[:, 1, 1], Tcol=allq[:, 1, 2], lam_edges=np.array([.005, .05, .5]))
            with patch.object(R, "plot_comparison"):
                self.assertTrue(R.report(work))
            result = json.loads((work / "report.json").read_text())
            self.assertEqual(result["figure21t"]["common_historical_n"], n)
            fit = result["figure21t"]["coefficients"]["gas_2r200"]
            self.assertAlmostEqual(fit["NH"][1], .5)
            self.assertAlmostEqual(fit["NHI"][1], -.6)
            self.assertAlmostEqual(fit["fHI"][1], -1.1)


if __name__ == "__main__":
    unittest.main()
