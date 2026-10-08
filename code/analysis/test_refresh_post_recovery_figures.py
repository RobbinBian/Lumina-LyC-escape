import numpy as np
import unittest
from unittest.mock import patch
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from refresh_post_recovery_figures import merge_rows


def test_merge_preserves_values_in_production_order():
    old = {"gid": np.array([9, 2]), "x": np.array([90., 20.]), "z": np.array(5.)}
    new = {"gid": np.array([4]), "x": np.array([40.]), "z": np.array(5.)}
    result = merge_rows(old, new, np.array([2, 4, 9]))
    np.testing.assert_array_equal(result["x"], [20., 40., 90.])


def test_merge_rejects_duplicate_and_missing_gids():
    old = {"gid": np.array([1]), "x": np.array([10.])}
    with unittest.TestCase().assertRaisesRegex(ValueError, "Duplicate"):
        merge_rows(old, old, np.array([1, 1]))
    new = {"gid": np.array([2]), "x": np.array([20.])}
    with unittest.TestCase().assertRaisesRegex(ValueError, "cover"):
        merge_rows(old, new, np.array([1, 2, 3]))


def check_fig56_force_does_not_reuse_existing_snapshot(tmp_path):
    import plot_fig5_fig6_catalog_style as m
    stale = tmp_path / "old.npz"
    np.savez(stale, snap024_z=99., snap024_volume=1., snap024_mass_int=[1.], snap024_mass_esc=[1.], snap024_mhalo_q_int=[1.], snap024_mstar_q_int=[1.], snap024_ndot_q_int=[1.], snap024_sfr_q_esc=[1.])
    overrides = dict(CACHE=stale, LEGACY_CACHES=(stale,), CACHE_SNAPS=(24,), FULL_HIST_SNAPS=(), OUT_DIR=tmp_path, TEXT_FIG_DIR=tmp_path, CACHE_DIR=tmp_path, catalog_path=lambda snap: tmp_path / "missing.hdf5")
    with ExitStack() as stack:
        for key, value in overrides.items():
            stack.enter_context(patch.object(m, key, value))
        data = m.build_cache(force=True)
    assert "snap024_z" not in data


if __name__ == "__main__":
    test_merge_preserves_values_in_production_order()
    test_merge_rejects_duplicate_and_missing_gids()
    with TemporaryDirectory() as directory:
        check_fig56_force_does_not_reuse_existing_snapshot(Path(directory))
    from plot_muv_xiion_observational_axis import budget_median_muv
    np.testing.assert_allclose(budget_median_muv(np.array([20., 80.]), np.array([-20., -19.5, -19.])), -19.3125)
    np.testing.assert_allclose(budget_median_muv(np.array([100., 0.]), np.array([-20., -19.5, -19.])), -19.75)
    print("5 tests passed")
