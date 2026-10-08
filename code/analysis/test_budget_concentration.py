"""Regression checks for the source weighting behind Figure 19."""

import h5py
import numpy as np

from plot_budget_concentration import concentration_stats, read_source_rates


def test_raw_rates_override_mixed_corrected_fields(tmp_path):
    path = tmp_path / "catalog.hdf5"
    with h5py.File(path, "w") as handle:
        handle["Ndot_int"] = [10.0, 20.0, 30.0, np.nan, 40.0]
        handle["Ndot_outside"] = [2.0, 3.0, 4.0, 5.0, -1.0]
        handle["f_esc"] = [0.5, 0.25, np.nan, 0.4, 0.5]
        handle["Ndot_int_corr"] = [12.0, 23.0, 34.0, np.nan, 39.0]
        handle["Ndot_esc_corr"] = [5.36, 1.44, np.nan, np.nan, 20.0]
        outside = handle.create_group("outside_only")
        outside["Ndot_int_corr"] = [5.0, np.nan]
        outside["Ndot_esc_corr"] = [0.9, 0.0]
    intrinsic, escaped = read_source_rates(path)
    np.testing.assert_allclose(intrinsic, [12.0, 23.0, 40.0, 5.0])
    np.testing.assert_allclose(escaped, [1.26, 1.44, 3.6, 0.9])


def test_legacy_catalog_without_outside_sources(tmp_path):
    path = tmp_path / "legacy.hdf5"
    with h5py.File(path, "w") as handle:
        handle["Ndot_int"] = [10.0, 20.0]
        handle["f_esc"] = [0.5, 0.25]
    intrinsic, escaped = read_source_rates(path)
    np.testing.assert_allclose(intrinsic, [10.0, 20.0])
    np.testing.assert_allclose(escaped, [0.9, 0.9])


def test_participation_ratio_and_uniform_rescaling():
    rates = np.array([3.0, 1.0, 1.0, 0.0, np.nan])
    stats = concentration_stats(rates)
    scaled = concentration_stats(0.18 * rates)
    assert stats["n"] == 3
    assert stats["total"] == 5.0
    assert stats["total_squared"] == 11.0
    np.testing.assert_allclose(stats["neff"], 25.0 / 11.0)
    np.testing.assert_allclose(scaled["neff"], stats["neff"])
    np.testing.assert_allclose(scaled["share_curve"], stats["share_curve"])
