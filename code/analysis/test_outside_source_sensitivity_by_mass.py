"""Check the mass-budget reducer against a catalog with explicit photon sums."""
import h5py
import numpy as np

from plot_outside_source_sensitivity_by_mass import reduce_snapshot


def test_mass_budget_selection_and_conservation(tmp_path):
    path = tmp_path / "catalog.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["Redshift"] = 6.0
        f.attrs["HubbleParam"] = 1.0
        f["Ndot_int"] = [10.0, 20.0, 30.0, 40.0]
        f["Ndot_outside"] = [2.0, -1.0, 3.0, 4.0]
        f["f_esc"] = [0.5, 0.25, np.nan, 0.5]
        f["M_200"] = [0.2, 2.0, 20.0, np.nan]
        group = f.create_group("outside_only")
        group["Ndot_int_corr"] = [5.0, np.nan]
        group["Ndot_esc_corr"] = [0.9, 0.0]
        group["M_200"] = [2.0, 2.0]

    data = reduce_snapshot(path)
    # The invalid escape fraction is excluded, negative outer rate becomes zero,
    # and valid outside-only sources contribute once at unit resolved transmission.
    np.testing.assert_allclose(data["global_totals"], [81.0, 7.38, 11.0])
    np.testing.assert_allclose(data["unbinned_totals"], [44.0, 4.32, 4.0])
    # The 2e9 and 2e10 mass bins retain respectively one and two sources.
    populated = data["counts"] > 0
    np.testing.assert_array_equal(data["counts"][populated], [1, 2])
    np.testing.assert_allclose(data["total_int"][populated], [12.0, 25.0])
    np.testing.assert_allclose(data["total_esc"][populated], [1.26, 1.8])
    np.testing.assert_allclose(data["outside_int"][populated], [2.0, 5.0])
