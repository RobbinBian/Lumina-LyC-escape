import h5py
import numpy as np
import pytest

from showcase_box_means import compute_box_means


@pytest.fixture
def inputs(tmp_path):
    paths = [tmp_path / f"{name}.hdf5" for name in ("catalog", "tab", "density", "energy")]
    with h5py.File(paths[0], "w") as f:
        f["gid"] = [-1, 0, 1, 5]
        f["Ndot_int"] = [1e99, 16, 32, 1e99]
        f["f_esc"] = [1, 0.5, 0.5, 1]
        f["Ndot_outside"] = [0., 2., 4., 0.]
        f["outside_only/gid"] = [2]
        f["outside_only/Ndot_outside"] = [30]
    with h5py.File(paths[1], "w") as f:
        f["Group/GroupPos"] = np.zeros((3, 3))
        header = f.create_group("Header")
        header.attrs.update(BoxSize=2000.0, Redshift=6.0)
    for path, field, data in (
        (paths[2], "Density", np.arange(8).reshape(2, 2, 2) + 1.0),
        (paths[3], "IonEnergy", np.full((2, 2, 2), 12.0)),
    ):
        with h5py.File(path, "w") as f:
            f[field] = data
            header = f.create_group("Header")
            header.attrs.update(BoxSize=2000.0, HubbleParam=1.0, NumPixels=2, Redshift=6.0)
    return paths


def test_box_means_match_uniform_voxel_and_catalog_accounting(inputs):
    result = compute_box_means(*inputs)
    assert result["gas_density_code"] == pytest.approx(4.5)
    assert result["ion_energy_per_voxel"] == pytest.approx(12)
    assert result["escaped_emissivity"] == pytest.approx(60 / 8)
    assert result["selected_counts"] == {"root": 2, "outside_only": 1}
    assert result["excluded_gid_counts"] == {"root": 2, "outside_only": 0}


def test_box_means_allow_no_outside_group(inputs):
    with h5py.File(inputs[0], "a") as f:
        del f["outside_only"]
    assert compute_box_means(*inputs)["escaped_emissivity"] == pytest.approx(30 / 8)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf])
def test_invalid_selected_rate_is_rejected(inputs, value):
    with h5py.File(inputs[0], "a") as f:
        f["Ndot_outside"][1] = value
        f["Ndot_int"][1] = 0
    with pytest.raises(ValueError, match="nonnegative"):
        compute_box_means(*inputs)


def test_mismatched_grid_epoch_is_rejected(inputs):
    with h5py.File(inputs[3], "a") as f:
        f["Header"].attrs["Redshift"] = 7.0
    with pytest.raises(ValueError, match="Redshift"):
        compute_box_means(*inputs)


def test_nonfinite_grid_is_rejected(inputs):
    with h5py.File(inputs[2], "a") as f:
        f["Density"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonnegative"):
        compute_box_means(*inputs)
