import numpy as np
import pytest

from showcase_radiation import energy_density_conversion, project_energy_map, relative_energy_map, slab_weights


def test_partial_periodic_slab():
    np.testing.assert_allclose(slab_weights(4, 4.0, 0.0, 1.0), [0.5, 0, 0, 0.5])


def test_absolute_projection_retains_amplitude_and_is_depth_independent():
    energy = np.full((8, 8, 3), 7.0)
    for weights in (np.array([0.4, 1.0, 0.6]), np.array([0.1, 0.2, 0.1])):
        np.testing.assert_allclose(project_energy_map(energy, weights, 2), 7)


def test_absolute_energy_conversion_uses_comoving_volume_and_header_units():
    header = dict(UnitMass_in_g=8.0, UnitVelocity_in_cm_per_s=5.0,
                  HubbleParam=0.5, BoxSize=1000.0, NumPixels=2, Time=0.1)
    assert energy_density_conversion(header) == pytest.approx(400.0)
    assert energy_density_conversion(dict(header, Time=0.2)) == pytest.approx(400.0)
    assert energy_density_conversion(dict(header, BoxSize=2000.0)) == pytest.approx(50.0)


@pytest.mark.parametrize("key", ["UnitMass_in_g", "UnitVelocity_in_cm_per_s", "HubbleParam", "BoxSize", "NumPixels"])
def test_absolute_energy_conversion_rejects_invalid_units(key):
    header = dict(UnitMass_in_g=8.0, UnitVelocity_in_cm_per_s=5.0,
                  HubbleParam=0.5, BoxSize=1000.0, NumPixels=2)
    header[key] = 0
    with pytest.raises(ValueError):
        energy_density_conversion(header)


def test_uniform_radiation_is_unity():
    field = relative_energy_map(np.ones((8, 8, 3)), np.array([0.4, 1, 0.6]), 2)
    np.testing.assert_allclose(field, 1)


@pytest.mark.parametrize("weights", [np.array([0.4, 1, 0.6]), np.array([0.1, 0.3, 0.1])])
def test_box_normalization_preserves_slab_contrast_independent_of_depth(weights):
    field = relative_energy_map(np.full((8, 8, 3), 4.0), weights, 2, reference_energy=2.0)
    np.testing.assert_allclose(field, 2)


def test_box_projection_conserves_mean_and_cancels_energy_units():
    energy = np.arange(1, 193, dtype=float).reshape(8, 8, 3)
    weights = np.array([0.4, 1.0, 0.6])
    field = relative_energy_map(energy, weights, 1, reference_energy=20)
    expected = np.sum(energy * weights, axis=2).mean() / weights.sum() / 20
    assert field.mean() == pytest.approx(expected)
    np.testing.assert_allclose(field, relative_energy_map(energy * 1e20, weights, 1, reference_energy=20e20))


@pytest.mark.parametrize("reference", [0, -1, np.nan, np.inf])
def test_invalid_box_energy_is_rejected(reference):
    with pytest.raises(ValueError, match="reference"):
        relative_energy_map(np.ones((2, 2, 2)), np.ones(2), 1, reference_energy=reference)


def test_radiation_energy_units_cancel():
    energy = np.arange(1, 193, dtype=float).reshape(8, 8, 3)
    a = relative_energy_map(energy, np.ones(3), 1)
    b = relative_energy_map(energy * 1e20, np.ones(3), 1)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(a.mean(), 1)


def test_projection_uses_fractional_voxel_overlap():
    energy = np.ones((2, 2, 2))
    energy[0, 0, 1] = 5
    projected = np.array([[2, 1], [1, 1]], dtype=float)
    np.testing.assert_allclose(relative_energy_map(energy, np.array([0.75, 0.25]), 0),
                               projected / projected.mean())


@pytest.mark.parametrize("sigma", [-1, np.nan])
def test_invalid_kernel(sigma):
    with pytest.raises(ValueError, match="sigma"):
        relative_energy_map(np.ones((2, 2, 2)), np.ones(2), sigma)


def test_empty_radiation_not_filled_with_unity():
    with pytest.raises(ValueError, match="contain radiation"):
        relative_energy_map(np.zeros((2, 2, 2)), np.ones(2), 1)
