import numpy as np
import pytest

from plot_showcase_radiation_hardness import project_gas, project_uv


def test_uniform_energy_fields():
    energies = np.ones((4, 4, 3, 6))
    radiation, hardness = project_uv(energies, np.array([0.3, 1.0, 0.7]), 1.0)
    np.testing.assert_allclose(radiation, 1)
    np.testing.assert_allclose(hardness, 1 / 3)


def test_energy_weighting_not_average_fraction():
    energies = np.zeros((2, 2, 2, 6))
    energies[:, :, 0, 0] = 9
    energies[:, :, 0, 2] = 1
    energies[:, :, 1, 2] = 1
    _, hardness = project_uv(energies, np.ones(2), 0)
    np.testing.assert_allclose(hardness, 2 / 11)


def test_xray_energy_does_not_enter_uv_hardness():
    energies = np.ones((2, 2, 2, 6))
    energies[..., 3:] *= 1e10
    _, hardness = project_uv(energies, np.ones(2), 1)
    np.testing.assert_allclose(hardness, 1 / 3)


def test_invariance_to_overall_energy_units():
    energies = np.arange(1, 97, dtype=float).reshape(2, 2, 4, 6)
    a = project_uv(energies, np.ones(4), 0.3)
    b = project_uv(energies * 1e20, np.ones(4), 0.3)
    np.testing.assert_allclose(a, b)


def test_undefined_hardness_is_not_filled_with_zero():
    with pytest.raises(ValueError, match="denominator"):
        project_uv(np.zeros((2, 2, 2, 6)), np.ones(2), 1)


def test_gas_uses_partial_slab_overlap():
    density = np.ones((2, 2, 2))
    density[0, 0, 1] = 9
    projected = np.array([[2.5, 0.5], [0.5, 0.5]])
    gas = project_gas(density, np.array([0.25, 0.25]), 0)
    np.testing.assert_allclose(gas, projected / projected.mean())


def test_gas_is_independent_of_density_units():
    density = np.arange(1, 49, dtype=float).reshape(4, 4, 3)
    gas = project_gas(density, np.ones(3), 0.8)
    np.testing.assert_allclose(gas.mean(), 1)
    np.testing.assert_allclose(gas, project_gas(density * 1e-20, np.ones(3), 0.8))


def test_missing_gas_not_shown_as_mean_density():
    with pytest.raises(ValueError, match="mean"):
        project_gas(np.zeros((2, 2, 2)), np.ones(2), 1)
