import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from plot_showcase_slab_multiz import DEFAULT_SNAPS, comoving_gas_density, inset_colorbar_ticklabels, reference_colormap, relative_emissivity, smoothed_residual
from plot_showcase_slab_multiz import color_limits, percentile_limits


def test_fixed_color_limits_are_shared_and_do_not_modify_maps():
    first = np.array([0.1, 1.0, 10.0])
    before = first.copy()
    assert color_limits([first], (0.03, 10), log=True) == (0.03, 10.0)
    assert color_limits([first * 5], (0.03, 10), log=True) == (0.03, 10.0)
    np.testing.assert_array_equal(first, before)


def test_default_color_limits_preserve_pooled_percentiles():
    arrays = [np.array([0, 1, 2, np.nan]), np.array([3, 5, 9])]
    assert color_limits(arrays, pct=(10, 99.5)) == percentile_limits(arrays, positive=True, pct=(10, 99.5))
    assert color_limits([], (0, 2), log=False) == (0, 2)


@pytest.mark.parametrize('limits', [(1, 1), (2, 1), (np.nan, 2), (1, np.inf), (1,), (1, 2, 3)])
def test_invalid_fixed_color_limits(limits):
    with pytest.raises(ValueError, match='limits'):
        color_limits([], limits)


@pytest.mark.parametrize('limits', [(0, 2), (-1, 2)])
def test_log_color_limits_require_positive_lower_bound(limits):
    with pytest.raises(ValueError, match='positive'):
        color_limits([], limits, log=True)


def test_late_overlap_snapshot_selection():
    assert DEFAULT_SNAPS == (86, 97, 102, 106, 111, 121)


def test_absolute_gas_density_preserves_mass_and_hubble_units():
    mass = np.array([[0, 1], [2, 3]], dtype=float)
    density = comoving_gas_density(mass, boxsize=1000.0, depth=500.0, hubble=0.5)
    np.testing.assert_allclose(density, mass * 2e10)
    np.testing.assert_allclose(comoving_gas_density(mass * 3, 1000, 500, 0.5), density * 3)


def test_relative_emissivity_includes_empty_pixels_and_retains_absolute_mean():
    field = np.array([[0.0, 0.0], [2e50, 6e50]])
    relative, mean = relative_emissivity(field)
    assert mean == pytest.approx(2e50)
    np.testing.assert_allclose(relative, [[0, 0], [1, 3]])
    assert relative.mean() == pytest.approx(1.0)
    scaled_relative, scaled_mean = relative_emissivity(7 * field)
    np.testing.assert_allclose(scaled_relative, relative)
    assert scaled_mean == pytest.approx(7 * mean)


def test_box_emissivity_reference_does_not_force_slab_mean_to_unity():
    relative, slab_mean = relative_emissivity(np.array([[0.0, 0.0], [2e50, 6e50]]), reference_mean=1e50)
    np.testing.assert_allclose(relative, [[0, 0], [2, 6]])
    assert slab_mean == pytest.approx(2e50)
    assert relative.mean() == pytest.approx(2)


@pytest.mark.parametrize("reference", [0, -1, np.nan, np.inf])
def test_invalid_external_emissivity_reference(reference):
    with pytest.raises(ValueError, match="reference"):
        relative_emissivity(np.ones((2, 2)), reference_mean=reference)


@pytest.mark.parametrize("field", [np.zeros((2, 2)), np.array([np.nan]), np.array([-1.0]), np.array([])])
def test_relative_emissivity_rejects_invalid_slab(field):
    with pytest.raises(ValueError):
        relative_emissivity(field)


@pytest.mark.parametrize("radiation_scale", ["linear", "centered"])
def test_touching_colorbar_ticklabels_stay_inside_their_axes(radiation_scale):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm

    fig = plt.figure(figsize=(3, 5))
    try:
        axes = [fig.add_axes([0.2, 0.5, 0.05, 0.4]), fig.add_axes([0.2, 0.1, 0.05, 0.4])]
        norms = [LogNorm(1e-5, 1), Normalize(vmin=0.03, vmax=3)]
        ticks = [[1e-6, 1e-5, 1e-3, 1], [0.5, 1, 1.5, 2, 2.5]]
        if radiation_scale == "centered":
            norms[1] = TwoSlopeNorm(vmin=0.03, vcenter=1, vmax=3)
            ticks[1] = [0.1, 0.5, 1, 2, 3]
        for ax, norm, values in zip(axes, norms, ticks):
            fig.colorbar(plt.cm.ScalarMappable(norm=norm), cax=ax, ticks=values)
        fig.canvas.draw()
        for ax in axes:
            inset_colorbar_ticklabels(ax)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for ax in axes:
            for label in ax.get_yticklabels():
                bbox = label.get_window_extent(renderer)
                assert bbox.y0 >= ax.bbox.y0 - 0.01
                assert bbox.y1 <= ax.bbox.y1 + 0.01
        centers = [label.get_window_extent(renderer).y0 + label.get_window_extent(renderer).height / 2
                   for label in axes[1].get_yticklabels()]
        if radiation_scale == "linear":
            np.testing.assert_allclose(np.diff(centers), np.diff(centers)[0])
    finally:
        plt.close(fig)


def test_absolute_colorbar_interior_labels_stay_equally_spaced():
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig = plt.figure(figsize=(3, 5))
    try:
        ax = fig.add_axes([0.2, 0.1, 0.05, 0.336])
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0.0177, 4.8489)), cax=ax, ticks=[1.5, 3, 4.5])
        ax.tick_params(labelsize=11.8)
        fig.canvas.draw()
        inset_colorbar_ticklabels(ax)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        centers = [label.get_window_extent(renderer).y0 + label.get_window_extent(renderer).height / 2
                   for label in ax.get_yticklabels()]
        np.testing.assert_allclose(np.diff(centers), np.diff(centers)[0])
    finally:
        plt.close(fig)


@pytest.mark.parametrize("name,limits", [("BrBG_r", (0.498, 2.364)), ("RdBu_r", (0.03, 3.0))])
def test_reference_color_preserves_linear_tick_spacing(name, limits):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    norm = Normalize(*limits)
    cmap = reference_colormap(name, norm)
    ticks = np.array([0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(np.diff(norm(ticks)), 0.5 / (limits[1] - limits[0]))
    np.testing.assert_allclose(cmap(norm(1.0)), plt.get_cmap(name)(0.5), atol=0.005)
    fig = plt.figure(figsize=(3, 5))
    try:
        ax = fig.add_axes([0.2, 0.1, 0.05, 0.8])
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=ax, ticks=ticks)
        fig.canvas.draw()
        assert ax.get_yscale() == "linear"
        positions = ax.transData.transform(np.column_stack([np.zeros_like(ticks), ticks]))[:, 1]
        np.testing.assert_allclose(np.diff(positions), np.diff(positions)[0])
    finally:
        plt.close(fig)


def test_residual_matches_existing_masked_calculation():
    rng = np.random.default_rng(12)
    counts = rng.poisson(1.0, (64, 64)).astype(float)
    rsum = counts * rng.normal(0.0, 0.1, counts.shape)
    sigma = 3.0
    field, n_kernel = smoothed_residual(rsum, counts, sigma, 50.0)
    cs = gaussian_filter(counts, sigma)
    rs = gaussian_filter(rsum, sigma)
    expected = np.where(n_kernel >= 50.0, 100.0 * rs / cs, np.nan)
    np.testing.assert_allclose(field, expected, equal_nan=True)
    assert np.isfinite(field).any() and np.isnan(field).any()


def test_zero_cutoff_keeps_supported_values_without_filling_empty_pixels():
    counts = np.zeros((64, 64))
    counts[32, 32] = 1.0
    field, n_kernel = smoothed_residual(0.125 * counts, counts, 1.0, 0.0)
    np.testing.assert_allclose(field[n_kernel > 0], 12.5)
    assert np.isnan(field[n_kernel == 0]).all()


def test_empty_map_remains_missing_when_cutoff_is_zero():
    empty = np.zeros((8, 8))
    field, n_kernel = smoothed_residual(empty, empty, 1.0, 0.0)
    assert np.isnan(field).all()
    assert np.count_nonzero(n_kernel) == 0


@pytest.mark.parametrize("sigma,minimum", [(0.0, 50.0), (-1.0, 50.0), (1.0, -1.0)])
def test_invalid_sampling_parameters(sigma, minimum):
    with pytest.raises(ValueError):
        smoothed_residual(np.ones((8, 8)), np.ones((8, 8)), sigma, minimum)
