"""Tests for the environmental quartile selection and Figure 22 ratio."""

import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_miralda_environment_density as env
import plot_env_ratio_curves as figure


def test_quantile_definitions_and_strict_boundaries():
    np.testing.assert_allclose(env.environment_quantiles("quartiles"), [0.25, 0.75])
    np.testing.assert_allclose(env.environment_quantiles("tertiles"), [1 / 3, 2 / 3])
    values = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    cuts = np.array([-1.0, 1.0])
    np.testing.assert_array_equal(
        env.environment_groups(values, cuts, "quartiles"), [0, 1, 1, 1, 2]
    )
    with pytest.raises(ValueError):
        env.environment_quantiles("invalid")


def test_quartile_cache_cannot_reuse_tertiles():
    old = env.cache_path(92, 10.0, 256)
    new = env.cache_path(92, 10.0, 256, grouping="quartiles")
    assert old != new
    assert "_quartiles" in new.stem
    assert "_quartiles" not in old.stem


def test_low_over_high_ratio_and_count_mask():
    medians = np.array([[0.08, 0.1, 0.0], [0.1, 0.1, 0.1], [0.12, 0.0, 0.1]])
    counts = np.full((3, 3), 3000)
    counts[2, 2] = 1999
    ratio = figure.low_high_ratio(medians, counts)
    np.testing.assert_allclose(ratio[0], 2 / 3)
    assert np.isnan(ratio[1:]).all()


def test_plot_requires_quartile_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(figure, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(figure, "SNAPS", (92,))
    legacy = tmp_path / "miralda_env_density_snap092_r10_grid256_dustfree.npz"
    np.savez(legacy, delta_tertiles=[0.1, 0.2])
    with pytest.raises(FileNotFoundError, match="No figure was replaced"):
        figure.load_rows("dustfree")
    np.savez(figure.cache_for(92, "dustfree"),
             delta_quartiles=[0.1, 0.2], group_quantiles=[1 / 3, 2 / 3])
    with pytest.raises(ValueError, match="Not a quartile cache"):
        figure.load_rows("dustfree")


def test_snapshot_quartiles_preserve_population_and_budgets(tmp_path, monkeypatch):
    cat = tmp_path / "ion_092_dustfree.hdf5"
    fof = tmp_path / "fof.hdf5"
    n = 16
    with h5py.File(cat, "w") as f:
        f.attrs["HubbleParam"] = 0.7
        f.attrs["Redshift"] = 6.29
        f["gid"] = np.arange(n)
    with h5py.File(fof, "w"):
        pass
    monkeypatch.setattr(env, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(env, "validate_inputs", lambda snap: (cat, fof))
    grid = np.ones((4, 4, 4))
    info = dict(
        mass_conservation_frac=0.0, grid_mass_sum=64.0, cell_ckpc_h=1000.0
    )
    monkeypatch.setattr(env, "build_mass_grid", lambda *a, **kw: (grid, info))
    monkeypatch.setattr(env, "smooth_periodic_tophat", lambda *a, **kw: (grid, 1))
    log_delta = np.arange(n, dtype=float)
    log_mass = np.repeat([9.625, 10.625], 8)
    ndot = np.arange(1, n + 1, dtype=float)
    fesc = np.linspace(0.03, 0.15, n)

    def chunk(cat, fof, delta, start, stop, **kwargs):
        s = slice(start, stop)
        return log_delta[s], log_mass[s], fesc[s], ndot[s], (ndot * fesc)[s]

    monkeypatch.setattr(env, "log_delta_for_chunk", chunk)
    kwargs = dict(
        snap=92, radius_cmpc=10.0, grid_size=4, cat_chunk=5,
        fof_chunk=5, min_count=1, workers=1, force=False
    )
    old = env.compute_snapshot(**kwargs)
    new = env.compute_snapshot(**kwargs, grouping="quartiles")
    np.testing.assert_allclose(new["delta_quartiles"], [3.75, 11.25])
    np.testing.assert_allclose(new["group_quantiles"], [0.25, 0.75])
    np.testing.assert_array_equal(new["count"].sum(axis=1), [4, 8, 4])
    assert new["count"][0, np.argmin(abs(env.MASS_CENTERS - 10.625))] == 0
    for key in ("count", "ndot_int_sum", "ndot_esc_sum"):
        np.testing.assert_allclose(new[key].sum(axis=0), old[key].sum(axis=0))
    np.testing.assert_allclose(new["fesc_hist"].sum(axis=2), new["count"])
    np.testing.assert_allclose(new["ndot_int_sum"].sum(), ndot.sum())
    np.testing.assert_allclose(new["ndot_esc_sum"].sum(), (ndot * fesc).sum())
    assert "delta_tertiles" in old and "delta_tertiles" not in new
