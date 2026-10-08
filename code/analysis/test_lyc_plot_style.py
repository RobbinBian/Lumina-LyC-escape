"""Physical-size checks for the paper's shared redshift colorbars."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from lyc_plot_style import (
    REDSHIFT_BAR_HEIGHT_PT, REDSHIFT_COLUMN_WIDTH, REDSHIFT_LABEL_SIZE,
    REDSHIFT_PANEL_LEFT, REDSHIFT_PANEL_RIGHT, REDSHIFT_TICKS, REDSHIFT_TICK_SIZE,
    paper_redshift_colorbar, redshift_cmap_norm, redshift_figure_bbox,
)


@pytest.mark.parametrize("size", [(3.42, 3.15), (3.45, 7.75), (3.9, 3.35)])
def test_colorbar_printed_geometry_and_ticks(size):
    with plt.rc_context({"xtick.minor.visible": True, "font.family": "STIXGeneral"}):
        fig = plt.figure(figsize=size)
        ax = fig.add_axes([0.21, 0.16, 0.74, 0.62])
        line, = ax.plot([5, 15], [0, 1])
        before = line.get_xydata().copy()
        cax = fig.add_axes([0.21, 0.78, 0.74, 0.01])
        cmap, norm = redshift_cmap_norm()
        colors = cmap(norm(REDSHIFT_TICKS))
        cbar = paper_redshift_colorbar(fig, cax, cmap, norm)
        bbox = redshift_figure_bbox(fig, cbar)
        scale = REDSHIFT_COLUMN_WIDTH / bbox.width
        pos = cax.get_position()
        np.testing.assert_allclose(cbar.get_ticks(), REDSHIFT_TICKS)
        assert len(cax.xaxis.get_minorticklocs()) == 0
        assert cax.xaxis.get_ticks_position() == "top"
        assert pos.height * size[1] * 72 * scale == pytest.approx(REDSHIFT_BAR_HEIGHT_PT)
        assert pos.width * size[0] / bbox.width == pytest.approx(REDSHIFT_PANEL_RIGHT - REDSHIFT_PANEL_LEFT)
        assert (pos.x0 * size[0] - bbox.x0) / bbox.width == pytest.approx(REDSHIFT_PANEL_LEFT)
        assert cax.xaxis.label.get_fontsize() * scale == pytest.approx(REDSHIFT_LABEL_SIZE)
        assert cax.get_xticklabels()[0].get_fontsize() * scale == pytest.approx(REDSHIFT_TICK_SIZE)
        np.testing.assert_array_equal(line.get_xydata(), before)
        np.testing.assert_array_equal(cmap(norm(REDSHIFT_TICKS)), colors)
        plt.close(fig)


def test_export_rejects_clipped_text():
    fig = plt.figure(figsize=(3.45, 3.15))
    fig.text(-0.3, 0.5, "Outside export margins")
    cax = fig.add_axes([0.21, 0.78, 0.74, 0.01])
    cbar = paper_redshift_colorbar(fig, cax, *redshift_cmap_norm())
    with pytest.raises(ValueError, match="export margins"):
        redshift_figure_bbox(fig, cbar)
    plt.close(fig)
