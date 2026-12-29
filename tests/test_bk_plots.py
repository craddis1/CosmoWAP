"""Smoke test of the paper figures in lib.bk_plots."""

import matplotlib.pyplot as plt
import pytest

from cosmo_wap.lib import bk_plots


@pytest.mark.parametrize("first", [True, False])
def test_plot_3x2(first):
    bk_plots.plot_3x2(["Euclid", "BGS"], first=first)
    assert any(line.get_ydata().max() > 0 for ax in plt.gcf().axes for line in ax.lines)
    plt.close("all")
