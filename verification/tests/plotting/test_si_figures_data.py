"""Build SI Figures S1, S2, S4 and S5 from the dataset with the v1 plotting functions.

The colour-bar scales are checked against the published panels (and v0's Figure 1
notebook cell 13 outputs for the Long Rod), which pins the contour levels.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.contour import ContourSet

from aunr_sma import legacy
from aunr_sma.analysis import figure_data, si_extra
from aunr_sma.config import data_dir
from aunr_sma.plotting import fig2, si
from aunr_sma.workflows import nabh4


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test opened."""
    yield
    plt.close("all")


def test_si_s1_panels():
    """S1a-g: Long Rod spectrum, distributions and overlap matrices (Figure 1 nb), as published."""
    wavelengths, absorbance = si_extra.long_rod_sample_spectrum()
    assert wavelengths[0] == 401 and wavelengths[-1] == 1299
    assert absorbance.min() == 0.0 and absorbance.max() == 1.0
    fig2.plot_sample_spectrum(wavelengths, absorbance)  # S1a = Fig 2a panel

    # S1b-d = Fig 2b-d panels
    panels = figure_data.fig2_size_distributions()
    for kind, ax in zip(panels, fig2.plot_size_distributions(panels), strict=True):
        assert ax.get_title() == f"{kind} Distribution"

    s1 = figure_data.si_s1_overlap_illustration()
    assert s1.overlap.overlap == 0.6009883460041656
    # Top colour-bar level as in v0 Figure 1 notebook cell 13 (outputs 7, 5, 1).
    for matrix, top in (
        (s1.overlap.overlap_matrix, 2.8e-3),
        (s1.overlap.truth, 4.0e-3),
        (s1.overlap.predicted, 2.8e-3),
    ):
        _, colorbar = si.plot_population(s1.lengths, s1.diameters, matrix, "", limits=s1.limits)
        assert colorbar.mappable.levels[-1] == pytest.approx(top)

    # The whole figure as published: colour bars of e, f, g labelled at every other level.
    fig = si.plot_si_s1((wavelengths, absorbance), panels, s1)
    colorbars = [c.colorbar for ax in fig.axes for c in ax.collections if c.colorbar]
    labelled = [list(np.round(colorbar.get_ticks(), 6)) for colorbar in colorbars]
    assert labelled == [
        [0.0, 8e-4, 1.6e-3, 2.4e-3],
        [0.0, 1e-3, 2e-3, 3e-3, 4e-3],
        [0.0, 8e-4, 1.6e-3, 2.4e-3],
    ]


def test_si_s2_colour_bars_match_published():
    """S2: rows B3_Post_Clean, A12_Post_Clean, Long Rod; colour-bar tops as published."""
    rows = figure_data.si_s2_projection_examples()
    assert [row.name for row in rows] == ["B3_Post_Clean", "A12_Post_Clean", "Long Rod"]
    fig = si.plot_si_s2(rows)
    contours = [c for ax in fig.axes for c in ax.collections if isinstance(c, ContourSet)]
    tops = [contour.levels[-1] for contour in contours]
    assert tops == pytest.approx([9.0e-3, 2.0e-3, 2.0e-2, 3.2e-3, 7.0e-3, 4.0e-3])


def test_si_s4_rebuild():
    """S4 (rebuilt): Long Rod sample vs min-max normalised mixture spectrum of its TEM sizes."""
    s4 = si_extra.si_s4_tem_recreation()
    stored = legacy.load(data_dir() / figure_data.LONG_ROD_040424)
    assert np.array_equal(s4.population, np.asarray(stored.true_pop_matrix).T)
    assert s4.wavelengths.shape == s4.simulated.shape == s4.sample.shape == (899,)
    assert s4.simulated.max() == 1.0
    # The minimum of the 401-1699 nm spectrum lies outside the plotted 401-1299 nm.
    assert 0.02 < s4.simulated.min() < 0.04
    assert s4.wavelengths[np.argmax(s4.simulated)] == 1060
    si.plot_si_s4(s4)


def test_si_s5():
    """S5: fresh vs one-day-old NaBH4 stock, each min-max normalised."""
    traces = nabh4.si_s5_data()
    assert [t.label for t in traces] == ["Fresh NaBH4 In Diglyme", "1 Day Old NaBH4 In Diglyme"]
    for trace in traces:
        assert trace.values.min() == 0.0 and trace.values.max() == 1.0
    ax = si.plot_si_s5(traces)
    assert len(ax.lines) == 2
