"""Smoke tests of the SI plotting functions and SI tables on tiny synthetic data (no dataset)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from aunr_sma.analysis import si_extra
from aunr_sma.analysis.figure_data import (
    S1_S2_LIMITS,
    S3_LIMITS,
    HistogramData,
    OverlapIllustration,
)
from aunr_sma.analysis.overlap import overlap_with_projected_normal
from aunr_sma.core.population import bivariate_gaussian_len_dia
from aunr_sma.io.tem import TEMSizes
from aunr_sma.plotting import fig2, si
from aunr_sma.workflows.application2 import PARAM_GRID
from aunr_sma.workflows.ht_validation import ReagentSlices
from aunr_sma.workflows.nabh4 import Trace

LENGTHS = np.arange(10, 501)
DIAMETERS = np.arange(5, 51)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def illustration() -> OverlapIllustration:
    population = bivariate_gaussian_len_dia(
        LENGTHS, DIAMETERS, [12.0, 40.0], [[4.0, 3.0], [3.0, 64.0]]
    )
    overlap = overlap_with_projected_normal(population, [42.0, 9.0, 11.0, 2.5])
    measured = overlap.truth * 1.5
    return OverlapIllustration(
        "toy", overlap, measured, (42.0, 9.0, 11.0, 2.5), LENGTHS, DIAMETERS, S1_S2_LIMITS
    )


def test_s1a_sample_spectrum_uses_v0_cell_11_settings():
    # The Fig 2a panel function keeps v0's settings; plot_si_s1 restyles its output for S1a.
    wavelengths = np.arange(401.0, 1300.0)
    absorbance = np.exp(-(((wavelengths - 1060) / 80) ** 2))
    ax = fig2.plot_sample_spectrum(wavelengths, absorbance)
    assert tuple(ax.figure.get_size_inches()) == (7.0, 6.0)
    assert ax.get_title() == "Sample Spectrum"
    assert list(ax.get_xticks()) == [600, 900, 1200]
    assert ax.get_xlim() == (390, 1310)
    assert ax.get_xticklabels()[0].get_fontsize() == 22


def test_s1b_size_distribution_panel():
    # The Fig 2b-d panel function keeps v0's settings; plot_si_s1 restyles it for S1b-d.
    values = np.random.default_rng(0).normal(100, 15, 500)
    counts, edges = np.histogram(values, bins=20, density=True)
    x = np.linspace(25, 175, 50)
    ax = fig2.plot_size_distribution(
        HistogramData(values, counts, edges),
        x,
        np.exp(-(((x - 100) / 15) ** 2)),
        "Length",
        "red",
        [0.0, 0.01, 0.02, 0.03],
    )
    assert tuple(ax.figure.get_size_inches()) == (3.0, 3.0)
    assert ax.get_title() == "Length Distribution"
    assert ax.get_xlabel() == "Length (nm)"
    assert ax.lines[0].get_color() == "red"
    assert list(ax.get_yticks()) == [0.0, 0.01, 0.02, 0.03]


def _toy_distributions() -> dict[str, dict]:
    """Fig 2b-d style input: a TEM histogram and a fitted normal per size parameter."""
    rng = np.random.default_rng(0)
    panels = {}
    for label, mean, sd in (("Length", 110, 15), ("Diameter", 19, 3), ("Aspect Ratio", 5.8, 0.9)):
        values = rng.normal(mean, sd, 500)
        counts, edges = np.histogram(values, bins=20, density=True)
        x = np.linspace(mean - 4 * sd, mean + 4 * sd, 50)
        pdf = np.exp(-(((x - mean) / sd) ** 2) / 2) / (sd * np.sqrt(2 * np.pi))
        panels[label] = {"histogram": HistogramData(values, counts, edges), "x": x, "pdf": pdf}
    return panels


def test_si_s1_follows_the_published_figure(illustration):
    wavelengths = np.arange(401.0, 1300.0)
    absorbance = np.exp(-(((wavelengths - 1060) / 80) ** 2))
    fig = si.plot_si_s1((wavelengths, absorbance), _toy_distributions(), illustration)
    # Printed size: 468 x 380 pt.
    assert np.allclose(fig.get_size_inches(), (6.5, 380 / 72))
    panels = [ax for ax in fig.axes if ax.get_title()]
    titles = [ax.get_title() for ax in panels]
    assert titles == [
        "Sample Spectrum",
        "Lengths",
        "Diameters",
        "Aspect Ratios",
        "Overlap Matrix",
        "True Population",
        "Predicted Population",
    ]
    a, b, c, d, e, f, g = panels
    letters = [text.get_text() for text in fig.texts]
    assert letters == ["a.", "b.", "c.", "d.", "e.", "f.", "g."]
    # S1a: 350-1350 nm, ticks 400/800/1200, no y ticks; v0 cell 11 drew 600/900/1200.
    assert a.get_xlim() == (350, 1350)
    assert list(a.get_xticks()) == [400, 800, 1200]
    assert list(a.get_yticks()) == []
    assert a.lines[0].get_linewidth() == pytest.approx(1.74)
    # S1b-d: no y ticks, one y label, no 12.5 tick, the printed curve colours.
    assert [ax.get_ylabel() for ax in (b, c, d)] == ["Proportion", "", ""]
    assert all(list(ax.get_yticks()) == [] for ax in (b, c, d))
    assert list(d.get_xticks()) == [2.5, 5.0, 7.5, 10.0]
    assert d.get_xlabel() == "Aspect Ratio (nm)"
    assert c.lines[0].get_color() == "#3853A4"
    # S1e-g: published axes boxes (page pt -> figure fraction) and colour bars labelled at
    # every other contour level.
    x0, top, x1, bottom = 301.40, 270.01, 378.43, 340.36
    assert np.allclose(
        e.get_position().bounds,
        ((x0 - 72) / 468, 1 - (bottom - 120) / 380, (x1 - x0) / 468, (bottom - top) / 380),
    )
    for ax in (e, f, g):
        colorbar = ax.collections[0].colorbar
        assert np.allclose(colorbar.get_ticks(), colorbar.mappable.levels[::2])
        assert list(ax.get_xticks()) == [50, 100, 150, 200]
    assert f.get_ylabel() == "Diameters (nm)"


@pytest.mark.parametrize(
    ("limits", "expected_ticks"),
    [(S1_S2_LIMITS, [50, 100, 150, 200]), (S3_LIMITS, [20, 40, 60, 80])],
)
def test_population_panel_keeps_v0_tick_density(illustration, limits, expected_ticks):
    ax, colorbar = si.plot_population(
        LENGTHS, DIAMETERS, illustration.overlap.predicted, "Predicted Population", limits=limits
    )
    assert tuple(ax.figure.get_size_inches()) == (4.0, 3.0)
    assert ax.get_xlim() == limits["xlim"] and ax.get_ylim() == limits["ylim"]
    # plt.xticks(fontsize=18) in v0 left the locator sized for 10 pt labels
    ticks = ax.get_xticks()
    lo, hi = limits["xlim"]
    assert list(ticks[(ticks >= lo) & (ticks <= hi)]) == expected_ticks
    assert colorbar.formatter(0.002, 0) == r"$2.00 \times 10^{-3}$"


def test_si_s2_grid(illustration):
    fig = si.plot_si_s2([illustration, illustration])
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["Measured Population", "Measured Population Projected"] * 2
    assert len(fig.axes) == 8  # 4 panels + 4 colour bars


def test_si_s3_table_and_panels(illustration):
    row = {
        "illustration": illustration,
        "fit_type": "len_dia_correlation",
        "truth_summary": "42.0(9.0) 11.0(2.5) 3.8(0.9)",
        "prediction_summary": "40.0(8.0) 12.0(2.0) 3.3(0.7)",
    }
    fig = si.plot_si_s3({"a": row, "b": row})
    texts = [
        cell.get_text().get_text()
        for ax in fig.axes
        for table in ax.tables
        for cell in table.get_celld().values()
    ]
    assert f"{illustration.overlap.overlap:g}" in texts
    assert "Predictions 42.0(9.0) 11.0(2.5) 3.8(0.9)" in texts
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["Predicted Population", "Measured Population Projected", "Overlap Matrix"] * 2
    panel = next(ax for ax in fig.axes if ax.get_title() == "Overlap Matrix")
    # As published: 10-75 nm, so the last length tick is 60 (v0's code: 10-80, tick 80).
    assert panel.get_xlim() == (10, 75)
    assert panel.get_ylim() == S3_LIMITS["ylim"]
    ticks = panel.get_xticks()
    assert list(ticks[(ticks >= 10) & (ticks <= 75)]) == [20, 40, 60]


def test_si_s4():
    wavelengths = np.arange(401.0, 1300.0)
    curve = np.exp(-(((wavelengths - 1060) / 80) ** 2))
    comparison = si_extra.SpectrumComparison("toy", wavelengths, curve, curve, np.zeros((46, 491)))
    ax = si.plot_si_s4(comparison)
    assert [line.get_label() for line in ax.lines] == [
        "Recreation From Simulations",
        "Sample Spectrum",
    ]
    assert ax.get_title() == "Recration From Simualtions Using Measured Sizes"


def _s7_case(with_components: bool = True) -> si_extra.CompositeFit:
    """A toy SI S7 case: rods (+ spheres + growth solution) and their overlap with a truth."""
    wavelengths = np.arange(401, 1301)
    rods = np.exp(-(((wavelengths - 785) / 60) ** 2))
    spheres = 0.5 * np.exp(-(((wavelengths - 525) / 40) ** 2)) if with_components else None
    growth = 0.18 * np.linspace(1, 0, len(wavelengths)) if with_components else None
    total = rods + (spheres + growth if with_components else 0)
    population = bivariate_gaussian_len_dia(
        LENGTHS, DIAMETERS, [8.3, 31.5], [[0.64, 0.5], [0.5, 10.9]]
    )
    truth = (33.0, 8.7, 9.6, 2.5, 3.5, 0.7)
    return si_extra.CompositeFit(
        label="3. TEM spheres (0.491)" if with_components else "1. Rods only",
        wavelengths=wavelengths,
        sample=total / total.max(),
        prediction=total / total.max(),
        rods=rods,
        spheres=spheres,
        growth_solution=growth,
        sphere_fraction=0.5 if with_components else 0.0,
        growth_solution_fraction=0.18 if with_components else 0.0,
        parameters={"L": 31.5, "sL": 3.3, "D": 8.3, "sD": 0.8, "rho": 0.2},
        best_start="x0 1",
        starts=pd.DataFrame(),
        population=population,
        size_statistics=(31.54, 3.31, 8.3, 0.78, 3.83, 0.49),
        truth=truth,
        overlap=overlap_with_projected_normal(population, truth),
    )


def test_si_s7_follows_v0_fit_jakob_styling():
    case = _s7_case()
    ax = si.plot_si_s7(case)
    lines = ax.lines
    assert [line.get_label() for line in lines] == [
        "Prediction",
        "Sample",
        "Pure Spheres",
        "Pure Rods",
        "Growth Solution",
    ]
    assert [line.get_color() for line in lines] == [
        "#1f77b4",
        "red",
        "darkorange",
        "black",
        "purple",
    ]
    assert [line.get_linestyle() for line in lines] == ["-", "-", "--", "--", "--"]
    assert [line.get_linewidth() for line in lines] == [4, 4, 3, 3, 3]
    assert ax.get_title() == "Predicted VS Sample"
    assert ax.title.get_fontsize() == 28
    assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() == 22
    assert ax.get_ylabel() == "Absorbance"
    assert ax.get_legend().get_texts()[0].get_fontsize() == 16
    assert tuple(ax.figure.get_size_inches()) == (7.0, 6.0)
    np.testing.assert_array_equal(lines[3].get_ydata(), case.rods)


def test_si_s7_draws_only_the_components_of_the_case():
    ax = si.plot_si_s7(_s7_case(with_components=False))
    assert [line.get_label() for line in ax.lines] == ["Prediction", "Sample", "Pure Rods"]
    assert [text.get_text() for text in ax.get_legend().get_texts()][-1] == "Pure Rods"


def test_si_s7_overlap_row_as_s3():
    case = _s7_case()
    fig = si.plot_si_s7_overlap(case)
    texts = [
        cell.get_text().get_text()
        for ax in fig.axes
        for table in ax.tables
        for cell in table.get_celld().values()
    ]
    assert "Predictions 33.0(8.7) 9.6(2.5) 3.5(0.7)" in texts
    assert "3. TEM spheres (0.491)" in texts
    assert "31.5(3.3) 8.3(0.8) 3.8(0.5)" in texts
    assert f"{case.overlap.overlap:g}" in texts
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert titles == ["Predicted Population", "Measured Population Projected", "Overlap Matrix"]
    for ax in fig.axes:
        if ax.get_title():
            assert ax.get_xlim() == (10, 150) and ax.get_ylim() == (5, 50)
    # The same row geometry as one row of S3.
    assert np.allclose(fig.get_size_inches(), (3 * 5.8, 3.7 + 0.7))


def test_si_s7_tem_particles():
    rng = np.random.default_rng(0)
    sphere_ratios = 1 + np.abs(rng.normal(0, 0.4, 300))
    sphere_lengths = rng.uniform(8, 30, 300)
    as_rods = sphere_ratios >= 1.45
    used = ~as_rods & (sphere_lengths > 15)
    discarded = ~used & ~as_rods
    rods = TEMSizes(np.full(200, 33.0), np.full(200, 9.6), np.full(200, 33.0 / 9.6))
    tem = si_extra.TEMSpheres(
        rods, sphere_lengths, sphere_ratios, used, as_rods, 0, int(discarded.sum()), np.ones(5), 0.5
    )
    ax = si.plot_si_s7_tem_particles(tem)
    labels = [text.get_text() for text in ax.get_legend().get_texts()]
    assert labels == [
        "Rods (200; long axis 33.0 nm)",
        f"Elongated, counted as rods ({as_rods.sum()}; long axis "
        f"{sphere_lengths[as_rods].mean():.1f} nm)",
        f"Spheres used ({used.sum()}; long axis {sphere_lengths[used].mean():.1f} nm)",
        f"Spheres discarded ({discarded.sum()}; long axis "
        f"{sphere_lengths[discarded].mean():.1f} nm)",
    ]
    # Spheres are drawn at (long axis, short axis); both axes share one scale.
    points = ax.collections[3].get_offsets()
    assert np.allclose(points[:, 0], sphere_lengths[discarded])
    assert np.allclose(points[:, 1], (sphere_lengths / sphere_ratios)[discarded])
    assert ax.get_xlim() == (0, 80) and ax.get_ylim() == (0, 40) and ax.get_aspect() == 1.0
    assert ax.get_xlabel() == "Length (nm)" and ax.get_ylabel() == "Diameter (nm)"


def test_si_s8_published_styling():
    wavelengths = np.linspace(300.0, 1850.0, 129)
    spherical = 1e-14 * np.exp(-(((wavelengths - 650) / 20) ** 2))
    flat = 1.5e-14 * np.exp(-(((wavelengths - 705) / 20) ** 2))
    ax = si.plot_si_s8(si_extra.TipGeometrySpectra(wavelengths, spherical, flat, 24.0, 56.988))
    assert [line.get_label() for line in ax.lines] == ["Spherical Tips", "Flat Tips"]
    assert [line.get_color() for line in ax.lines] == ["#1f77b4", "red"]
    assert ax.get_xlim() == (400, 1000)
    assert ax.get_title() == "Tip Geometry Comparison"
    assert ax.title.get_fontsize() == 18
    assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() == 16
    assert ax.get_ylabel() == "Absorbance"
    assert ax.get_legend().get_texts()[0].get_fontsize() == 14
    assert tuple(ax.figure.get_size_inches()) == (6.9, 5.8)
    np.testing.assert_array_equal(ax.lines[1].get_ydata(), flat)  # m^2, unscaled


def test_si_s5_and_s6():
    wavelengths = np.arange(450.0, 1150.0)
    traces = [Trace(label, wavelengths, np.linspace(0, 1, 700)) for label in ("a", "b")]
    ax = si.plot_si_s5(traces)
    assert ax.get_xlabel() == "Energy (nm)"
    assert [line.get_linewidth() for line in ax.lines] == [3, 3]
    ax = si.plot_si_s6(traces)
    assert ax.get_ylabel() == ""  # v0's wrong "Wavelength" y label (A7-19) is not drawn
    assert ax.get_title() == "Impact of NaBH4 Stock Solution"


def test_si_s9_colours_and_labels():
    wavelengths = np.arange(450, 1301)
    panels = [
        ReagentSlices(
            reagent,
            np.arange(n),
            [f"{reagent} : {i}" for i in range(n)],
            wavelengths,
            np.ones((n, wavelengths.size)),
            np.full((n, wavelengths.size), 0.1),
        )
        for reagent, n in (("CTAB", 8), ("HQ", 9))
    ]
    fig = si.plot_si_s9(panels)
    left, right = fig.axes
    assert left.get_ylabel() == "Absorption (O.D.)" and right.get_ylabel() == ""
    assert np.allclose(right.lines[0].get_color(), si.S9_COLORS[0])
    # seaborn color_palette("Spectral", 9) reversed: first colour = Spectral(0.9)
    assert np.allclose(si.S9_COLORS[0], plt.colormaps["Spectral"](0.9)[:3])
    assert si.S9_COLORS.shape == (9, 3)


def test_table_s1_layout():
    table = si_extra.table_s1()
    assert list(table.index[:3]) == ["Elastic Net", "Bayesian Ridge", "Kernel Ridge"]
    assert table.loc["Gaussian Process (not in SI)", "Parameter 1"] == "alpha"
    assert table.loc["Bayesian Ridge", "Values 1"] == str(PARAM_GRID["BR"]["alpha_init"])
    assert table.loc["Elastic Net", "Parameter 3"] == ""


def test_table_s2_layout_and_published_values():
    scores = pd.DataFrame({"ENET": np.full(6, 0.21112944)}, index=list(si_extra.OUTPUT_LABELS))
    table = si_extra.table_s2_si_layout(scores)
    assert list(table.columns) == list(si_extra.OUTPUT_LABELS.values())
    assert table.loc["Elastic Net"].tolist() == [21.1] * 6
    published = si_extra.published_table_s2()
    assert published.shape == (7, 6)
    ar_mean = si_extra.OUTPUT_LABELS["Predicted AR Mean"]
    assert published.loc["Gradient Boosting", ar_mean] == 10.2
