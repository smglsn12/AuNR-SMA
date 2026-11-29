"""Smoke tests of the main-text figure functions (Figs 1-4).

The synthetic tests check that every plotting function draws on tiny inputs, returns
its matplotlib objects, draws onto a supplied axes without creating figures and leaves
the global matplotlib settings alone. No dataset is needed; the dataset check of Fig 2i
and Fig 4j-l is in ``verification/tests/plotting/test_main_figures_data.py``.
"""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes

from aunr_sma.analysis.figure_data import HistogramData, OverlapHistogram
from aunr_sma.analysis.validation import OverlapSummary
from aunr_sma.core.grids import default_diameters, default_lengths
from aunr_sma.plotting import fig1, fig2, fig3, fig4
from aunr_sma.workflows.application1 import FIG3_PARAMETERS, ContourPanel
from aunr_sma.workflows.application2 import FIG3EH_PUBLISHED_SETTINGS, ParityData

RNG = np.random.default_rng(0)


@pytest.fixture(autouse=True)
def _close_figures_and_check_rcparams():
    before = dict(matplotlib.rcParams)
    yield
    plt.close("all")
    assert dict(matplotlib.rcParams) == before, "a plotting function changed rcParams"


def _population() -> np.ndarray:
    lengths, diameters = np.meshgrid(default_lengths(), default_diameters())
    return np.exp(-(((lengths - 100) / 20) ** 2) - ((diameters - 20) / 4) ** 2)


def _histogram(values: np.ndarray, bins: int = 10) -> HistogramData:
    counts, edges = np.histogram(values, bins=bins)
    return HistogramData(values, counts, edges)


# ------------------------------------------------------------------------------ Fig 1


def test_fig1_single_particle_spectra_and_grid():
    # A broadcast view stands in for the 46 x 491 x 1299 profile matrix (no memory).
    profiles = np.broadcast_to(np.exp(-(((np.arange(1299) - 600) / 30) ** 2)), (46, 491, 1299))
    spectra = fig1.single_particle_spectra(profiles, [(110, 21), (10, 5), (500, 50)])
    assert [s.label for s in spectra] == ["110x21nm", "10x5nm", "500x50nm"]
    assert spectra[0].wavelengths[0] == 401 and spectra[0].intensity.shape == (1299,)
    with pytest.raises(ValueError, match="not on the profile grid"):
        fig1.single_particle_spectra(profiles, [(9, 21)])
    fig = fig1.plot_profile_matrix(profiles)
    assert len(fig.axes) == 9 and fig.axes[3].get_title() == "110x21nm"
    assert fig.axes[3].lines[0].get_color() == "g"
    _, ax = plt.subplots()
    assert fig1.plot_single_particle(spectra[0], ax=ax) is ax


def test_fig1_sample_spectrum(tmp_path: Path):
    path = tmp_path / "rod.csv"
    wavelengths = np.arange(401, 1300)
    pd.DataFrame({"Wavelength nm.": wavelengths, "Abs.": 0.2 + np.sin(wavelengths / 100)}).to_csv(
        path, index=False
    )
    x, y = fig1.sample_spectrum(path)
    assert len(x) == len(y) == 899
    assert y.min() == 0.0 and y.max() == 1.0


def test_fig1_population_and_prediction_vs_sample():
    ax, colorbar = fig1.plot_predicted_population(
        default_lengths(), default_diameters(), _population(), fit_values=[100, 20, 20, 4]
    )
    assert isinstance(ax, Axes) and len(colorbar.get_ticks()) == 0
    assert len(ax.collections) >= 3  # contours, markers, guide lines
    assert ax.get_xlim() == (10, 200) and ax.get_ylim() == (5, 40)
    wl = np.arange(401, 1300, dtype=float)
    singles = [
        fig1.SingleParticleSpectrum(L, 21, wl, np.exp(-(((wl - 900 - L) / 20) ** 2)))
        for L in (110, 121, 132)
    ]
    ax = fig1.plot_prediction_vs_sample(wl, wl / wl.max(), wl / wl.max(), singles)
    assert [t.get_text() for t in ax.get_legend().get_texts()][2:] == [s.label for s in singles]
    # dotted curves: max-normalised and scaled by 0.75, 1, 0.75 (v0 cell 12)
    assert [line.get_ydata().max() for line in ax.lines[2:]] == pytest.approx([0.75, 1, 0.75])


# ------------------------------------------------------------------------------ Fig 2


def test_fig2_panels():
    wl = np.arange(401, 1300, dtype=float)
    assert isinstance(fig2.plot_sample_spectrum(wl, wl / wl.max()), Axes)
    values = RNG.normal(100, 20, 200)
    x = np.linspace(0, 200, 50)
    panel = {"histogram": _histogram(values, 20), "x": x, "pdf": np.exp(-((x - 100) ** 2))}
    axes = fig2.plot_size_distributions({"Length": panel, "Diameter": panel, "Aspect Ratio": panel})
    assert [ax.get_title() for ax in axes] == [
        "Length Distribution",
        "Diameter Distribution",
        "Aspect Ratio Distribution",
    ]
    true = RNG.uniform(30, 100, 8)
    parity = {"parameter": "len_mean", "points": {"HT": (true, true), "literature": (true, true)}}
    ax = fig2.plot_parity(parity)
    assert ax.get_xlim() == (20, 135) and len(ax.collections) == 2
    overlaps = list(RNG.uniform(0, 0.8, 20))
    counts, edges = np.histogram(overlaps, bins=15)
    summary = OverlapSummary(float(np.mean(overlaps)), 0.0, 0.0, overlaps, ["s"] * 20)
    ax = fig2.plot_overlap_histogram(OverlapHistogram(summary, counts, edges))
    assert [p.get_height() for p in ax.patches] == counts.tolist()


def test_fig2_draws_on_given_axes_without_new_figures():
    fig, axes = plt.subplots(1, 2)
    true = np.array([1.0, 1.1])
    parity = {"parameter": "ar_std", "points": {"HT": (true, true), "literature": (true, true)}}
    assert fig2.plot_parity(parity, ax=axes[0]) is axes[0]
    assert plt.get_fignums() == [fig.number]


def test_fig2ad_published_style():
    wl = np.arange(401, 1300, dtype=float)
    ax = fig2.style_sample_spectrum_as_published(fig2.plot_sample_spectrum(wl, wl / wl.max()))
    assert ax.get_title() == ax.get_ylabel() == "" and len(ax.get_yticks()) == 0
    assert list(ax.get_xticks()) == [600, 900, 1200] and ax.get_xlim() == (390, 1310)
    values = RNG.normal(5, 1, 200)
    x = np.linspace(0, 250, 50)
    panel = {"histogram": _histogram(values, 20), "x": x, "pdf": np.exp(-((x - 5) ** 2))}
    drawn = fig2.plot_size_distributions(
        {"Length": panel, "Diameter": panel, "Aspect Ratio": panel}
    )
    axes = fig2.style_size_distributions_as_published(drawn)
    assert [ax.get_xlabel() for ax in axes] == ["Length (nm)", "Diameter (nm)", "Aspect Ratio"]
    assert [list(ax.get_xticks()) for ax in axes] == list(fig2.FIG2BD_PUBLISHED_XTICKS.values())
    assert all(ax.get_title() == ax.get_ylabel() == "" for ax in axes)
    assert all(len(ax.get_yticks()) == 0 for ax in axes)


# ------------------------------------------------------------------------------ Fig 3


def test_fig3_contour_parity_and_histogram():
    hq = RNG.uniform(0.3, 3.8, 12)
    silver = RNG.choice([25.0, 50.0, 75.0], 12)
    for parameter, (levels, ticks) in FIG3_PARAMETERS.items():
        values = RNG.uniform(levels[1], levels[-2], 12)
        panel = ContourPanel(
            parameter, [f"W{i}" for i in range(12)], hq, silver, values, levels, ticks, (20, 79)
        )
        ax, colorbar = fig3.plot_synthesis_contour(panel)
        assert ax.get_xlim() == (0, 4) and list(colorbar.get_ticks()) == pytest.approx(ticks)
        assert (ax.get_xlabel() != "") == (parameter == "AR Std")
    y = RNG.uniform(30, 90, 10)
    parity = ParityData("Predicted Length Mean", [], [], y, y * 1.1, y[:3], y[:3], {})
    ax = fig3.plot_ml_parity(parity)
    assert ax.get_title() == "Predicted Length Mean"
    assert ax.get_xlim() == ax.get_ylim()
    ax = fig3.plot_unlabeled_histogram(_histogram(y), fig3.UNLABELED_TITLES["3i"])
    assert ax.get_title() == "len means"


def test_fig3eh_published_style():
    assert list(fig3.FIG3EH_PUBLISHED_LABELS) == list(FIG3EH_PUBLISHED_SETTINGS)
    assert list(fig3.FIG3EH_PUBLISHED_TICKS) == list(FIG3EH_PUBLISHED_SETTINGS)
    y = np.linspace(0.54, 1.61, 10)  # the AR SD range, around the published ticks
    parity = ParityData("Predicted AR Std", [], [], y, y * 0.95, y[:3], y[:3], {})
    ax = fig3.plot_ml_parity(parity)
    limits = ax.get_xlim()
    fig3.style_ml_parity_as_published(ax, parity.output)
    assert ax.get_title() == "" and ax.get_legend() is None
    assert (ax.get_xlabel(), ax.get_ylabel()) == (
        "AuNP-SMA Predicted \u03c3AR",
        "ML Predicted \u03c3AR",
    )
    assert list(ax.get_xticks()) == list(ax.get_yticks()) == [0.6, 1.0, 1.4]
    assert ax.get_xlim() == ax.get_ylim() == limits  # data, lines and limits untouched


def test_fig3il_published_style():
    values = np.array([0.45, 0.7, 0.75, 0.95, 1.0, 1.05, 1.35])
    edges = np.arange(0.4, 1.41, 0.1)
    histogram = HistogramData(values, np.histogram(values, edges)[0], edges)
    ax = fig3.plot_unlabeled_histogram(histogram, fig3.UNLABELED_TITLES["3l"])
    xlim = ax.get_xlim()
    bars = [patch.get_height() for patch in ax.patches]
    fig3.style_unlabeled_histogram_as_published(ax, "3l")
    assert ax.get_title() == ""
    assert (ax.get_xlabel(), ax.get_ylabel()) == ("\u03c3AR", "# Spectra")
    assert list(ax.get_xticks()) == [0.4, 0.8, 1.2]
    assert list(ax.get_yticks()) == [0, 4, 8, 12]
    assert ax.xaxis.label.get_size() == ax.get_xticklabels()[0].get_size() == 24
    # The bars are untouched; only the y ticks may widen the view to the published 0-12.
    assert [patch.get_height() for patch in ax.patches] == bars
    assert ax.get_xlim() == xlim


# ------------------------------------------------------------------------------ Fig 4


def test_fig4_panels():
    wl = np.arange(350, 1300, dtype=float)
    panel = {"wavelengths": wl, "absorbance": wl / wl.max(), "title": "T", "vline": 795}
    ax = fig4.plot_example_spectrum(panel)
    assert ax.get_xlim() == (350, 1350) and len(ax.collections) == 1  # the cutoff line
    assert not fig4.plot_example_spectrum({**panel, "vline": None}).collections

    # fit_results[...][0][1][k][6] holds one [L, sL, D, sD, rho, chi2] row per evaluation
    fits = [[None] * 6 + [[[50.0 + k + i, 0, 0, 0, 0, 0] for i in range(5)]] for k in range(8)]
    output = SimpleNamespace(fit_results={"len_dia_correlation": [[None, fits, []]]})
    trajectories = fig4.fit_trajectories(output)
    assert [t[0] for t in trajectories] == [51.0, 54.0, 57.0]
    ax = fig4.plot_fit_trajectories(trajectories, "One Stable Fit")
    assert len(ax.lines) == 3

    ax, colorbar = fig4.plot_population_density(
        default_lengths(), default_diameters(), _population()
    )
    assert ax.get_ylim() == (10, 40) and ax.get_xlim() == (10, 200)

    frame = pd.DataFrame(
        {"cutoff": [700, 710, 720], "mean_variable": [0.1, 0.2, 0.3], "n_variable": [9, 5, 1]}
    )
    ax, colorbar = fig4.plot_edge_cutoff(frame)
    assert [p.get_height() for p in ax.patches] == [0.1, 0.2, 0.3]
    assert colorbar.mappable.norm.vmax == 9

    ax = fig4.plot_overlap_bars([0.3, 0.1], ["Blue Cutoff", "Red Cutoff"], "Overlap Method")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Blue Cutoff", "Red Cutoff"]
