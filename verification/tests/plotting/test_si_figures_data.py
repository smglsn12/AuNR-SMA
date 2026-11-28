"""Build SI Figures S1, S2, S4, S5, S7 and S8 with the v1 data and plotting functions.

The colour-bar scales are checked against the published panels (and v0's Figure 1
notebook cell 13 outputs for the Long Rod), which pins the contour levels.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.contour import ContourSet

from aunr_sma import legacy
from aunr_sma.analysis import figure_data, si_extra
from aunr_sma.config import data_dir
from aunr_sma.core.preprocessing import smooth_spectrum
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


@pytest.fixture(scope="module")
def published_s7(fixtures_dir: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Curves digitised from the published S7 (5 nm grid; NaN where not visible)."""
    fixture = json.loads((fixtures_dir / "analysis" / "si_s7_published.json").read_text())
    curves = {
        name: np.array([np.nan if v is None else v for v in values], dtype=float)
        for name, values in fixture["curves"].items()
    }
    return np.array(fixture["wavelength_nm"], dtype=float), curves


def _rms_to_published(wavelengths, values, grid, published) -> tuple[float, float]:
    """RMS and largest deviation of a v1 curve from a digitised one, where visible."""
    on_grid = np.interp(grid, wavelengths, values, left=np.nan)
    visible = ~np.isnan(published) & ~np.isnan(on_grid)
    residual = on_grid[visible] - published[visible]
    return float(np.sqrt(np.mean(residual**2))), float(np.abs(residual).max())


def test_si_s7_sample_identification(published_s7):
    """S7: of the 52 post-clean spectra, only H2_nimbus_052621 matches the published sample."""
    grid, published = published_s7
    table = pd.read_csv(data_dir() / si_extra.S7_SPECTRA_CSV).set_index("Name")
    wavelengths = np.array([float(column[1:]) for column in table.columns])
    rms = {}
    for name, row in table.iterrows():
        absorbance = row.to_numpy(dtype=float) - row.min()
        smoothed = smooth_spectrum(absorbance / absorbance.max(), (101, 3))[0]
        rms[name] = _rms_to_published(wavelengths, smoothed, grid, published["sample"])[0]
    ranked = sorted(rms, key=rms.get)
    assert ranked[0] == si_extra.S7_SAMPLE
    assert rms[ranked[0]] < 0.01
    assert rms[ranked[1]] > 5 * rms[ranked[0]]


def test_si_s7_rebuild(published_s7):
    """S7 (rebuilt approximately): every curve near the digitised published one.

    Observed RMS: sample 0.006, prediction 0.010, rods 0.017, spheres 0.019, growth
    solution 0.004; the tolerances leave about 50 % headroom. The digitisation itself is
    good to about 0.005 (more on steep edges).
    """
    grid, published = published_s7
    s7 = si_extra.si_s7_recreation()
    assert s7.name == "H2_nimbus_052621"
    assert (s7.wavelengths[0], s7.wavelengths[-1], len(s7.wavelengths)) == (401, 1300, 900)
    assert s7.rods_fitted
    assert s7.sphere_fraction == pytest.approx(0.448, abs=0.005)
    assert s7.growth_solution_fraction == pytest.approx(0.178, abs=0.005)
    # The published "Growth Solution" starts at 0.177 (its normalised maximum is at 401 nm).
    assert s7.growth_solution[0] == pytest.approx(s7.growth_solution_fraction)
    assert s7.wavelengths[np.argmax(s7.prediction)] == s7.wavelengths[np.argmax(s7.rods)] == 785
    tolerances = {
        "sample": 0.01,
        "prediction": 0.015,
        "rods": 0.025,
        "spheres": 0.03,
        "growth_solution": 0.008,
    }
    for name, tolerance in tolerances.items():
        rms, _ = _rms_to_published(s7.wavelengths, getattr(s7, name), grid, published[name])
        assert rms < tolerance, name
    si.plot_si_s7(s7)


def test_si_s7_tem_histogram_rods_peak_too_blue(published_s7):
    """The plain TEM histogram (the S4 method) peaks 20 nm blue of the published rods."""
    grid, published = published_s7
    s7 = si_extra.si_s7_recreation(fit_rods=False)
    assert s7.rod_parameters == s7.tem_parameters
    assert s7.wavelengths[np.argmax(s7.rods)] == 765
    rms, _ = _rms_to_published(s7.wavelengths, s7.rods, grid, published["rods"])
    assert rms > 0.09


def test_si_s8_matches_published(fixtures_dir: Path):
    """S8 (rebuilt from the authors' simulations): both curves on the digitised published ones.

    Observed RMS (units of 1e-14 m^2): spherical tips 0.0063, flat tips 0.0081, about 0.6 %
    of the peaks; the tolerances leave about 50 % headroom. The largest deviations (0.04)
    sit on the steep peak flanks, where a 1 nm digitisation error dominates.
    """
    fixture = json.loads((fixtures_dir / "analysis" / "si_s8_published.json").read_text())
    grid = np.array(fixture["wavelength_nm"], dtype=float)
    s8 = si_extra.si_s8_tip_geometry()
    for name, tolerance in (("spherical_tips", 0.010), ("flat_tips", 0.012)):
        published = np.array(
            [np.nan if v is None else v for v in fixture["curves"][name]], dtype=float
        )
        visible = ~np.isnan(published)  # bins with no curve column are null
        v1 = np.interp(grid, s8.wavelengths, getattr(s8, name) / 1e-14)
        rms = np.sqrt(np.mean((v1[visible] - published[visible]) ** 2))
        assert rms < tolerance, name
    si.plot_si_s8(s8)


def test_si_s5():
    """S5: fresh vs 7-day-old NaBH4 stock (manual syntheses, KI-097), min-max normalised."""
    traces = nabh4.si_s5_data()
    assert [t.label for t in traces] == [
        "Fresh NaBH4 In Diglyme",
        "7 Day Old NaBH4 Stock In Diglyme",
    ]
    for trace in traces:
        assert trace.values.min() == 0.0 and trace.values.max() == 1.0
    ax = si.plot_si_s5(traces)
    assert len(ax.lines) == 2
