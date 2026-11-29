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


@pytest.fixture(scope="module")
def s7_cases() -> si_extra.S7Cases:
    """The three S7 cases (each fitted on first access)."""
    return si_extra.si_s7_cases()


def test_si_s7_inputs_match_published(s7_cases, published_s7):
    """S7 sample and growth solution (Savitzky-Golay 251, 1) against the published panel.

    Observed: sample RMS 0.0064; growth-solution shape RMS 0.0011 after the best scaling
    (0.176). The digitisation itself is good to about 0.005 (more on steep edges).
    """
    grid, published = published_s7
    wavelengths = s7_cases.wavelengths
    assert (wavelengths[0], wavelengths[-1], len(wavelengths)) == (401, 1300, 900)
    rms, _ = _rms_to_published(wavelengths, s7_cases.sample, grid, published["sample"])
    assert rms < 0.008
    shape = np.interp(grid, wavelengths, s7_cases.growth_solution, left=np.nan)
    visible = ~np.isnan(shape) & ~np.isnan(published["growth_solution"])
    shape, target = shape[visible], published["growth_solution"][visible]
    scaled = shape * (shape @ target) / (shape @ shape)
    assert np.sqrt(np.mean((scaled - target) ** 2)) < 0.0016
    # The paper's start points: peak 784 nm -> aspect-ratio guess 3.83.
    assert s7_cases.start_points[0][2] == pytest.approx(50 / ((784 - 420) / 95), abs=0.01)


def test_si_s7_sphere_cells_and_tem_spheres(s7_cases):
    """513 of 637 sphere cells valid, 18 isolated ones filled (KI-098); 1398 spheres imply 0.509."""
    n_points = len(s7_cases.wavelengths)
    assert si_extra.valid_sphere_cells(s7_cases.sphere_profiles, n_points).sum() == 513
    assert si_extra.usable_sphere_profiles(s7_cases.sphere_profiles, n_points)[1].sum() == 531
    tem = s7_cases.tem
    assert len(tem.rods) == 2358 and len(tem.lengths) == 2848
    assert (tem.used.sum(), tem.as_rods.sum(), tem.too_small, tem.on_invalid_cells) == (
        1398,
        179,
        211,
        1060,
    )
    assert tem.amount == pytest.approx(0.509, abs=0.002)
    assert tem.lengths[tem.used].mean() == pytest.approx(20.6, abs=0.05)
    # The discarded spheres are the small ones: none has a long axis of 18 nm or more.
    assert tem.lengths[~tem.used & ~tem.as_rods].max() < 18
    assert s7_cases.truth == (33.0, 8.7, 9.6, 2.5, 3.5, 0.7)
    si.plot_si_s7_tem_particles(tem)


def test_si_s7_rods_only(s7_cases):
    """Case 1: rods alone; all 9 starts agree on rods far larger than TEM (overlap ~0.001)."""
    case = s7_cases.rods_only
    assert not case.starts["rejected"].any()
    assert case.parameters["L"] == pytest.approx(115.1, abs=0.5)
    assert case.parameters["D"] == pytest.approx(39.3, abs=0.5)
    assert case.spheres is None and case.growth_solution is None
    assert case.overlap.overlap < 0.01
    si.plot_si_s7(case)
    si.plot_si_s7_overlap(case)


def test_si_s7_tem_informed_is_the_panel(s7_cases):
    """Case 3 (the SI panel): TEM sphere amount fixed; the closest case to TEM (overlap ~0.19)."""
    case = s7_cases.tem_informed
    assert not case.starts["rejected"].any()
    assert case.sphere_fraction == s7_cases.tem.amount
    assert case.parameters["L"] == pytest.approx(28.2, abs=0.5)
    assert case.parameters["D"] == pytest.approx(7.4, abs=0.5)
    assert case.growth_solution_fraction == pytest.approx(0.300, abs=0.005)
    assert case.overlap.overlap == pytest.approx(0.194, abs=0.01)
    assert case.wavelengths[np.argmax(case.prediction)] == 784
    si.plot_si_s7(case)
    si.plot_si_s7_overlap(case)


#: Case 2 best fit (L, sL, D, sD, rho, sphere D, sD, AR, sAR, rho, f_s, f_gs) of the
#: 54-start sweep (``si_s7_cases().a_priori``, about 8 minutes): 47 of 54 starts accepted,
#: 18 of them at this fit; near-equal alternatives with rods of 74.8 x 21.4, 73.1 x 20.7 and
#: 71.0 x 20.1 nm (reduced chi-square 0.750-0.769); 7 starts rejected by the bound-hit rule.
S7_A_PRIORI_BEST = (
    73.72751659675957,
    7.182704035145786,
    20.969726581576104,
    2.2640072361129095,
    0.20000000000100054,
    12.000007495956611,
    18.937180828775478,
    1.1797736820565536,
    0.12692071254338244,
    0.7999999999999999,
    0.4277596611529772,
    0.1779064123519452,
)


def test_si_s7_a_priori_best_fit(s7_cases):
    """Case 2 at its recorded best fit: one model evaluation, no fitting.

    The 54-start sweep takes about 8 minutes and runs only in the notebook. Its best fit is
    the best spectral fit of the three cases, with rods twice the TEM length.
    """
    case = s7_cases.evaluate_a_priori(S7_A_PRIORI_BEST)
    residual = case.prediction - case.sample
    reduced_chi2 = np.sum(residual**2 / 0.01**2) / (len(residual) - len(S7_A_PRIORI_BEST))
    assert reduced_chi2 == pytest.approx(0.745, abs=0.002)
    assert np.sqrt(np.mean(residual**2)) == pytest.approx(0.0086, abs=0.0002)
    assert case.overlap.overlap == pytest.approx(0.0008, abs=0.0002)
    assert (case.sphere_fraction, case.growth_solution_fraction) == pytest.approx(
        (0.428, 0.178), abs=0.001
    )
    si.plot_si_s7(case)
    si.plot_si_s7_overlap(case)


def test_si_s8_matches_published(fixtures_dir: Path):
    """S8 (rebuilt from SCUFF-EM simulations): both curves on the digitised published ones.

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
