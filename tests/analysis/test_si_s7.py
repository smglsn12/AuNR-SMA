"""SI S7 rebuild (sphere-cell validity, TEM spheres, multistart fitter) on synthetic data."""

import numpy as np
import pytest

from aunr_sma.analysis import si_extra
from aunr_sma.analysis.si_extra import fit_from_starts, tem_spheres, valid_sphere_cells
from aunr_sma.core.grids import SIMULATION_WAVELENGTHS, default_diameters, default_lengths
from aunr_sma.io.profiles import SPHERE_ASPECT_RATIOS, SPHERE_DIAMETERS

N_POINTS = 200  # 401-600 nm: covers the synthetic sphere peaks (525-600 nm)
WAVELENGTHS = SIMULATION_WAVELENGTHS[:N_POINTS]


def _lorentz(centre: np.ndarray, width: float) -> np.ndarray:
    return 1 / (1 + ((WAVELENGTHS - centre[..., None]) / width) ** 2)


@pytest.fixture(scope="module")
def rod_profiles() -> np.ndarray:
    # Toy rods: one peak whose position grows with aspect ratio and diameter, area ~ volume.
    dia, length = np.meshgrid(default_diameters(), default_lengths(), indexing="ij")
    ratio = length / dia
    profiles = (dia**2 * length)[..., None] * _lorentz(420 + 25 * ratio + 0.5 * dia, 15.0)
    return np.where((ratio >= 1)[..., None], profiles, 0.0)


@pytest.fixture(scope="module")
def sphere_profiles() -> np.ndarray:
    # Toy spheres, all valid: a plasmon peak at 525-595 nm on a decaying interband background
    # (about 40 % of the peak at 401 nm), area ~ volume.
    ratio, dia = np.meshgrid(SPHERE_ASPECT_RATIOS, SPHERE_DIAMETERS, indexing="ij")
    background = 0.4 * np.exp(-(WAVELENGTHS - 401) / 150)
    plasmon = _lorentz(520 + 30 * (ratio - 1) + 0.5 * dia, 40.0)
    return (dia**3)[..., None] * (plasmon + background)


def test_valid_sphere_cells_flag_empty_negative_and_misshapen_cells(sphere_profiles):
    profiles = sphere_profiles.copy()
    shape = profiles[3, 40] / profiles[3, 40].max()
    broken = {
        (0, 0): np.zeros(N_POINTS),  # empty
        (1, 5): np.where(np.arange(N_POINTS) == 150, -0.01, shape),  # negative dip
        (2, 10): _lorentz(np.array(450.0), 40.0) + 0.3,  # peak below 500 nm
        (3, 20): shape + 2.0,  # 401 nm above 80 % of the peak
        (4, 30): _lorentz(np.array(560.0), 15.0),  # 401 nm below 15 % of the peak
    }
    for cell, values in broken.items():
        profiles[cell] = values
    valid = valid_sphere_cells(profiles, N_POINTS)
    expected = np.ones(profiles.shape[:2], dtype=bool)
    for cell in broken:
        expected[cell] = False
    np.testing.assert_array_equal(valid, expected)


def _tem_table(swap_classes: bool = False) -> dict[str, np.ndarray]:
    """A .mat 'lengths' table: (length, width, AR, class); class 2 = rods unless swapped."""
    spheres = [
        (30.0, 25.0),  # long axis 30 nm, AR 1.2: cell (2, 20); a short-axis D would be 25
        (30.2, 25.1),  # the same cell
        (20.4, 20.0),  # AR 1.02: cell (0, 10)
        (8.0, 7.5),  # long axis below 9.5 nm
        (40.0, 20.0),  # AR 2.0, beyond the simulated 1.6
        (8.0, 4.0),  # both
        (50.0, 50.0 / 1.1),  # AR 1.1: cell (1, 40), made invalid below
    ]
    rods = [(40.0, 10.0), (45.2, 11.4)]  # 1 nm bins (D 10, L 40) and (D 11, L 45)
    sphere_class, rod_class = (2, 1) if swap_classes else (1, 2)
    rows = [(length, width, length / width, sphere_class) for length, width in spheres]
    rows += [(length, width, length / width, rod_class) for length, width in rods]
    return {"lengths": np.array(rows)}


@pytest.mark.parametrize("swap_classes", [False, True])
def test_tem_spheres_bin_on_the_long_axis_and_weigh_against_the_rods(
    rod_profiles, sphere_profiles, swap_classes
):
    profiles = sphere_profiles.copy()
    profiles[1, 40:42] = 0.0  # two adjacent empty cells: invalid and not filled
    tem = tem_spheres(_tem_table(swap_classes), rod_profiles, profiles, N_POINTS)
    # The rods are the class particles_from_mat keeps; the spheres are the other class.
    np.testing.assert_array_equal(tem.rods.lengths, [40.0, 45.2])
    np.testing.assert_array_equal(tem.used, [True, True, True, False, False, False, False])
    # Aspect ratio 1.45 or more: counted as rods, whatever the size.
    np.testing.assert_array_equal(tem.as_rods, [False, False, False, False, True, True, False])
    assert (tem.too_small, tem.on_invalid_cells) == (1, 1)
    np.testing.assert_allclose(tem.aspect_ratios[:2], [1.2, 30.2 / 25.1])
    spheres = 2 * profiles[2, 20] + profiles[0, 10]
    # The measured rods plus the elongated (40 x 20 nm) particle; the 8 x 4 nm one is below the
    # 5 nm rod grid.
    rods = rod_profiles[5, 30] + rod_profiles[6, 35] + rod_profiles[15, 30]
    np.testing.assert_allclose(tem.spectrum, spheres / spheres.max())
    assert tem.amount == pytest.approx(spheres.max() / rods.max())


def _toy_model(x: np.ndarray, *p: float) -> np.ndarray:
    height, centre, width, offset, slope = p
    return height * np.exp(-(((x - centre) / width) ** 2)) + offset + slope * x / 100


TOY_X = np.arange(100.0)
TOY_TRUTH = (1.0, 40.0, 10.0, 0.2, 0.1)
TOY_NAMES = ("height", "centre", "width", "offset", "slope")
TOY_LOWER = (0.0, 0.0, 1.0, 0.0, 0.0)
TOY_UPPER = (5.0, 100.0, 50.0, 1.0, 1.0)


def _toy_fit(upper=TOY_UPPER, target=None):
    target = _toy_model(TOY_X, *TOY_TRUTH) if target is None else target
    start = ("start", (0.5, 50.0, 15.0, 0.1, 0.03))
    return fit_from_starts(_toy_model, TOY_X, target, [start], (TOY_LOWER, upper), TOY_NAMES)


def test_fit_from_starts_recovers_a_toy_model():
    table = _toy_fit()
    row = table.loc["start"]
    np.testing.assert_allclose(row[list(TOY_NAMES)].to_numpy(float), TOY_TRUTH, atol=1e-6)
    assert row["reduced_chi2"] < 1e-6 and row["rms"] < 1e-6
    assert not row["rejected"]
    assert row["at_bounds"] == ""
    assert list(table.columns) == [*TOY_NAMES, "reduced_chi2", "rms", "rejected", "at_bounds"]


def test_bound_hit_rule_checks_only_the_first_four_parameters():
    # The offset (4th parameter) wants 0.2 but is capped at 0.15: rejected, as in the paper.
    capped = _toy_fit(upper=(5.0, 100.0, 50.0, 0.15, 1.0)).loc["start"]
    assert capped["offset"] == pytest.approx(0.15)
    assert capped["rejected"] and capped["reduced_chi2"] < 200
    assert capped["at_bounds"] == "offset"
    # The slope (5th, the correlation's place) at its bound is only listed, not rejected.
    capped = _toy_fit(upper=(5.0, 100.0, 50.0, 1.0, 0.05)).loc["start"]
    assert not capped["rejected"]
    assert capped["at_bounds"] == "slope"


def test_poor_fits_and_failed_fits_are_rejected(monkeypatch):
    wavy = _toy_model(TOY_X, *TOY_TRUTH) + 0.5 * np.sin(TOY_X / 5)
    poor = _toy_fit(target=wavy).loc["start"]
    # Rejected for its chi-square: no checked parameter sits at a bound.
    assert poor["rejected"] and poor["reduced_chi2"] > 200
    assert set(poor["at_bounds"].split(", ")) <= {"", "slope"}

    def give_up(*args, **kwargs):
        raise RuntimeError("Optimal parameters not found: maxfev reached")

    monkeypatch.setattr(si_extra, "curve_fit", give_up)
    failed = _toy_fit().loc["start"]
    assert failed["rejected"]
    assert np.isnan(failed[list(TOY_NAMES)].to_numpy(float)).all()


def test_usable_sphere_profiles_fill_isolated_cells_only(sphere_profiles):
    profiles = sphere_profiles.copy()
    profiles[2, 30] = 0.0  # isolated: neighbours 29 and 31 valid
    profiles[3, 10:13] = 0.0  # a run of empty cells: not filled
    filled, usable = si_extra.usable_sphere_profiles(profiles, N_POINTS)
    assert usable[2, 30] and not usable[3, 10:13].any()
    diameter = SPHERE_DIAMETERS[30]
    expected = 0.5 * sum(
        profiles[2, 30 + step] * (diameter / (diameter + step)) ** 3 for step in (-1, 1)
    )
    np.testing.assert_allclose(filled[2, 30], expected)
    assert not filled[3, 10:13].any()
