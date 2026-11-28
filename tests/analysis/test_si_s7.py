"""SI S7 rebuild (rods + spheres + growth solution) on synthetic profiles; no dataset."""

import numpy as np
import pytest

from aunr_sma.analysis.overlap import tem_population_matrix
from aunr_sma.analysis.si_extra import fit_sphere_sizes, recreate_spheres_growth_solution
from aunr_sma.core.grids import SIMULATION_WAVELENGTHS, default_diameters, default_lengths
from aunr_sma.core.population import bivariate_gaussian_len_dia
from aunr_sma.io.profiles import SPHERE_ASPECT_RATIOS, SPHERE_DIAMETERS
from aunr_sma.io.tem import TEMSizes

N_POINTS = 200  # 401-600 nm: enough for the 501-575 nm sphere window
WAVELENGTHS = SIMULATION_WAVELENGTHS[:N_POINTS]
SPHERES = (25.0, 4.0, 1.2, 0.2, 0.5)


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
    ratio, dia = np.meshgrid(SPHERE_ASPECT_RATIOS, SPHERE_DIAMETERS, indexing="ij")
    return (dia**3)[..., None] * _lorentz(480 + 40 * (ratio - 1) + 0.3 * dia, 25.0)


def _normalised(spectrum: np.ndarray) -> np.ndarray:
    return spectrum / spectrum.max()


def _sphere_curve(sphere_profiles: np.ndarray, sizes=SPHERES) -> np.ndarray:
    mean_dia, std_dia, mean_ar, std_ar, corr = sizes
    cov = corr * std_dia * std_ar
    population = bivariate_gaussian_len_dia(
        SPHERE_ASPECT_RATIOS,
        SPHERE_DIAMETERS,
        [mean_dia, mean_ar],
        [[std_dia**2, cov], [cov, std_ar**2]],
    )
    return _normalised(np.einsum("ijk,ji->k", sphere_profiles, population))


def _tem(seed: int = 0) -> TEMSizes:
    rng = np.random.default_rng(seed)
    lengths = rng.normal(40, 4, 3000)
    diameters = 10 + 0.5 * (lengths - 40) / 4 + rng.normal(0, 0.8, 3000)
    return TEMSizes(lengths, diameters, lengths / diameters)


def _growth_solution() -> np.ndarray:
    return np.linspace(1.0, 0.0, N_POINTS) ** 1.5


def _mixture(rods, spheres, growth_solution, f_spheres, f_growth):
    total = rods + f_spheres * spheres + f_growth * growth_solution
    return total / total.max()


def test_tem_rods_recover_known_fractions(rod_profiles, sphere_profiles):
    tem = _tem()
    population = tem_population_matrix(tem.lengths, tem.diameters).T
    # Rods normalised over the whole simulated range, as v0 (here the toy range).
    rods = _normalised(np.einsum("ijk,ij->k", rod_profiles, population))
    spheres = _sphere_curve(sphere_profiles)
    sample = _mixture(rods, spheres, _growth_solution(), 0.3, 0.2)
    result = recreate_spheres_growth_solution(
        "toy",
        WAVELENGTHS,
        sample,
        _growth_solution(),
        tem,
        rod_profiles,
        sphere_profiles,
        sphere_sizes=SPHERES,
        fit_rods=False,
    )
    assert result.sphere_fraction == pytest.approx(0.3, abs=1e-6)
    assert result.growth_solution_fraction == pytest.approx(0.2, abs=1e-6)
    np.testing.assert_allclose(result.prediction, sample, atol=1e-8)
    np.testing.assert_allclose(result.rods, rods, rtol=1e-10)
    np.testing.assert_allclose(result.spheres, 0.3 * spheres, atol=1e-8)
    np.testing.assert_allclose(result.growth_solution, 0.2 * _growth_solution(), atol=1e-8)
    assert result.rod_parameters == result.tem_parameters
    assert not result.rods_fitted
    assert result.tem_parameters[0] == pytest.approx(np.mean(tem.lengths))


def test_fitted_rods_reproduce_a_normal_population(rod_profiles, sphere_profiles):
    # Close to the TEM statistics of _tem(), which seed the fit (as for the paper sample).
    mean_len, std_len, mean_dia, std_dia, corr = 40.5, 4.2, 10.1, 1.0, 0.5
    cov = corr * std_len * std_dia
    population = bivariate_gaussian_len_dia(
        default_lengths(),
        default_diameters(),
        [mean_dia, mean_len],
        [[std_dia**2, cov], [cov, std_len**2]],
    )
    rods = _normalised(np.einsum("ijk,ij->k", rod_profiles, population))
    sample = _mixture(rods, _sphere_curve(sphere_profiles), _growth_solution(), 0.4, 0.15)
    result = recreate_spheres_growth_solution(
        "toy",
        WAVELENGTHS,
        sample,
        _growth_solution(),
        _tem(),
        rod_profiles,
        sphere_profiles,
        sphere_sizes=SPHERES,
    )
    assert result.rods_fitted
    assert np.sqrt(np.mean((result.prediction - sample) ** 2)) < 1e-3
    assert result.sphere_fraction == pytest.approx(0.4, abs=0.01)
    assert result.growth_solution_fraction == pytest.approx(0.15, abs=0.01)
    assert result.prediction.max() == pytest.approx(1.0)
    assert result.rods.max() == pytest.approx(1.0)


def test_sphere_window_fit_matches_a_pure_sphere_spectrum(sphere_profiles):
    sample = _sphere_curve(sphere_profiles)
    sizes = fit_sphere_sizes(sample, sphere_profiles)
    window = slice(100, 175)
    fitted = _sphere_curve(sphere_profiles, sizes)[window]
    target = sample[window]
    np.testing.assert_allclose(fitted / fitted.max(), target / target.max(), atol=2e-3)
    assert len(sizes) == 5


def test_wavelengths_must_be_the_simulation_grid(rod_profiles, sphere_profiles):
    with pytest.raises(ValueError, match="simulation grid"):
        recreate_spheres_growth_solution(
            "toy",
            WAVELENGTHS + 1,
            _growth_solution(),
            _growth_solution(),
            _tem(),
            rod_profiles,
            sphere_profiles,
            sphere_sizes=SPHERES,
        )
