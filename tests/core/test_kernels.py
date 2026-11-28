"""numba kernels vs naive Python references on tiny random inputs."""

import numpy as np

from aunr_sma.core.kernels import calculate_spectrum, compute_ar_dist
from aunr_sma.core.population import aspect_ratio_matrix


def _python_spectrum(profiles: np.ndarray, population: np.ndarray) -> np.ndarray:
    spectrum = np.zeros(profiles.shape[2])
    for i in range(profiles.shape[0]):
        for j in range(profiles.shape[1]):
            spectrum = spectrum + profiles[i][j] * population[i][j]
    return spectrum


def test_calculate_spectrum_is_bit_identical_to_the_python_loop() -> None:
    rng = np.random.default_rng(0)
    profiles = rng.random((5, 7, 11))
    population = rng.random((5, 7))
    result = calculate_spectrum(profiles, population, np.zeros(11))
    assert np.array_equal(result, _python_spectrum(profiles, population))


def test_calculate_spectrum_accepts_read_only_profiles() -> None:
    rng = np.random.default_rng(1)
    profiles = rng.random((3, 4, 6))
    population = rng.random((3, 4))
    expected = calculate_spectrum(profiles, population, np.zeros(6))
    profiles.flags.writeable = False
    assert np.array_equal(calculate_spectrum(profiles, population, np.zeros(6)), expected)


def test_calculate_spectrum_keeps_the_sequential_summation_order() -> None:
    # tensordot sums in a different order; the kernel must not (A1-32).
    rng = np.random.default_rng(2)
    profiles = rng.random((46, 49, 13)) * 1e3
    population = rng.random((46, 49)) * 1e-3
    result = calculate_spectrum(profiles, population, np.zeros(13))
    assert np.array_equal(result, _python_spectrum(profiles, population))


def test_compute_ar_dist_matches_a_python_reference() -> None:
    lengths = np.arange(10, 41, 1)
    diameters = np.arange(5, 11, 1)
    ars = np.arange(1.5, 10.01, 0.01)
    ar_matrix = aspect_ratio_matrix(lengths, diameters)
    population = np.random.default_rng(3).random((len(diameters), len(lengths)))
    expected = np.zeros(len(ars))
    for i, ar in enumerate(ars):
        total = 0
        for j in range(len(diameters)):
            for k in range(len(lengths)):
                if ar_matrix[j][k] == np.round(ar, 2):
                    total += population[j][k]
        expected[i] = total
    assert np.array_equal(compute_ar_dist(ars, ar_matrix, population), expected)


def test_aspect_ratio_matrix_is_zero_outside_1p5_to_10() -> None:
    ar_matrix = aspect_ratio_matrix(np.arange(10, 101), np.arange(5, 11))
    assert ar_matrix[0, 0] == 2.0  # L=10, D=5
    assert ar_matrix[5, 0] == 0.0  # L=10, D=10 -> AR 1 < 1.5
    assert ar_matrix[0, 41] == 0.0  # L=51, D=5 -> AR 10.2 > 10
    assert ar_matrix[0, 40] == 10.0
