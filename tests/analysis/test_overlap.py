import numpy as np
import pytest
from scipy.stats import multivariate_normal

from aunr_sma.analysis.overlap import (
    DIAMETER_GRID,
    LENGTH_GRID,
    normalize_population,
    overlap_coefficient,
    overlap_with_projected_normal,
    overlap_with_tem_histogram,
    projected_normal_density,
    sequential_sum,
    tem_population_matrix,
)


def _v0_loop_sum(matrix):
    # v0: total = 0; for row in m: total = total + sum(row)
    total = 0
    for row in matrix:
        total = total + sum(row)
    return total


def _v0_calc_overlap_from_lit(population_matrix, truth):
    """Literal port of v0 Deconvolution_Output.calc_overlap_from_lit (computation only)."""
    x, y = np.mgrid[5:51:1, 10:501:1]
    cov = [[truth[3] ** 2, 0], [0, truth[1] ** 2]]
    true_matrix = multivariate_normal([truth[2], truth[0]], cov).pdf(np.dstack((x, y)))
    population_matrix = population_matrix / _v0_loop_sum(population_matrix)
    true_matrix = true_matrix / _v0_loop_sum(true_matrix)
    overlap = 0
    for i in range(len(population_matrix)):
        for j in range(len(population_matrix[0])):
            if population_matrix[i][j] > true_matrix[i][j]:
                overlap += true_matrix[i][j]
            if population_matrix[i][j] < true_matrix[i][j]:
                overlap += population_matrix[i][j]
    return overlap


@pytest.fixture
def population() -> np.ndarray:
    rng = np.random.default_rng(1)
    pop = projected_normal_density(60.0, 8.0, 14.0, 2.0) * rng.uniform(0.5, 1.5, (46, 491))
    return pop


def test_sequential_sum_matches_v0_loop_bitwise() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.random((46, 491)) * 10.0 ** rng.integers(-8, 3, (46, 491))
    assert sequential_sum(matrix) == _v0_loop_sum(matrix)


def test_normalize_population_sums_to_one() -> None:
    matrix = np.arange(1.0, 13.0).reshape(3, 4)
    assert normalize_population(matrix).sum() == pytest.approx(1.0)


def test_overlap_coefficient_ties_contribute_zero() -> None:
    # v0 quirk A4-02: exactly equal cells add nothing.
    p = np.array([[0.5, 0.25, 0.25]])
    q = np.array([[0.5, 0.40, 0.10]])
    overlap, contributions = overlap_coefficient(p, q)
    assert overlap == 0.25 + 0.10
    assert contributions.tolist() == [[0.0, 0.25, 0.10]]


def test_overlap_coefficient_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        overlap_coefficient(np.ones((2, 2)), np.ones((2, 3)))


def test_projected_overlap_is_bit_identical_to_v0(population: np.ndarray) -> None:
    truth = [57.3, 9.1, 13.2, 2.4, 4.4, 0.7]
    result = overlap_with_projected_normal(population, truth)
    assert result.overlap == _v0_calc_overlap_from_lit(population, truth)
    assert result.predicted.shape == result.truth.shape == result.overlap_matrix.shape == (46, 491)


def test_projected_normal_peaks_at_the_means() -> None:
    density = projected_normal_density(100.0, 10.0, 20.0, 3.0)
    d, length = np.unravel_index(np.argmax(density), density.shape)
    assert (LENGTH_GRID[length], DIAMETER_GRID[d]) == (100, 20)


def test_identical_populations_overlap_fully_except_ties() -> None:
    density = normalize_population(projected_normal_density(80.0, 9.0, 18.0, 2.0))
    # Every cell ties, so v0's metric gives 0 for a perfect match (A4-02).
    assert overlap_coefficient(density, density)[0] == 0.0


def test_tem_population_matrix_is_a_density_over_in_grid_particles() -> None:
    lengths = np.array([20.0, 20.2, 30.0, 600.0])  # last one lies outside the grid
    diameters = np.array([8.0, 8.1, 9.0, 10.0])
    hist = tem_population_matrix(lengths, diameters)
    assert hist.shape == (491, 46)
    assert hist.sum() == pytest.approx(1.0)
    assert hist[20 - 10, 8 - 5] == pytest.approx(2 / 3)


def test_tem_histogram_overlap_does_not_renormalise_the_tem_matrix(population) -> None:
    tem = tem_population_matrix(np.array([50.0, 55.0]), np.array([12.0, 14.0])) * 0.5
    result = overlap_with_tem_histogram(population, tem)
    np.testing.assert_array_equal(result.truth, tem.T)
    assert result.overlap <= 0.5
