"""Overlap between a predicted and a measured length x diameter population.

The paper scores a prediction by the overlap coefficient (SI, "Overlap
Metric"): both populations are normalised to sum 1 on the same 1 nm grid and
the point-wise minimum is summed. v0 had two implementations:

* :func:`overlap_with_projected_normal` -- the **paper's metric** (v0
  ``calc_overlap_from_lit``). The measured population is "projected" onto an
  uncorrelated bivariate normal built from the measured means and SDs, sampled
  on the hard-coded 10-500 nm x 5-50 nm grid. Used for Fig 2i, Fig 4j-l and
  SI S1-S3.
* :func:`overlap_with_tem_histogram` -- v0 ``calculate_overlap``, which compares
  with the raw TEM 2-D histogram. It produced the ``output_table`` overlaps stored
  in every v0 result file but no published number (A4-01); it is kept as an
  option.

All functions here are pure and plotting-free. They return the matrices too,
because SI Figures S1-S3 plot them. Every summation follows v0's sequential
Python loops so that results are bit-identical to v0 (A4-38).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import multivariate_normal

#: Length grid (nm) hard-coded in v0's ``calc_overlap_from_lit`` (A4-03).
LENGTH_GRID: np.ndarray = np.arange(10, 501, 1)
#: Diameter grid (nm) hard-coded in v0's ``calc_overlap_from_lit`` (A4-03).
DIAMETER_GRID: np.ndarray = np.arange(5, 51, 1)


@dataclass(frozen=True)
class OverlapResult:
    """Overlap coefficient and the matrices it was computed from.

    All matrices are diameter x length (rows = diameters, columns = lengths), the
    orientation of the fitted population matrices.

    Parameters
    ----------
    overlap : float
        Sum of the point-wise minimum of ``predicted`` and ``truth``.
    predicted : numpy.ndarray
        Predicted population normalised to sum 1.
    truth : numpy.ndarray
        Reference population (normalised projected normal, or TEM density).
    overlap_matrix : numpy.ndarray
        Point-wise contributions; v0 stored the transpose of this (``overlap_matrix.T``
        is what it plotted).

    Examples
    --------
    .. code-block:: python

        result = overlap_with_projected_normal(population, [115.8, 15.0, 20.2, 2.8])
        print(result.overlap, result.truth.shape)
    """

    overlap: float
    predicted: np.ndarray
    truth: np.ndarray
    overlap_matrix: np.ndarray


def sequential_sum(matrix: np.ndarray) -> float:
    """Sum a matrix row by row with left-to-right float additions, as v0 did.

    v0 normalised with ``total = 0; for row in m: total = total + sum(row)``
    (builtin ``sum``). ``np.sum`` uses pairwise summation and can differ in the
    last bits (A4-38); this function reproduces the loop exactly.

    Parameters
    ----------
    matrix : numpy.ndarray
        2-D array.

    Returns
    -------
    float
        The sequential sum.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.analysis.overlap import sequential_sum

        total = sequential_sum(np.ones((46, 491)))
    """
    matrix = np.asarray(matrix, dtype=float)
    # np.add.accumulate is strictly sequential, unlike np.sum.
    row_sums = np.add.accumulate(matrix, axis=1)[:, -1]
    return float(np.add.accumulate(row_sums)[-1])


def normalize_population(matrix: np.ndarray) -> np.ndarray:
    """Normalise a population matrix to sum 1 (v0 summation order).

    Parameters
    ----------
    matrix : numpy.ndarray
        Unnormalised population, e.g. ``fit_results[key][0][0][0]``.

    Returns
    -------
    numpy.ndarray
        ``matrix / sequential_sum(matrix)``.

    Examples
    --------
    .. code-block:: python

        predicted = normalize_population(result.fit_results[key][0][0][0])
    """
    return np.asarray(matrix) / sequential_sum(matrix)


def projected_normal_density(
    length_mean: float,
    length_std: float,
    diameter_mean: float,
    diameter_std: float,
    lengths: np.ndarray = LENGTH_GRID,
    diameters: np.ndarray = DIAMETER_GRID,
) -> np.ndarray:
    """Uncorrelated bivariate normal pdf sampled on the size grid (unnormalised).

    Port of v0 ``bivariate_gaussian_len_dia`` with zero covariance, the
    "projection of the measured population onto a normal distribution" of the
    paper.

    Parameters
    ----------
    length_mean, length_std, diameter_mean, diameter_std : float
        Measured statistics (nm). SDs must be finite and positive (A4-37).
    lengths, diameters : numpy.ndarray
        Evenly spaced grids; v0 used :data:`LENGTH_GRID` and :data:`DIAMETER_GRID`.

    Returns
    -------
    numpy.ndarray
        ``len(diameters) x len(lengths)`` pdf values at the grid points (not
        integrated over bins, A4-05).

    Notes
    -----
    The covariance is forced to zero although TEM data are correlated (A4-04);
    this is the published metric.

    Examples
    --------
    .. code-block:: python

        density = projected_normal_density(115.8, 15.0, 20.2, 2.8)
    """
    # Same grid construction as v0 (np.mgrid over integer start/stop/step).
    length_step = lengths[1] - lengths[0]
    diameter_step = diameters[1] - diameters[0]
    grid_d, grid_l = np.mgrid[
        diameters[0] : diameters[-1] + diameter_step : diameter_step,
        lengths[0] : lengths[-1] + length_step : length_step,
    ]
    positions = np.dstack((grid_d, grid_l))
    covariance = [[diameter_std**2, 0], [0, length_std**2]]
    return multivariate_normal([diameter_mean, length_mean], covariance).pdf(positions)


def overlap_coefficient(predicted: np.ndarray, truth: np.ndarray) -> tuple[float, np.ndarray]:
    """Sum of the point-wise minimum of two normalised populations (v0 semantics).

    Parameters
    ----------
    predicted, truth : numpy.ndarray
        Matrices of identical shape, each normalised to sum 1.

    Returns
    -------
    overlap : float
        Sequential (row-major) sum of the contributions, as v0's double loop.
    contributions : numpy.ndarray
        ``truth`` where ``predicted > truth``, ``predicted`` where ``predicted <
        truth``, and **0 where they are exactly equal** (v0 quirk A4-02: two
        strict comparisons; preserved).

    Raises
    ------
    ValueError
        If the shapes differ. v0 silently returned an overlap of 0 (A4-03,
        A6-20); no paper input has mismatched shapes (WP-ANALYSIS-02).

    Examples
    --------
    .. code-block:: python

        overlap, contributions = overlap_coefficient(p_hat, q)
    """
    predicted = np.asarray(predicted)
    truth = np.asarray(truth)
    if predicted.shape != truth.shape:
        raise ValueError(f"shape mismatch: {predicted.shape} vs {truth.shape}")
    # v0 quirk A4-02: exact ties contribute nothing.
    contributions = np.where(predicted > truth, truth, np.where(predicted < truth, predicted, 0.0))
    return float(np.add.accumulate(contributions.ravel())[-1]), contributions


def overlap_with_projected_normal(
    population_matrix: np.ndarray, truth: Sequence[float]
) -> OverlapResult:
    """Compute the paper's overlap metric (v0 ``calc_overlap_from_lit``).

    Parameters
    ----------
    population_matrix : numpy.ndarray
        Predicted population (46 x 491: diameters 5-50 nm x lengths 10-500 nm).
    truth : sequence of float
        At least ``[length mean, length SD, diameter mean, diameter SD]``; further
        entries are ignored. Values are converted with ``float()`` like v0.

    Returns
    -------
    OverlapResult
        Overlap with the normalised projected normal on the v0 grid.

    Notes
    -----
    v0 used the hard-coded grids whatever the result's own grids were and ignored
    the fit type (A4-03). The S1/S2 versus S3 plot limits are a plotting concern.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.overlap import overlap_with_projected_normal

        result = overlap_with_projected_normal(fit[0][0][0], [115.8, 15.0, 20.2, 2.8])
        print(result.overlap)
    """
    length_mean, length_std, diameter_mean, diameter_std = (float(truth[i]) for i in range(4))
    density = projected_normal_density(length_mean, length_std, diameter_mean, diameter_std)
    predicted = normalize_population(population_matrix)
    reference = normalize_population(density)
    overlap, contributions = overlap_coefficient(predicted, reference)
    return OverlapResult(overlap, predicted, reference, contributions)


def tem_population_matrix(
    lengths: np.ndarray,
    diameters: np.ndarray,
    length_grid: np.ndarray = LENGTH_GRID,
    diameter_grid: np.ndarray = DIAMETER_GRID,
) -> np.ndarray:
    """2-D density histogram of TEM particles on 1 nm bins (v0 ``true_pop_matrix``).

    Parameters
    ----------
    lengths, diameters : numpy.ndarray
        Per-particle sizes (see :class:`aunr_sma.io.tem.TEMSizes`).
    length_grid, diameter_grid : numpy.ndarray
        Bin centres; v0 used the result's ``lengths`` and ``diameters``.

    Returns
    -------
    numpy.ndarray
        ``len(length_grid) x len(diameter_grid)`` density (``density=True``: the
        cells sum to 1 over the particles inside the grid; particles outside are
        dropped, A4-10a). This is length x diameter, the transpose of a
        population matrix, as v0 stored it.

    Notes
    -----
    v0 computed this with ``plt.hist2d``, which also drew on the current axes
    (A4-09); ``np.histogram2d`` gives identical values.

    Examples
    --------
    .. code-block:: python

        measured = tem_population_matrix(sizes.lengths, sizes.diameters)
    """
    length_bins = np.arange(min(length_grid) - 0.5, max(length_grid) + 1.5, 1)
    diameter_bins = np.arange(min(diameter_grid) - 0.5, max(diameter_grid) + 1.5, 1)
    return np.histogram2d(lengths, diameters, bins=(length_bins, diameter_bins), density=True)[0]


def overlap_with_tem_histogram(
    population_matrix: np.ndarray, tem_matrix: np.ndarray
) -> OverlapResult:
    """Overlap with the raw TEM histogram (v0 ``calculate_overlap``, length/diameter fits).

    Not the paper's metric (A4-01), but it produced the overlap column of the
    ``output_table`` stored in every v0 result file.

    Parameters
    ----------
    population_matrix : numpy.ndarray
        Predicted population (diameters x lengths).
    tem_matrix : numpy.ndarray
        TEM density from :func:`tem_population_matrix` (lengths x diameters), as
        stored in v0's ``true_pop_matrix``.

    Returns
    -------
    OverlapResult
        ``truth`` is ``tem_matrix.T``; it is **not** renormalised (v0 computed its
        sum but never divided by it).

    Examples
    --------
    .. code-block:: python

        result = overlap_with_tem_histogram(fit[0][0][0], stored.true_pop_matrix)
    """
    predicted = normalize_population(population_matrix)
    reference = np.asarray(tem_matrix).T
    overlap, contributions = overlap_coefficient(predicted, reference)
    return OverlapResult(overlap, predicted, reference, contributions)
