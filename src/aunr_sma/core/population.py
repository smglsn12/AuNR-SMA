"""Population matrices, mixture spectra and size statistics.

Ports of the v0 helpers that every paper fit evaluates:
``bivariate_gaussian_len_dia`` (population pdf), ``create_spectrum_bivariate_longitudinal``
(mixture spectrum) and ``calc_size_distributions_from_population`` (reported
size statistics). Operation order, builtin ``sum``/``min``/``max`` calls and
dtypes are v0's, so results are bit-identical to v0 on the same stack.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import multivariate_normal

from aunr_sma.core.kernels import calculate_spectrum, compute_ar_dist


def bivariate_gaussian_len_dia(
    lengths: np.ndarray,
    diameters: np.ndarray,
    means: Sequence[Any],
    cov: Sequence[Sequence[Any]],
) -> np.ndarray:
    """Bivariate normal pdf over the (diameter, length) grid.

    v0: ``Absorption_decon.bivariate_gaussian_len_dia`` (L828-881), returning
    only the population (v0 also returned ``L/D`` and a delta-method AR spread
    that were only printed).

    Parameters
    ----------
    lengths, diameters : numpy.ndarray
        Evenly spaced integer grids (paper: 10..500 nm and 5..50 nm).
    means : sequence
        ``[mean_diameter, mean_length]``.
    cov : sequence of sequence
        ``[[var_diameter, cov], [cov, var_length]]``.

    Returns
    -------
    numpy.ndarray
        Unnormalised pdf values, shape ``(len(diameters), len(lengths))``.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.core.population import bivariate_gaussian_len_dia

        pop = bivariate_gaussian_len_dia(
            np.arange(10, 501), np.arange(5, 51), [20.0, 80.0], [[4.0, 6.0], [6.0, 81.0]]
        )
    """
    first_num_length = lengths[0]
    step_size_length = lengths[1] - lengths[0]
    last_num_length = lengths[len(lengths) - 1] + step_size_length
    first_num_dia = diameters[0]
    step_size_dia = diameters[1] - diameters[0]
    last_num_dia = diameters[len(diameters) - 1] + step_size_dia
    # Integer mgrid positions, exactly as v0 built them.
    x, y = np.mgrid[
        first_num_dia:last_num_dia:step_size_dia, first_num_length:last_num_length:step_size_length
    ]
    pos = np.dstack((x, y))
    return multivariate_normal(means, cov).pdf(pos)


def model_spectrum(
    population_matrix: np.ndarray,
    profiles: np.ndarray,
    peak_range: Sequence[Any],
    simulation_baseline: bool = False,
) -> np.ndarray:
    """Mixture spectrum of a population, cut to the fit window.

    v0: ``Absorption_decon.create_spectrum_bivariate_longitudinal`` (L965-1121)
    with ``ar_matrix=[]``, the only form the paper uses.

    Parameters
    ----------
    population_matrix : numpy.ndarray
        ``(46, 491)`` population (or its transpose).
    profiles : numpy.ndarray
        ``(46, 491, 1299)`` single-particle profiles.
    peak_range : sequence
        ``[start, stop]`` indices of the fit window on the simulation grid.
    simulation_baseline : bool, default False
        Subtract the minimum over the fit window and renormalise.

    Returns
    -------
    numpy.ndarray
        The windowed model spectrum.

    Raises
    ------
    ValueError
        If the population and profile shapes do not match.

    Notes
    -----
    The spectrum is divided by its maximum over the **full** 401-1699 nm grid,
    and with ``simulation_baseline`` again by the full-range maximum after the
    window-minimum subtraction (A1-20). This is v0's model; do not renormalise
    inside the window here (only the rel_std fit does that, A2-01).

    Examples
    --------
    .. code-block:: python

        spectrum = model_spectrum(population, profiles, [249, 900], simulation_baseline=True)
    """
    spectrum = np.zeros(len(profiles[0][0]))
    if profiles.shape[0] == population_matrix.shape[0]:
        spectrum = calculate_spectrum(profiles, population_matrix, spectrum)
    elif profiles.shape[0] == population_matrix.shape[1]:
        spectrum = calculate_spectrum(profiles, population_matrix.transpose(), spectrum)
    else:
        raise ValueError(
            "Profiles and population matrices must have the same first two dimensions, but "
            f"Profiles has {profiles.shape} and population has {population_matrix.shape}"
        )
    # v0 quirk A1-20: normalised over the full simulated range, not the fit window; preserved.
    spectrum = spectrum / max(spectrum)
    if simulation_baseline:
        baseline = min(spectrum[peak_range[0] : peak_range[1]])
        spectrum = spectrum - baseline
        spectrum = spectrum / max(spectrum)
    return spectrum[peak_range[0] : peak_range[1]]


@dataclass(frozen=True)
class SizeDistributions:
    """Size statistics of a population (v0 ``true_distributions`` and friends).

    Attributes
    ----------
    moments : list
        ``[length mean, length std, diameter mean, diameter std, AR mean, AR std]``
        (v0 ``true_distributions``; the list stored in fit results).
    length, diameter, aspect_ratio : numpy.ndarray
        Normalised 1-D distributions (v0 ``normal_length_distribution``,
        ``normal_diameter_distribution``, ``normal_ar_distribution``).

    Examples
    --------
    .. code-block:: python

        dists = size_distributions(population, lengths, diameters, ars)
        length_mean = dists.moments[0]
    """

    moments: list[Any]
    length: np.ndarray
    diameter: np.ndarray
    aspect_ratio: np.ndarray


def aspect_ratio_matrix(lengths: np.ndarray, diameters: np.ndarray) -> np.ndarray:
    """``round(L / D, 2)`` for every cell with ``1.5 D <= L <= 10 D``, else 0.

    v0: inline loop in ``calc_size_distributions_from_population`` (L5813-5817).

    Parameters
    ----------
    lengths, diameters : numpy.ndarray
        Size grids.

    Returns
    -------
    numpy.ndarray
        ``(len(diameters), len(lengths))`` aspect-ratio matrix.

    Examples
    --------
    .. code-block:: python

        ar_matrix = aspect_ratio_matrix(np.arange(10, 501), np.arange(5, 51))
    """
    ar_matrix = np.zeros((len(diameters), len(lengths)))
    for i in range(len(ar_matrix)):
        for j in range(len(ar_matrix[0])):
            if lengths[j] >= diameters[i] * 1.5 and lengths[j] <= 10 * diameters[i]:
                ar_matrix[i][j] = np.round(lengths[j] / diameters[i], 2)
    return ar_matrix


def size_distributions(
    population_matrix: np.ndarray,
    lengths: np.ndarray,
    diameters: np.ndarray,
    ars: np.ndarray,
) -> SizeDistributions:
    """Length, diameter and aspect-ratio statistics of a population matrix.

    v0: ``Absorption_decon.calc_size_distributions_from_population``
    (L5792-5848), with ``np.trapz`` replaced by ``np.trapezoid`` (same code:
    the numpy 1.21.5 and 2.5.5 function bodies differ only in whitespace).

    Parameters
    ----------
    population_matrix : numpy.ndarray
        ``(len(diameters), len(lengths))`` population.
    lengths, diameters : numpy.ndarray
        Size grids.
    ars : numpy.ndarray
        Aspect-ratio bins (851 values on the paper grid, matching
        ``np.arange(150, 1001, 1)``).

    Returns
    -------
    SizeDistributions
        Moments and normalised 1-D distributions.

    Notes
    -----
    The distributions are normalised with the trapezoid rule but the moments
    are rectangle sums, and aspect-ratio mass outside ``1.5 D <= L <= 10 D`` is
    dropped (A3-20). These define the published numbers and are kept.

    Examples
    --------
    .. code-block:: python

        dists = size_distributions(population, lengths, diameters, ars)
    """
    # Builtin sum (sequential), not np.sum (pairwise): the summation order is part of v0.
    length_distribution = []
    diameter_distribution = []
    for length in population_matrix.T:
        length_distribution.append(sum(length))
    for diameter in population_matrix:
        diameter_distribution.append(sum(diameter))
    normalize_length = np.trapezoid(y=length_distribution, x=lengths)
    normalize_diameter = np.trapezoid(y=diameter_distribution, x=diameters)
    normal_length = length_distribution / normalize_length
    normal_diameter = diameter_distribution / normalize_diameter

    new_len_mean = np.sum((length_distribution / normalize_length) * lengths)
    new_dia_mean = np.sum((diameter_distribution / normalize_diameter) * diameters)
    new_len_std = np.sqrt(
        np.dot(((lengths - new_len_mean) ** 2), length_distribution / normalize_length)
    )
    new_dia_std = np.sqrt(
        np.dot(((diameters - new_dia_mean) ** 2), diameter_distribution / normalize_diameter)
    )

    ar_matrix = aspect_ratio_matrix(lengths, diameters)
    ar_dist = compute_ar_dist(ars, ar_matrix, population_matrix)
    # AR bins are indexed 150..1000 (AR x 100); moments are divided by 100 below.
    ar_values_long_useful = np.arange(150, 1001, 1)
    normalize_ar = np.trapezoid(y=ar_dist, x=ar_values_long_useful)
    new_ar_mean = np.sum((ar_dist / normalize_ar) * ar_values_long_useful)
    new_ar_std = np.sqrt(
        np.dot(((ar_values_long_useful - new_ar_mean) ** 2), ar_dist / normalize_ar)
    )
    moments = [
        new_len_mean,
        new_len_std,
        new_dia_mean,
        new_dia_std,
        new_ar_mean / 100,
        new_ar_std / 100,
    ]
    return SizeDistributions(moments, normal_length, normal_diameter, ar_dist / normalize_ar)
