"""numba kernels of the spectral model, copied from v0.

The loop bodies are v0's (``AuNR_Automated_Analysis.py`` L26-63) unchanged:
the floating-point summation order is part of the published numbers.
Vectorised equivalents (``np.einsum``, ``np.tensordot``, masked sums) differ at
the last bits and would change curve_fit trajectories (A1-32), so do not
"optimise" these loops.
"""

import numpy as np
from numba import njit

__all__ = ["calculate_spectrum", "compute_ar_dist"]


# v0 used @jit; since numba 0.59 that means nopython mode, i.e. exactly @njit.
@njit
def compute_ar_dist(
    ars: np.ndarray, ar_matrix: np.ndarray, population_matrix: np.ndarray
) -> np.ndarray:
    """Sum the population of every (diameter, length) cell into aspect-ratio bins.

    v0: module function ``compute_ar_dist`` (L26-46), called by
    ``calc_size_distributions_from_population``.

    Parameters
    ----------
    ars : numpy.ndarray
        Aspect-ratio bin values (paper grid: ``np.arange(1.5, 10.01, 0.01)``).
    ar_matrix : numpy.ndarray
        ``(n_diameters, n_lengths)`` matrix of ``round(L / D, 2)``, 0 outside
        ``1.5 D <= L <= 10 D``.
    population_matrix : numpy.ndarray
        ``(n_diameters, n_lengths)`` population.

    Returns
    -------
    numpy.ndarray
        Population summed per aspect-ratio bin (exact float equality of the
        rounded values).

    Notes
    -----
    ``prob_temp`` has one slot per diameter row, which is only safe because
    every row matches each bin at most once on the paper grids (A1-22).

    Examples
    --------
    .. code-block:: python

        ar_dist = compute_ar_dist(ars, ar_matrix, population_matrix)
    """
    ar_dist = np.zeros(len(ars))
    for i in range(0, len(ars)):
        count = 0
        prob_temp = np.zeros(len(ar_matrix))
        probs = 0
        for j in range(0, len(ar_matrix)):
            for k in range(0, len(ar_matrix[0])):
                if ar_matrix[j][k] == np.round(ars[i], 2):
                    prob_temp[count] = population_matrix[j][k]
                    count += 1
        for prob in prob_temp:
            probs += prob
        ar_dist[i] = probs

    return ar_dist


@njit
def calculate_spectrum(
    profiles_nrs: np.ndarray, population_matrix: np.ndarray, spectrum: np.ndarray
) -> np.ndarray:
    """Population-weighted sum of single-particle spectra.

    v0: module function ``calculate_spectrum`` (L57-63). Accumulates
    sequentially over diameters (outer) and lengths (inner).

    Parameters
    ----------
    profiles_nrs : numpy.ndarray
        ``(n_diameters, n_lengths, n_wavelengths)`` single-particle profiles.
    population_matrix : numpy.ndarray
        ``(n_diameters, n_lengths)`` population weights.
    spectrum : numpy.ndarray
        Start value of the accumulation (v0 passes zeros).

    Returns
    -------
    numpy.ndarray
        The mixture spectrum, shape ``(n_wavelengths,)``.

    Examples
    --------
    .. code-block:: python

        import numpy as np

        spectrum = calculate_spectrum(profiles, population, np.zeros(profiles.shape[2]))
    """
    for i in range(0, len(profiles_nrs)):
        for j in range(0, len(profiles_nrs[0])):
            spectrum = spectrum + profiles_nrs[i][j] * population_matrix[i][j]
    return spectrum
