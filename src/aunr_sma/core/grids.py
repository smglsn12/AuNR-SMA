"""Size and wavelength grids of the simulated nanorod basis.

The arrays are built exactly as v0 built them (``Absorption_decon.__init__``
L131 and L155-171), including their dtypes, because they feed the population
pdf, the size statistics and the stored result objects.
"""

import numpy as np

#: Wavelength grid of the simulated profiles: 401..1699 nm in 1 nm steps (int64).
SIMULATION_WAVELENGTHS: np.ndarray = np.round(np.arange(401, 1700, 1), 0)
SIMULATION_WAVELENGTHS.flags.writeable = False


def default_lengths() -> np.ndarray:
    """Return the length grid 10..500 nm (v0 ``long_dims``).

    Returns
    -------
    numpy.ndarray
        ``np.arange(10, 501, 1)`` (491 values, integer dtype).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core.grids import default_lengths

        lengths = default_lengths()
    """
    return np.arange(10, 501, 1)


def default_diameters() -> np.ndarray:
    """Return the diameter grid 5..50 nm (v0 ``short_dims``).

    Returns
    -------
    numpy.ndarray
        ``np.arange(5, 51, 1)`` (46 values, integer dtype).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core.grids import default_diameters

        diameters = default_diameters()
    """
    return np.arange(5, 51, 1)


def default_aspect_ratios() -> np.ndarray:
    """Return the aspect-ratio bins 1.5..10.00 in steps of 0.01 (v0 ``ars``).

    Returns
    -------
    numpy.ndarray
        ``np.arange(1.5, 10.01, 0.01)`` (851 values; the last is
        10.000000000000007, as in v0).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core.grids import default_aspect_ratios

        ars = default_aspect_ratios()
    """
    return np.arange(1.5, 10.01, 0.01)


def default_profile_aspect_ratios() -> np.ndarray:
    """Return the 0.1-step aspect-ratio grid (v0 ``profile_ars``).

    Only stored on the result objects (``ar_len_matrix_ars``); no paper
    computation uses it.

    Returns
    -------
    numpy.ndarray
        ``np.arange(1.5, 10.1, 0.1)`` (86 values).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core.grids import default_profile_aspect_ratios

        profile_ars = default_profile_aspect_ratios()
    """
    return np.arange(1.5, 10.1, 0.1)
