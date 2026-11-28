"""Spectral deconvolution core: preprocessing, model spectra and fitting.

The modules map onto v0's ``Absorption_decon`` as follows:

* :mod:`~aunr_sma.core.preprocessing` - ``__init__``, ``smooth_spectrum``,
  ``set_wavelength_scale``, ``guess_AR``, ``find_longitudinal_threshold``,
  ``find_longitudinal``;
* :mod:`~aunr_sma.core.kernels` - the numba functions ``calculate_spectrum``
  and ``compute_ar_dist``;
* :mod:`~aunr_sma.core.population` - ``bivariate_gaussian_len_dia``,
  ``create_spectrum_bivariate_longitudinal``,
  ``calc_size_distributions_from_population``;
* :mod:`~aunr_sma.core.models` - ``fit_len_dia_correlation`` and
  ``fit_len_dia_correlation_rel_std``;
* :mod:`~aunr_sma.core.multistart` - ``create_x0s``, ``create_bounds``,
  ``check_x0s``, ``full_fit``;
* :mod:`~aunr_sma.core.deconvolution` - the ``Absorption_decon`` facade
  (``fit_frontend``, ``sim``).
"""

from aunr_sma.core.deconvolution import AbsorptionDeconvolution, Simulation
from aunr_sma.core.preprocessing import PreparedSpectrum, prepare_spectrum

__all__ = ["AbsorptionDeconvolution", "PreparedSpectrum", "Simulation", "prepare_spectrum"]
