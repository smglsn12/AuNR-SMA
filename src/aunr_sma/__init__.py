"""
AuNR-SMA: Automated Gold Nanorod Spectral Morphology Analysis Pipeline.

Core classes and utilities for spectral deconvolution and size distribution analysis.
"""

from aunr_sma.core.deconvolution import Absorption_decon, Deconvolution_Output, TEM_sizes
from aunr_sma.models.distributions import multivariate_skewnorm, gaussian
from aunr_sma.io.input_objects import Input_Object, test_spectra_fit
from aunr_sma.utils.spectrum import compute_ar_dist, ar_matrix_correction, calculate_spectrum

__all__ = [
    "Absorption_decon",
    "Deconvolution_Output",
    "TEM_sizes",
    "multivariate_skewnorm",
    "gaussian",
    "Input_Object",
    "test_spectra_fit",
    "compute_ar_dist",
    "ar_matrix_correction",
    "calculate_spectrum",
]
