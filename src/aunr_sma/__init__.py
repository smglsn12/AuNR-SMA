"""AuNR-SMA: automated gold nanorod spectral morphology analysis.

Fits the length x diameter population distribution of a gold nanorod sample
to its UV-vis-NIR absorption spectrum, as described in Gleason et al.,
ACS Nano 2024, 18, 34646 (https://doi.org/10.1021/acsnano.4c09753).

The main entry points are :func:`analyze_spectrum` (the paper's full
procedure for one spectrum), :func:`run_batch` (many spectra) and
:class:`AbsorptionDeconvolution` (one fit with explicit settings).

Examples
--------
.. code-block:: python

    from aunr_sma import analyze_spectrum

    result = analyze_spectrum(
        "data/All Spectra Corrected 11_23/Long Rod.csv", smoothing_params=(51, 3)
    )
    print(result.name, result.route, result.uncertain)
"""

from importlib.metadata import version

from aunr_sma.core import AbsorptionDeconvolution
from aunr_sma.pipeline import PipelineResult, analyze_spectrum, run_batch
from aunr_sma.results import DeconvolutionOutput

__version__ = version("aunr-sma")

__all__ = [
    "AbsorptionDeconvolution",
    "DeconvolutionOutput",
    "PipelineResult",
    "__version__",
    "analyze_spectrum",
    "run_batch",
]
