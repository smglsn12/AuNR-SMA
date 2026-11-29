"""Container for the output of one spectral deconvolution.

:class:`DeconvolutionOutput` is the v1 port of v0's ``Deconvolution_Output``.
Its attribute names are kept identical to v0 on purpose: the result files
shipped with the paper are pickles of the v0 class, and
:mod:`aunr_sma.legacy` loads them straight onto this class. Several v0
attribute names are misleading (see ``docs/known_issues.md``); they are kept so
that stored and freshly computed results are interchangeable.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.io import loadmat

from aunr_sma.io.tem import TEMSizes


class DeconvolutionOutput:
    """Fit results, spectra and metadata for one analysed sample.

    Parameters
    ----------
    fit_results : dict
        ``{fit_type: [full_fit_output]}`` exactly as produced by the fitting code.
    inputted_spectrum : numpy.ndarray
        Absorbance of the input spectrum as read from file.
    wavelengths : numpy.ndarray
        Wavelengths (nm) of ``inputted_spectrum``.
    long_dims, short_dims : numpy.ndarray
        Length and diameter grids (nm) of the simulated single-particle basis.
    ars : numpy.ndarray
        Aspect-ratio grid used for the aspect-ratio distribution.
    ar_len_matrix_ars : numpy.ndarray
        Aspect-ratio grid of the profile matrix (v0 ``profile_ars``).
    name : str
        Sample name derived from the input file name.
    tem_data : str or os.PathLike, optional
        Path to a TEM ``.mat`` file; loaded with :func:`scipy.io.loadmat` when given.
    true_values : Mapping, optional
        Measured size statistics with keys ``length_mean``, ``length_std``,
        ``diameter_mean``, ``diameter_std``, ``AR_mean`` and ``AR_std``.
    blue_baseline_intens, blue_baseline_wavelengths : numpy.ndarray, optional
        Blue-edge baseline region (unused on the paper path).
    smoothed_spectrum : numpy.ndarray, optional
        Smoothed absorbance inside the fitted window.
    extracted_longitudinal : numpy.ndarray, optional
        In v0 this slot receives the fitted-window *wavelengths* (positional
        mismatch preserved for compatibility; see ``docs/known_issues.md``).
    longitudinal_wavelengths : optional
        In v0 this slot receives the longitudinal *threshold* (same mismatch).
    longitudinal_threshold : optional
        Never set by the v0 fitting front end; kept for compatibility.
    fit_description, smoothing_parameters, red_edge_threshold, blue_edge_location,
    simulation_baseline, rebaseline_spectrum, fit_h12 : optional
        Settings the fit was run with, recorded for provenance.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.results import DeconvolutionOutput

        out = DeconvolutionOutput(
            fit_results={"len_dia_correlation": []},
            inputted_spectrum=np.zeros(3),
            wavelengths=np.array([790.0, 791.0, 792.0]),
            long_dims=np.arange(10, 501),
            short_dims=np.arange(5, 51),
            ars=np.linspace(1, 10, 91),
            ar_len_matrix_ars=np.linspace(1, 10, 91),
            name="example",
        )
    """

    def __init__(
        self,
        fit_results: dict[str, list[Any]],
        inputted_spectrum: np.ndarray,
        wavelengths: np.ndarray,
        long_dims: np.ndarray,
        short_dims: np.ndarray,
        ars: np.ndarray,
        ar_len_matrix_ars: np.ndarray,
        name: str,
        tem_data: Any = None,
        true_values: Mapping[str, float] | None = None,
        blue_baseline_intens: np.ndarray | None = None,
        blue_baseline_wavelengths: np.ndarray | None = None,
        smoothed_spectrum: np.ndarray | None = None,
        extracted_longitudinal: Any = None,
        longitudinal_wavelengths: Any = None,
        longitudinal_threshold: Any = None,
        fit_description: str | None = None,
        smoothing_parameters: Sequence[int] | None = None,
        red_edge_threshold: Any = None,
        blue_edge_location: float | None = None,
        simulation_baseline: bool | None = None,
        rebaseline_spectrum: bool = False,
        fit_h12: bool = False,
    ) -> None:
        self.name = name
        self.fit_results = fit_results
        self.wavelengths = wavelengths
        self.longitudinal_wavelengths = longitudinal_wavelengths
        self.inputted_spectrum = inputted_spectrum
        self.blue_baseline_wavelengths = blue_baseline_wavelengths
        self.blue_baseline_intens = blue_baseline_intens
        self.smoothed_spectrum = smoothed_spectrum
        self.extracted_longitudinal = extracted_longitudinal
        self.longitudinal_threshold = longitudinal_threshold
        self.lengths = long_dims
        self.diameters = short_dims
        self.ars = ars
        self.ar_len_matrix_ars = ar_len_matrix_ars
        self.true_pop_matrix = None
        self.fit_description = fit_description
        self.smoothing_parameters = smoothing_parameters
        self.red_edge_threshold = red_edge_threshold
        self.blue_edge_location = blue_edge_location
        self.simulation_baseline = simulation_baseline
        self.rebaseline_spectrum = rebaseline_spectrum
        self.fit_h12 = fit_h12
        self.TEM_results = None if tem_data is None else loadmat(tem_data)
        # Histogram buffers that v0 kept on every object; retained so stored and
        # freshly computed results expose the same attributes.
        self.lengths_to_hist: list[Any] = []
        self.diameters_to_hist: list[Any] = []
        self.ars_to_hist: list[Any] = []
        self.true_values: list[float] | None = None
        if true_values is not None:
            self.add_true_vals(true_values)

    def add_true_vals(self, true_values: Mapping[str, float]) -> None:
        """Attach measured (e.g. TEM) size statistics to the result.

        Parameters
        ----------
        true_values : Mapping
            Keys ``length_mean``, ``length_std``, ``diameter_mean``,
            ``diameter_std``, ``AR_mean`` and ``AR_std``.

        Examples
        --------
        .. code-block:: python

            out.add_true_vals({
                "length_mean": 80.0, "length_std": 9.0,
                "diameter_mean": 20.0, "diameter_std": 2.0,
                "AR_mean": 4.0, "AR_std": 0.5,
            })
        """
        self.true_length_mean = true_values["length_mean"]
        self.true_length_std = true_values["length_std"]
        self.true_diameter_mean = true_values["diameter_mean"]
        self.true_diameter_std = true_values["diameter_std"]
        self.true_AR_mean = true_values["AR_mean"]
        self.true_AR_std = true_values["AR_std"]
        self.true_values = [
            self.true_length_mean,
            self.true_length_std,
            self.true_diameter_mean,
            self.true_diameter_std,
            self.true_AR_mean,
            self.true_AR_std,
        ]

    @property
    def primary_fit_type(self) -> str:
        """The first key of ``fit_results``.

        v0's results table put this fit in row 1, and the overlap summaries
        (``visualize_overlaps``) used only that row and grouped samples by it.

        Returns
        -------
        str
            E.g. ``'len_dia_correlation_rel_std'``.

        Examples
        --------
        .. code-block:: python

            print(result.primary_fit_type)
        """
        return next(iter(self.fit_results))

    def best_fit(self, fit_type: str | None = None) -> list[Any] | str:
        """Return the best fit of one model, as v0 stored it.

        Parameters
        ----------
        fit_type : str, optional
            Key of ``fit_results``; defaults to :attr:`primary_fit_type`.

        Returns
        -------
        list or str
            ``[population_matrix, kopt, kcov, chi2, sizes, x0, ...]`` or a failure
            string such as ``'Failed Fit, all fits hit bounds'``.

        Examples
        --------
        .. code-block:: python

            population = result.best_fit()[0]
        """
        return self.fit_results[fit_type or self.primary_fit_type][0][0]

    def predicted_sizes(self, fit_type: str | None = None) -> list[Any] | None:
        """Predicted size statistics of the best fit.

        Parameters
        ----------
        fit_type : str, optional
            Key of ``fit_results``; defaults to :attr:`primary_fit_type`.

        Returns
        -------
        list or None
            ``[length mean, length SD, diameter mean, diameter SD, AR mean, AR SD]``
            (NumPy scalars, unrounded), or ``None`` when the fit failed.

        Examples
        --------
        .. code-block:: python

            sizes = result.predicted_sizes()
        """
        fit = self.best_fit(fit_type)
        return None if isinstance(fit, str) else list(fit[4])

    def prediction_summary(self, fit_type: str | None = None) -> str:
        """Format the prediction as v0's results table did (``display_predicted_values``).

        Parameters
        ----------
        fit_type : str, optional
            Key of ``fit_results``; defaults to :attr:`primary_fit_type`.

        Returns
        -------
        str
            ``'L(sdL) D(sdD) AR(sdAR)'`` with every value rounded to 0.1 using NumPy
            rounding on float64 (A4-11), e.g. ``'36.5(5.5) 7.6(1.1) 5.0(1.0)'``; the
            failure string itself when the fit failed.

        Examples
        --------
        .. code-block:: python

            print(result.prediction_summary())  # the S3 table entry
        """
        sizes = self.predicted_sizes(fit_type)
        if sizes is None:
            return str(self.best_fit(fit_type))
        # v0 called round() on np.float64 values, i.e. NumPy rounding, then str().
        text = [str(np.round(np.float64(value), 1)) for value in sizes]
        return f"{text[0]}({text[1]}) {text[2]}({text[3]}) {text[4]}({text[5]})"

    def tem_sizes(self) -> TEMSizes:
        """Measured particle sizes stored on the result by v0's ``process_tems``.

        Returns
        -------
        aunr_sma.io.tem.TEMSizes
            Empty arrays when no TEM data was attached.

        Examples
        --------
        .. code-block:: python

            from aunr_sma.io.tem import truth_statistics

            truth = truth_statistics(result.tem_sizes())
        """
        return TEMSizes.from_lists(self.lengths_to_hist, self.diameters_to_hist, self.ars_to_hist)
