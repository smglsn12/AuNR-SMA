"""``AbsorptionDeconvolution``: the object-oriented front end of the core.

It is the v1 counterpart of v0's ``Absorption_decon`` for the paper path:
preprocess one spectrum on construction, then fit it with
:meth:`AbsorptionDeconvolution.fit_frontend` or simulate a population with
:meth:`AbsorptionDeconvolution.simulate`. The numerical work is done by the
pure functions in :mod:`aunr_sma.core`; this class only keeps the state v0
kept on ``self`` (current fit target, last fit side effects).
"""

import logging
import os
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from aunr_sma.core.grids import (
    default_aspect_ratios,
    default_diameters,
    default_lengths,
    default_profile_aspect_ratios,
)
from aunr_sma.core.kernels import calculate_spectrum
from aunr_sma.core.models import (
    FIT_TYPES,
    FitProblem,
    SeedFitState,
    fit_len_dia_correlation,
    fit_len_dia_correlation_rel_std,
)
from aunr_sma.core.multistart import FIT_NOT_ATTEMPTED, create_bounds, create_x0s, full_fit
from aunr_sma.core.population import bivariate_gaussian_len_dia, model_spectrum
from aunr_sma.core.preprocessing import PreparedSpectrum, SpectrumSource, prepare_spectrum
from aunr_sma.io.profiles import load_profiles
from aunr_sma.results import DeconvolutionOutput

logger = logging.getLogger(__name__)


class Simulation(NamedTuple):
    """Output of :meth:`AbsorptionDeconvolution.simulate` (v0 ``sim`` return list).

    Attributes
    ----------
    simulated : numpy.ndarray
        Simulated spectrum on the fit window (Fig 1d "Fitted Spectrum").
    residual : numpy.ndarray
        ``simulated`` minus the normalised raw spectrum, indexed with
        simulation-grid indices as in v0 (misaligned unless the spectrum
        starts at 401 nm, A1-09).
    residual_smoothed : numpy.ndarray
        ``simulated`` minus the smoothed fit target.

    Examples
    --------
    .. code-block:: python

        fitted_spectrum = decon.simulate("len_dia_correlation_rel_std", population).simulated
    """

    simulated: np.ndarray
    residual: np.ndarray
    residual_smoothed: np.ndarray


def rebaseline(spectrum: np.ndarray) -> np.ndarray:
    """Min-subtract and max-normalise the fit target (v0 ``rebaseline``).

    v0: ``fit_len_dia_correlation`` L1445-1447 / ``fit_len_dia_correlation_rel_std``
    L1848-1850. Exactly idempotent (``x - 0.0`` and ``x / 1.0`` are exact).

    Parameters
    ----------
    spectrum : numpy.ndarray
        Fit-window spectrum.

    Returns
    -------
    numpy.ndarray
        ``(spectrum - min) / max`` with builtin ``min``/``max``.

    Examples
    --------
    .. code-block:: python

        target = rebaseline(prepared.smoothed)
    """
    spectrum = spectrum - min(spectrum)
    return spectrum / max(spectrum)


class AbsorptionDeconvolution:
    """Preprocess one absorption spectrum and fit its nanorod size distribution.

    v0: ``Absorption_decon``. Only the constructor settings the paper uses are
    available (smoothing on, no blue baseline, no red-edge threshold), and only
    the two paper fit types.

    Parameters
    ----------
    spectrum : str, os.PathLike or sequence
        CSV path or ``(name, wavelengths, absorbance)``.
    smoothing_parameters : sequence of int, default (13, 3)
        Savitzky-Golay ``(window, polyorder)``; the paper uses (5, 3), (51, 3)
        and (101, 3). Stored on the results exactly as given (list or tuple).
    pick_longitudinal : bool, default False
        First-pass classifier mode (computes ``blue_threshold``).
    blue_edge_location : int, optional
        Blue edge of the fit window in nm: 650 (constrained procedure) or
        790 (variable cutoff, "790 nm on"). Pass integers, as v0 did: the value
        is stored on the results.
    min_longitudinal_threshold : float, default 0.12
        Threshold floor for the classifier (paper: 0.001).
    profiles : numpy.ndarray, optional
        Single-particle profiles; loaded lazily with
        :func:`aunr_sma.io.profiles.load_profiles` when first needed.
    root : str or os.PathLike, optional
        Input root for the sample-name rule (default: the CSV's directory;
        see :func:`aunr_sma.io.spectra.sample_name`).

    Attributes
    ----------
    spectrum : PreparedSpectrum
        Preprocessing state; ``spectrum.smoothed`` is the current fit target
        and is rebaselined in place by fits, as in v0 (A3-31).
    long_dims, short_dims, ars, profile_ars : numpy.ndarray
        Grids (v0 names).
    x0, fits, bad_fits, best_fit, bounds
        State of the last :meth:`full_fit` call (v0 names).
    population_matrix, reduced_chi, fitted_params, true_distributions
        Side effects of the last start-point fit; population and chi-square
        are from its last model evaluation (A2-02).
    normal_length_distribution, normal_diameter_distribution, normal_ar_distribution
        Normalised 1-D distributions of the last successful start-point fit.
    simulated : numpy.ndarray or None
        Last simulated spectrum (:meth:`simulate`).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core import AbsorptionDeconvolution

        decon = AbsorptionDeconvolution(
            "data/All Spectra Corrected 11_23/Long Rod.csv",
            smoothing_parameters=[51, 3],
            blue_edge_location=650,
        )
        output = decon.fit_frontend(
            "len_dia_correlation_rel_std", simulation_baseline=True, rebaseline_spectrum=True
        )
        best = output.fit_results["len_dia_correlation_rel_std"][0][0]
        print(best[4])  # [length mean, length std, diameter mean, diameter std, AR mean, AR std]
    """

    def __init__(
        self,
        spectrum: SpectrumSource,
        *,
        smoothing_parameters: Sequence[int] = (13, 3),
        pick_longitudinal: bool = False,
        blue_edge_location: Any = None,
        min_longitudinal_threshold: float = 0.12,
        profiles: np.ndarray | None = None,
        root: str | os.PathLike[str] | None = None,
    ) -> None:
        self.spectrum: PreparedSpectrum = prepare_spectrum(
            spectrum,
            smoothing_parameters=smoothing_parameters,
            pick_longitudinal=pick_longitudinal,
            blue_edge_location=blue_edge_location,
            min_longitudinal_threshold=min_longitudinal_threshold,
            root=root,
        )
        self._profiles = profiles
        self.long_dims = default_lengths()
        self.short_dims = default_diameters()
        self.ars = default_aspect_ratios()
        self.profile_ars = default_profile_aspect_ratios()
        self.x0: tuple[list[Any], ...] | None = None
        self.fits: list[Any] = []
        self.bad_fits: list[Any] = []
        self.best_fit: Any = None
        self.bounds: Any = None
        self.population_matrix: Any = None
        self.reduced_chi: Any = None
        self.fitted_params: Any = None
        self.true_distributions: Any = None
        self.normal_length_distribution: Any = None
        self.normal_diameter_distribution: Any = None
        self.normal_ar_distribution: Any = None
        self.simulated: Any = None

    @classmethod
    def from_csv(cls, path: str | os.PathLike[str], **kwargs: Any) -> "AbsorptionDeconvolution":
        """Build from a two-column CSV file (same as passing the path).

        Parameters
        ----------
        path : str or os.PathLike
            Spectrum CSV.
        **kwargs
            Constructor keyword arguments.

        Returns
        -------
        AbsorptionDeconvolution

        Examples
        --------
        .. code-block:: python

            decon = AbsorptionDeconvolution.from_csv("Long Rod.csv", smoothing_parameters=[51, 3])
        """
        return cls(path, **kwargs)

    @property
    def profiles(self) -> np.ndarray:
        """Single-particle profiles (loaded on first use)."""
        if self._profiles is None:
            self._profiles = load_profiles()
        return self._profiles

    @property
    def name(self) -> str:
        """Sample name (v0 ``name``)."""
        return self.spectrum.name

    @property
    def bad_spectrum(self) -> bool:
        """Whether the spectrum fails v0's peak checks (v0 ``bad_spectrum``)."""
        return self.spectrum.bad_spectrum

    @property
    def ar_prediction(self) -> Any:
        """Aspect-ratio guess ``(peak - 420) / 95`` (v0 ``ar_prediction``)."""
        return self.spectrum.ar_prediction

    @property
    def blue_threshold(self) -> Any:
        """Route-deciding threshold (classifier mode only; v0 ``blue_threshold``)."""
        return self.spectrum.blue_threshold

    @property
    def longitudinal_peak_wavelength(self) -> Any:
        """Longitudinal peak wavelength (v0 ``longitudinal_peak_wavelength``)."""
        return self.spectrum.longitudinal_peak_wavelength

    def _problem(self, simulation_baseline: bool) -> FitProblem:
        return FitProblem(
            wavelengths=self.spectrum.wavelengths,
            target=self.spectrum.smoothed,
            profiles=self.profiles,
            peak_range=self.spectrum.peak_indices,
            lengths=self.long_dims,
            diameters=self.short_dims,
            ars=self.ars,
            simulation_baseline=simulation_baseline,
        )

    def fit_seed(
        self,
        fit_type: str,
        x0: list[Any],
        bounds: tuple[list[Any], list[Any]],
        *,
        simulation_baseline: bool = False,
        store_fits: bool = False,
        rebaseline_spectrum: bool = False,
    ) -> list[Any] | str:
        """Fit from one start point.

        v0: ``Absorption_decon.fit_len_dia_correlation`` /
        ``fit_len_dia_correlation_rel_std``.

        Parameters
        ----------
        fit_type : str
            ``'len_dia_correlation'`` or ``'len_dia_correlation_rel_std'``.
        x0 : list
            Start point.
        bounds : tuple of two lists
            Parameter bounds.
        simulation_baseline : bool, default False
            Subtract the window minimum from the model spectrum.
        store_fits : bool, default False
            Record the per-evaluation trace (``len_dia_correlation`` only).
        rebaseline_spectrum : bool, default False
            Min-max normalise the fit target first (in place, v0 ``rebaseline``).

        Returns
        -------
        list or str
            v0's start-point result list, or ``'runtime error'``.

        Examples
        --------
        .. code-block:: python

            from aunr_sma.core.multistart import create_bounds

            result = decon.fit_seed(
                "len_dia_correlation", [100, 10, 15.52, 1.552, 0.4],
                create_bounds("len_dia_correlation"), simulation_baseline=True,
            )
        """
        if rebaseline_spectrum:
            # v0 rebaselines self.smoothed_intens inside every start-point fit (A2-05).
            self.spectrum.smoothed = rebaseline(self.spectrum.smoothed)
        problem = self._problem(simulation_baseline)
        if fit_type == "len_dia_correlation":
            result, state = fit_len_dia_correlation(problem, x0, bounds, store_fits=store_fits)
        elif fit_type == "len_dia_correlation_rel_std":
            result, state = fit_len_dia_correlation_rel_std(problem, x0, bounds)
        else:
            raise ValueError(f"fit_type must be one of {FIT_TYPES}, got {fit_type!r}")
        self._record(state)
        return result

    def _record(self, state: SeedFitState) -> None:
        """Mirror the attributes v0's fit methods left on ``self``."""
        if state.population_matrix is not None:
            self.population_matrix = state.population_matrix
            self.reduced_chi = state.reduced_chi
        if state.distributions is not None:
            self.fitted_params = state.fitted_params
            self.true_distributions = state.distributions.moments
            self.normal_length_distribution = state.distributions.length
            self.normal_diameter_distribution = state.distributions.diameter
            self.normal_ar_distribution = state.distributions.aspect_ratio

    def full_fit(
        self,
        fit_type: str,
        *,
        simulation_baseline: bool = False,
        store_fits: bool = False,
        rebaseline_spectrum: bool = False,
    ) -> list[Any] | str:
        """Fit from the nine default start points and pick the best fit.

        v0: ``Absorption_decon.create_x0s`` + ``full_fit`` (generic branch).

        Parameters
        ----------
        fit_type : str
            ``'len_dia_correlation'`` or ``'len_dia_correlation_rel_std'``.
        simulation_baseline, store_fits, rebaseline_spectrum : bool
            See :meth:`fit_seed`.

        Returns
        -------
        list or str
            v0's ``full_fit`` list (see :mod:`aunr_sma.core.multistart`), or
            ``'Fit not attempted, longitudinal too small'`` for a bad spectrum.

        Examples
        --------
        .. code-block:: python

            result = decon.full_fit("len_dia_correlation", simulation_baseline=True)
        """
        if self.bad_spectrum:
            return FIT_NOT_ATTEMPTED
        self.x0 = create_x0s(fit_type, self.ar_prediction)
        self.bounds = create_bounds(fit_type)
        result = full_fit(
            lambda x0: self.fit_seed(
                fit_type,
                x0,
                self.bounds,
                simulation_baseline=simulation_baseline,
                store_fits=store_fits,
                rebaseline_spectrum=rebaseline_spectrum,
            ),
            self.x0,
            self.bounds,
        )
        # Mirror v0's fits / bad_fits / best_fit attributes.
        if isinstance(result[0], str):
            self.fits = result[1] if len(result) == 4 else []
            self.bad_fits = result[2] if len(result) == 4 else result[1]
        else:
            self.best_fit, self.fits, self.bad_fits = result[0], result[1], result[2]
        return result

    def fit_frontend(
        self,
        fit_type: str,
        *,
        simulation_baseline: bool = False,
        store_fits: bool = False,
        rebaseline_spectrum: bool = False,
    ) -> DeconvolutionOutput:
        """Run the multistart fit and wrap it in a :class:`DeconvolutionOutput`.

        v0: ``Absorption_decon.fit_frontend`` (``fit_type != 'all'`` branch).

        Parameters
        ----------
        fit_type : str
            ``'len_dia_correlation'`` or ``'len_dia_correlation_rel_std'``.
        simulation_baseline : bool, default False
            True for the 650 nm procedure, False for the 790 nm fit.
        store_fits : bool, default False
            Keep per-evaluation traces (Fig 4g/h).
        rebaseline_spectrum : bool, default False
            True on every paper route except the "red cutoff" variant.

        Returns
        -------
        DeconvolutionOutput
            ``fit_results = {fit_type: [full_fit_result]}``. The fields are
            filled positionally like v0, so ``extracted_longitudinal`` holds
            the fit-window wavelengths and ``longitudinal_wavelengths`` the
            longitudinal threshold (A3-18).

        Raises
        ------
        ValueError
            For a spectrum flagged bad (v0 crashed with TypeError while
            building start points, WP-CORE-04) or an unknown fit type.

        Examples
        --------
        .. code-block:: python

            output = decon.fit_frontend(
                "len_dia_correlation", simulation_baseline=False, rebaseline_spectrum=True
            )
        """
        if fit_type not in FIT_TYPES:
            raise ValueError(f"fit_type must be one of {FIT_TYPES}, got {fit_type!r}")
        if self.bad_spectrum:
            raise ValueError(f"{self.name}: spectrum flagged bad, it cannot be fitted")
        output = self.full_fit(
            fit_type,
            simulation_baseline=simulation_baseline,
            store_fits=store_fits,
            rebaseline_spectrum=rebaseline_spectrum,
        )
        spectrum = self.spectrum
        # v0 quirk A3-18: positional call, so the fit-window wavelengths land in
        # `extracted_longitudinal` and the threshold in `longitudinal_wavelengths`; preserved.
        return DeconvolutionOutput(
            {fit_type: [output]},
            spectrum.input_absorbance,
            spectrum.input_wavelengths,
            self.long_dims,
            self.short_dims,
            self.ars,
            self.profile_ars,
            spectrum.name,
            None,
            None,
            None,
            None,
            spectrum.smoothed,
            spectrum.wavelengths,
            spectrum.longitudinal_threshold,
            smoothing_parameters=spectrum.smoothing_parameters,
            red_edge_threshold=None,
            blue_edge_location=spectrum.blue_edge_location,
            simulation_baseline=simulation_baseline,
            rebaseline_spectrum=rebaseline_spectrum,
            fit_h12=False,
        )

    def simulate(
        self,
        fit_type: str,
        population_matrix: np.ndarray | None = None,
        *,
        fit_parameters: Sequence[Any] | None = None,
        simulation_baseline: bool = False,
    ) -> Simulation:
        """Simulate the spectrum of a population or of a parameter set.

        v0: ``Absorption_decon.sim`` (L1149-1406), computation only (the
        figures it drew are produced by :mod:`aunr_sma.plotting`). Fig 1c/1d
        call it with the stored Long Rod population.

        Parameters
        ----------
        fit_type : str
            ``'len_dia_correlation'`` or ``'len_dia_correlation_rel_std'``.
        population_matrix : numpy.ndarray, optional
            ``(46, 491)`` population to simulate.
        fit_parameters : sequence, optional
            Model parameters, used when ``population_matrix`` is None.
        simulation_baseline : bool, default False
            Baseline the simulated spectrum.

        Returns
        -------
        Simulation
            ``(simulated, residual, residual_smoothed)``.

        Notes
        -----
        With a population, the spectrum is normalised over 401-1699 nm,
        baselined with the minimum over a hard-coded 401-1299 nm range
        (A1-27) and renormalised inside the fit window. With parameters, the
        fit model (without the rel_std window renormalisation) is used and
        ``population_matrix`` / ``reduced_chi`` are updated as in v0.

        Examples
        --------
        .. code-block:: python

            from aunr_sma import legacy

            stored = legacy.load("len_dia_rel_stdLong Rod650_nm_on.joblib")
            population = stored.fit_results["len_dia_correlation_rel_std"][0][0][0]
            decon = AbsorptionDeconvolution("Long Rod.csv", smoothing_parameters=[51, 3])
            fitted_spectrum = decon.simulate(
                "len_dia_correlation_rel_std", population, simulation_baseline=True
            ).simulated
        """
        if fit_type not in FIT_TYPES:
            raise ValueError(f"fit_type must be one of {FIT_TYPES}, got {fit_type!r}")
        spectrum = self.spectrum
        start, stop = spectrum.peak_indices[0], spectrum.peak_indices[1]
        if population_matrix is not None:
            simulated_full = calculate_spectrum(
                self.profiles, population_matrix, np.zeros(len(self.profiles[0][0]))
            )
            spectrum_full = simulated_full / max(simulated_full)
            if simulation_baseline:
                # v0 quirk A1-27: baseline from the fixed 401-1299 nm range; preserved.
                spectrum_full = spectrum_full - min(spectrum_full[0:899])
                spectrum_full = spectrum_full / max(spectrum_full)
            spectrum_new = spectrum_full[start:stop]
            simulated = spectrum_new / max(spectrum_new)
        else:
            if fit_parameters is None:
                raise ValueError("give either population_matrix or fit_parameters")
            if fit_type == "len_dia_correlation":
                avg_len, std_len, avg_dia, std_dia, correlation = fit_parameters[0:5]
            else:
                avg_len = fit_parameters[0]
                std_len = fit_parameters[2] * avg_len
                avg_dia = fit_parameters[1]
                std_dia = fit_parameters[2] * avg_dia
                correlation = fit_parameters[3]
            cov = correlation * std_len * std_dia
            population = bivariate_gaussian_len_dia(
                self.long_dims,
                self.short_dims,
                [avg_dia, avg_len],
                [[std_dia**2, cov], [cov, std_len**2]],
            )
            simulated = model_spectrum(
                population, self.profiles, spectrum.peak_indices, simulation_baseline
            )
            self.population_matrix = population
        # v0 quirk A1-09: the raw spectrum is indexed with simulation-grid indices; preserved.
        residual = simulated - spectrum.normalized_absorbance[start:stop]
        residual_smoothed = simulated - spectrum.smoothed
        if population_matrix is None:
            sigmas = np.asarray([0.01] * len(spectrum.wavelengths))
            self.reduced_chi = np.sum(residual**2 / sigmas**2) / (
                len(residual) - len(fit_parameters)
            )
        self.simulated = simulated
        return Simulation(simulated, residual, residual_smoothed)
