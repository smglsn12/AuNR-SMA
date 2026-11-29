"""The two size-distribution models fitted in the paper (one start point each).

* ``len_dia_correlation`` (5 parameters): mean length, length std, mean
  diameter, diameter std, length-diameter correlation.
* ``len_dia_correlation_rel_std`` (4 parameters, the "less flexible" model of
  the constrained 650 nm procedure): mean length, mean diameter, one relative
  std for both, correlation.

Both build a bivariate normal population on the (diameter, length) grid, mix
the simulated single-particle spectra with it and fit the windowed spectrum
with ``curve_fit(..., sigma=0.01, maxfev=200, bounds=bounds, p0=x0)``
(trust-region reflective, 2-point Jacobian).

Preserved v0 behaviour:

* only the rel_std model renormalises the windowed model to max 1 (A2-01);
* the returned population matrix, reduced chi-square and size statistics come
  from the **last** model evaluation inside ``curve_fit`` (usually a
  finite-difference probe next to the optimum), not from the optimum itself
  (A2-02/A3-13);
* a ``RuntimeError`` from ``curve_fit`` (more than 200 evaluations) becomes the
  string ``'runtime error'``; other exceptions propagate (A2-06).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import curve_fit

from aunr_sma.core.population import (
    SizeDistributions,
    bivariate_gaussian_len_dia,
    model_spectrum,
    size_distributions,
)

#: The fit types used by the paper (v0 ``fit_type`` strings).
FitType = Literal["len_dia_correlation", "len_dia_correlation_rel_std"]
FIT_TYPES: tuple[str, ...] = ("len_dia_correlation", "len_dia_correlation_rel_std")

#: Sentinel v0 stores when ``curve_fit`` raises ``RuntimeError``.
RUNTIME_ERROR: str = "runtime error"


@dataclass
class FitProblem:
    """Everything a single-start fit needs (v0 read these from ``self``).

    Attributes
    ----------
    wavelengths : numpy.ndarray
        Fit-window wavelengths (curve_fit ``xdata``; the model ignores them).
    target : numpy.ndarray
        Fit-window smoothed spectrum (curve_fit ``ydata``).
    profiles : numpy.ndarray
        ``(46, 491, 1299)`` single-particle profiles.
    peak_range : sequence
        Fit window on the simulation grid (v0 ``peak_indicies``).
    lengths, diameters, ars : numpy.ndarray
        Size and aspect-ratio grids.
    simulation_baseline : bool
        Subtract the window minimum from the model spectrum.

    Examples
    --------
    .. code-block:: python

        problem = FitProblem(wl, target, profiles, [249, 900], lengths, diameters, ars, True)
    """

    wavelengths: Any
    target: Any
    profiles: np.ndarray
    peak_range: Sequence[Any]
    lengths: np.ndarray
    diameters: np.ndarray
    ars: np.ndarray
    simulation_baseline: bool = False


@dataclass
class SeedFitState:
    """Side effects of one start-point fit, as v0 left them on ``self``.

    Attributes
    ----------
    population_matrix, reduced_chi
        Values from the last model evaluation (``None`` if never evaluated).
    fitted_params : numpy.ndarray or None
        ``kopt`` on success.
    distributions : SizeDistributions or None
        Size statistics of ``population_matrix`` on success.
    trace : list
        One ``[L, sL, D, sD, rho, chi2]`` row per model evaluation when
        ``store_fits`` is set (Fig 4g/h), else empty.

    Examples
    --------
    .. code-block:: python

        result, state = fit_len_dia_correlation(problem, x0, bounds)
        print(state.reduced_chi)
    """

    population_matrix: Any = None
    reduced_chi: Any = None
    fitted_params: Any = None
    distributions: SizeDistributions | None = None
    trace: list[list[Any]] = field(default_factory=list)


def _run_curve_fit(
    problem: FitProblem,
    model: Callable[..., np.ndarray],
    x0: Sequence[Any],
    bounds: Any,
    sigmas: np.ndarray,
    state: SeedFitState,
    with_trace_slot: bool,
) -> list[Any] | str:
    """curve_fit with v0's arguments and its result layout / sentinel."""
    try:
        kopt, kcov = curve_fit(
            model,
            problem.wavelengths,
            problem.target,
            sigma=sigmas,
            maxfev=200,
            bounds=bounds,
            p0=x0,
        )
        state.fitted_params = kopt
        # Statistics of the LAST evaluated population, not of kopt (A2-02); preserved.
        state.distributions = size_distributions(
            state.population_matrix, problem.lengths, problem.diameters, problem.ars
        )
        result = [
            state.population_matrix,
            kopt,
            kcov,
            state.reduced_chi,
            state.distributions.moments,
            x0,
        ]
        if with_trace_slot:
            # len_dia_correlation always returns the trace slot ([] unless store_fits).
            result.append(state.trace)
        return result
    except RuntimeError:
        return RUNTIME_ERROR


def fit_len_dia_correlation(
    problem: FitProblem,
    x0: Sequence[Any],
    bounds: Any,
    *,
    store_fits: bool = False,
) -> tuple[list[Any] | str, SeedFitState]:
    """Fit the 5-parameter length-diameter model from one start point.

    v0: ``Absorption_decon.fit_len_dia_correlation`` (L1409-1533). The caller
    applies v0's ``rebaseline`` to ``problem.target`` beforehand.

    Parameters
    ----------
    problem : FitProblem
        Data, profiles and grids.
    x0 : sequence
        ``[mean_len, std_len, mean_dia, std_dia, correlation]``.
    bounds : tuple of two lists
        Lower and upper bounds (paper: ``([12, 1, 6, 0.5, 0.2], [180, 50, 50, 20, 0.8])``).
    store_fits : bool, default False
        Record every model evaluation (Fig 4g/h trajectories).

    Returns
    -------
    result : list or str
        ``[population, kopt, kcov, reduced_chi, true_distributions, x0, trace]``
        or ``'runtime error'``.
    state : SeedFitState
        v0's per-object side effects (last evaluation).

    Examples
    --------
    .. code-block:: python

        result, state = fit_len_dia_correlation(
            problem, [100, 10, 15.52, 1.552, 0.4], ([12, 1, 6, 0.5, 0.2], [180, 50, 50, 20, 0.8])
        )
    """
    state = SeedFitState()
    # Uniform 0.01 uncertainties (v0): scales the residuals and chi-square, not just kcov.
    sigmas = np.asarray([0.01] * len(problem.wavelengths))

    def model(
        es: Any, avg_len: Any, std_len: Any, avg_dia: Any, std_dia: Any, correlation: Any
    ) -> np.ndarray:
        cov = correlation * std_len * std_dia
        population = bivariate_gaussian_len_dia(
            problem.lengths,
            problem.diameters,
            [avg_dia, avg_len],
            [[std_dia**2, cov], [cov, std_len**2]],
        )
        state.population_matrix = population
        # No renormalisation inside the window for this model (A2-01).
        spectrum_final = model_spectrum(
            population, problem.profiles, problem.peak_range, problem.simulation_baseline
        )
        res = spectrum_final - problem.target
        reduced_chi = np.sum(res**2 / sigmas**2) / (len(res) - len(x0))
        state.reduced_chi = reduced_chi
        if store_fits:
            state.trace.append([avg_len, std_len, avg_dia, std_dia, correlation, reduced_chi])
        return spectrum_final

    return _run_curve_fit(problem, model, x0, bounds, sigmas, state, with_trace_slot=True), state


def fit_len_dia_correlation_rel_std(
    problem: FitProblem,
    x0: Sequence[Any],
    bounds: Any,
) -> tuple[list[Any] | str, SeedFitState]:
    """Fit the 4-parameter model with one relative std from one start point.

    v0: ``Absorption_decon.fit_len_dia_correlation_rel_std`` (L1812-1935).
    The caller applies v0's ``rebaseline`` to ``problem.target`` beforehand.

    Parameters
    ----------
    problem : FitProblem
        Data, profiles and grids.
    x0 : sequence
        ``[mean_len, mean_dia, rel_std, correlation]``; ``std_len = rel_std * mean_len``
        and ``std_dia = rel_std * mean_dia``.
    bounds : tuple of two lists
        Lower and upper bounds (paper: ``([12, 6, 0.025, 0.2], [180, 45, 0.4, 0.8])``).

    Returns
    -------
    result : list or str
        ``[population, kopt, kcov, reduced_chi, true_distributions, x0]`` or
        ``'runtime error'``.
    state : SeedFitState
        v0's per-object side effects (last evaluation).

    Examples
    --------
    .. code-block:: python

        result, state = fit_len_dia_correlation_rel_std(
            problem, [100, 14.89, 0.1, 0.4], ([12, 6, 0.025, 0.2], [180, 45, 0.4, 0.8])
        )
    """
    state = SeedFitState()
    sigmas = np.asarray([0.01] * len(problem.wavelengths))

    def model(es: Any, avg_len: Any, avg_dia: Any, rel_std: Any, correlation: Any) -> np.ndarray:
        std_len = rel_std * avg_len
        std_dia = rel_std * avg_dia
        cov = correlation * std_len * std_dia
        population = bivariate_gaussian_len_dia(
            problem.lengths,
            problem.diameters,
            [avg_dia, avg_len],
            [[std_dia**2, cov], [cov, std_len**2]],
        )
        state.population_matrix = population
        spectrum = model_spectrum(
            population, problem.profiles, problem.peak_range, problem.simulation_baseline
        )
        # Only this model renormalises inside the fit window (A2-01); preserved.
        spectrum_final = spectrum / max(spectrum)
        res = spectrum_final - problem.target
        reduced_chi = np.sum(res**2 / sigmas**2) / (len(res) - len(x0))
        state.reduced_chi = reduced_chi
        return spectrum_final

    return _run_curve_fit(problem, model, x0, bounds, sigmas, state, with_trace_slot=False), state
