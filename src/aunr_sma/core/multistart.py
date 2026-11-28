"""Multistart fitting: start points, bounds and v0's ``full_fit`` selection.

v0: ``Absorption_decon.create_x0s`` (L4901), ``create_bounds`` (L5116),
``check_x0s`` (L5175) and the generic branch of ``full_fit`` (L5513-5706),
for the two paper fit types only.

The result list layout and its sentinels are frozen because the stored paper
results use them and the analysis reads them by position:

* success: ``[best_fit, fits, bad_fits, bounds]``;
* every in-bounds start rejected: ``['Failed Fit, all fits hit bounds', bad_fits, bounds]``;
* only out-of-bounds starts kept: ``['Failed Fit, all fits hit bounds', fits, bad_fits, bounds]``.

``fits`` may contain ``[x0, 'X0 outside of bounds']`` entries and ``bad_fits``
the string ``'runtime error'``. ``best_fit`` is the same object as one
element of ``fits``.
"""

import logging
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

#: v0 sentinel for a start point outside the bounds.
X0_OUTSIDE_BOUNDS: str = "X0 outside of bounds"

#: v0 sentinel when no start point produced an accepted fit.
FAILED_FIT: str = "Failed Fit, all fits hit bounds"

#: v0 return value of ``full_fit`` for a spectrum flagged bad.
FIT_NOT_ATTEMPTED: str = "Fit not attempted, longitudinal too small"

#: Fits with a reduced chi-square above this are rejected like bound hits.
CHI2_REJECT: float = 200

#: Placeholder chi-square for out-of-bounds start points.
CHI2_OUT_OF_BOUNDS: float = 10000

#: The best chi-square must be below this for the fit to count as a success.
CHI2_SUCCESS: float = 1000


def create_x0s(fit_type: str, ar_prediction: Any) -> tuple[list[Any], ...]:
    """Default start points for a fit type.

    v0: ``Absorption_decon.create_x0s`` (L4999-5008, L5078-5087).

    Parameters
    ----------
    fit_type : str
        ``'len_dia_correlation'`` or ``'len_dia_correlation_rel_std'``.
    ar_prediction : numpy.float64
        Aspect-ratio guess from the longitudinal peak. Must stay a numpy scalar:
        ``round(np.float64, 2)`` uses numpy rounding (A1-35).

    Returns
    -------
    tuple of list
        Nine start points: mean lengths 50/100/150 nm with 5/10/20 % spread;
        diameter from ``round(L / ar_prediction, 2)``.

    Raises
    ------
    ValueError
        For other fit types.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.core.multistart import create_x0s

        x0s = create_x0s("len_dia_correlation", np.float64(6.442105263157894))
    """
    if fit_type == "len_dia_correlation_rel_std":
        return (
            [50, round(50 / ar_prediction, 2), 0.05, 0.4],
            [50, round(50 / ar_prediction, 2), 0.1, 0.4],
            [50, round(50 / ar_prediction, 2), 0.2, 0.4],
            [100, round(100 / ar_prediction, 2), 0.05, 0.4],
            [100, round(100 / ar_prediction, 2), 0.1, 0.4],
            [100, round(100 / ar_prediction, 2), 0.2, 0.4],
            [150, round(150 / ar_prediction, 2), 0.05, 0.4],
            [150, round(150 / ar_prediction, 2), 0.1, 0.4],
            [150, round(150 / ar_prediction, 2), 0.2, 0.4],
        )
    if fit_type == "len_dia_correlation":
        # v0 quirk A2-07: length spreads of 5/10/20 % (SI says 10-20 %); preserved.
        return (
            [50, 2.5, round(50 / ar_prediction, 2), round(50 / ar_prediction, 2) * 0.1, 0.4],
            [50, 5, round(50 / ar_prediction, 2), round(50 / ar_prediction, 2) * 0.1, 0.4],
            [50, 10, round(50 / ar_prediction, 2), round(50 / ar_prediction, 2) * 0.2, 0.4],
            [100, 5, round(100 / ar_prediction, 2), round(100 / ar_prediction, 2) * 0.1, 0.4],
            [100, 10, round(100 / ar_prediction, 2), round(100 / ar_prediction, 2) * 0.1, 0.4],
            [100, 20, round(100 / ar_prediction, 2), round(100 / ar_prediction, 2) * 0.2, 0.4],
            [150, 7.5, round(150 / ar_prediction, 2), round(150 / ar_prediction, 2) * 0.1, 0.4],
            [150, 15, round(150 / ar_prediction, 2), round(150 / ar_prediction, 2) * 0.1, 0.4],
            [150, 30, round(150 / ar_prediction, 2), round(150 / ar_prediction, 2) * 0.2, 0.4],
        )
    raise ValueError(f"unsupported fit type {fit_type!r}")


def create_bounds(fit_type: str) -> tuple[list[Any], list[Any]]:
    """Parameter bounds used by the paper.

    v0: ``Absorption_decon.create_bounds`` (L5149-5150, L5167-5168). The
    defaults in v0's fit-method signatures differ and were never used (A2-09).

    Parameters
    ----------
    fit_type : str
        ``'len_dia_correlation'`` or ``'len_dia_correlation_rel_std'``.

    Returns
    -------
    tuple of two lists
        Lower and upper bounds.

    Raises
    ------
    ValueError
        For other fit types.

    Examples
    --------
    .. code-block:: python

        lower, upper = create_bounds("len_dia_correlation_rel_std")
    """
    if fit_type == "len_dia_correlation_rel_std":
        return ([12, 6, 0.025, 0.2], [180, 45, 0.4, 0.8])
    if fit_type == "len_dia_correlation":
        return ([12, 1, 6, 0.5, 0.2], [180, 50, 50, 20, 0.8])
    raise ValueError(f"unsupported fit type {fit_type!r}")


def check_x0s(x0: Sequence[Any], bounds: Sequence[Sequence[Any]]) -> bool:
    """Return True if any start value lies outside the (inclusive) bounds.

    v0: ``Absorption_decon.check_x0s`` (L5175-5184).

    Parameters
    ----------
    x0 : sequence
        Start point.
    bounds : tuple of two sequences
        Lower and upper bounds.

    Returns
    -------
    bool
        ``True`` when the start point is out of bounds.

    Examples
    --------
    .. code-block:: python

        check_x0s([50, 5.56, 0.05, 0.4], ([12, 6, 0.025, 0.2], [180, 45, 0.4, 0.8]))  # True
    """
    return any(
        param < bounds[0][count] or param > bounds[1][count] for count, param in enumerate(x0)
    )


def hit_bound(fit: list[Any] | str, bounds: Sequence[Sequence[Any]]) -> bool:
    """v0's rejection test for one start-point result.

    v0: ``full_fit`` L5649-5670 (paper fit types).

    Parameters
    ----------
    fit : list or str
        Result of one start-point fit.
    bounds : tuple of two sequences
        Bounds the fit ran with.

    Returns
    -------
    bool
        True for ``'runtime error'``, for a reduced chi-square above 200, or
        when ``round(kopt[i], 2)`` equals a bound for any parameter except the
        last (the correlation is never checked, A2-08). ``round`` of an
        ``np.float64`` can never equal the 0.025 rel_std bound (A3-10).

    Examples
    --------
    .. code-block:: python

        rejected = hit_bound(result, create_bounds("len_dia_correlation"))
    """
    if isinstance(fit, str):
        return True
    rejected = False
    for i in range(0, len(bounds[0]) - 1):
        if round(fit[1][i], 2) == bounds[0][i] or round(fit[1][i], 2) == bounds[1][i]:
            rejected = True
        if fit[3] > CHI2_REJECT:
            rejected = True
    return rejected


def full_fit(
    fit_one: Callable[[list[Any]], list[Any] | str],
    x0s: Sequence[list[Any]],
    bounds: tuple[list[Any], list[Any]],
) -> list[Any]:
    """Fit from every start point and select the best accepted fit.

    v0: generic branch of ``Absorption_decon.full_fit`` (L5513-5706).

    Parameters
    ----------
    fit_one : callable
        Runs one start-point fit and returns its result list or ``'runtime error'``.
    x0s : sequence of list
        Start points (:func:`create_x0s`).
    bounds : tuple of two lists
        Bounds (:func:`create_bounds`); stored as the last element of the result.

    Returns
    -------
    list
        One of the three v0 layouts described in the module docstring. The
        best fit is the first start point with the minimum reduced chi-square.

    Examples
    --------
    .. code-block:: python

        result = full_fit(lambda x0: fit_seed(x0), x0s, bounds)
        best = result[0]
    """
    fits: list[Any] = []
    bad_fits: list[Any] = []
    chisqs: list[Any] = []
    for x0 in x0s:
        bad_bound = check_x0s(x0, bounds)
        rejected = False
        if bad_bound:
            fit_temp: Any = [x0, X0_OUTSIDE_BOUNDS]
        else:
            fit_temp = fit_one(x0)
            rejected = hit_bound(fit_temp, bounds)
        if not rejected and not bad_bound:
            fits.append(fit_temp)
            chisqs.append(fit_temp[3])
        if not rejected and bad_bound:
            # Out-of-bounds starts are kept in `fits` with a placeholder chi-square.
            fits.append(fit_temp)
            chisqs.append(CHI2_OUT_OF_BOUNDS)
        if rejected:
            bad_fits.append(fit_temp)
    if len(chisqs) != 0:
        # Builtin min and list.index: first start point with the minimum wins (A3-12).
        if min(chisqs) < CHI2_SUCCESS:
            best_fit = fits[chisqs.index(min(chisqs))]
            return [best_fit, fits, bad_fits, bounds]
        logger.info("all fits hit bounds, fit unsuccessful")
        return [FAILED_FIT, fits, bad_fits, bounds]
    logger.info("all fits hit bounds, fit unsuccessful")
    return [FAILED_FIT, bad_fits, bounds]
