"""Spectrum preprocessing: v0's ``Absorption_decon.__init__`` as pure functions.

The steps run in v0's order (A1 §2.5):

1. load the spectrum and subtract its minimum;
2. round every wavelength to an integer;
3. regrid to 1 nm only if the rounded spacing is not 1 nm everywhere;
4. normalise to the maximum of the full recorded range;
5. Savitzky-Golay smoothing, then min-subtract and max-normalise again;
6. drop points below 401 nm (start of the simulated grid);
7. find the transverse and longitudinal peaks (``guess_AR``) and flag bad
   spectra;
8. either extract the longitudinal peak (first-pass classifier, which also
   computes the route-deciding ``blue_threshold``) or index the window on the
   simulation grid;
9. cut the blue edge of the fit window (650 nm or 790 nm on the paper path);
10. align the window indices with the 401-1699 nm simulation grid.

Every comparison, rounding and ``min``/``max`` call keeps v0's semantics
(numpy scalars, builtin ``min``/``max``, ``round`` on ``np.float64``), because
the route decision ``blue_threshold <= 0.02`` and the initial guesses depend
on them (A1-13, A1-35). v0's diagnostic plots are not drawn.

Only the paper's constructor settings are supported: smoothing on, no
``blue_baseline`` and no ``red_edge_threshold`` (both dead, A1 §5).
"""

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import find_peaks, savgol_filter

from aunr_sma.core.grids import SIMULATION_WAVELENGTHS
from aunr_sma.io.spectra import read_spectrum_csv, sample_name

logger = logging.getLogger(__name__)

#: A spectrum: a CSV path, or ``(name, wavelengths, absorbance)`` as built by v0's
#: notebook ``extract_spectra`` for plate-reader data.
SpectrumSource = str | os.PathLike[str] | Sequence[Any]


@dataclass
class PreparedSpectrum:
    """State of a preprocessed spectrum (v0 ``Absorption_decon`` attributes).

    Field names map to v0 attribute names as follows.

    ================================  =================================
    v1 field                          v0 attribute
    ================================  =================================
    ``name``                          ``name``
    ``input_wavelengths``             ``inputted_wavelengths``
    ``input_absorbance``              ``inputted_intens``
    ``normalized_absorbance``         ``intens``
    ``smoothing_error``               ``err``
    ``wavelengths``                   ``wavelengths`` (fit window)
    ``smoothed``                      ``smoothed_intens`` (fit target)
    ``wavelengths_401``               ``wavelengths_old``
    ``smoothed_401``                  ``smoothed_intens_old``
    ``peak_indices``                  ``peak_indicies``
    ``peak_indices_401``              ``peak_indicies_old``
    ``smoothing_parameters``          ``smoothing_params``
    ``interpolated``                  (local ``big_issue``)
    ================================  =================================

    The remaining fields carry v0's names. Peak and threshold fields are
    ``None`` where v0 never set the attribute (bad spectra, or no longitudinal
    extraction). ``wavelengths``, ``smoothed`` and ``smoothing_error`` are
    Python lists after a longitudinal extraction, as in v0.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core.preprocessing import prepare_spectrum

        prepared = prepare_spectrum("Long Rod.csv", smoothing_parameters=(51, 3))
        print(prepared.name, prepared.longitudinal_peak_wavelength)
    """

    name: str
    input_wavelengths: np.ndarray
    input_absorbance: np.ndarray
    normalized_absorbance: np.ndarray
    smoothing_error: Any
    wavelengths: Any
    smoothed: Any
    wavelengths_401: np.ndarray
    smoothed_401: np.ndarray
    peak_indices: list[Any] | None
    peak_indices_401: list[Any]
    ar_prediction: Any
    bad_spectrum: bool
    smoothing_parameters: Sequence[int]
    blue_edge_location: Any
    pick_longitudinal: bool
    min_longitudinal_threshold: float
    interpolated: bool
    transverse_peak_intensity: Any = None
    transverse_peak_wavelength: Any = None
    longitudinal_peak_wavelength: Any = None
    blue_threshold: Any = None
    red_threshold: Any = None
    longitudinal_threshold: Any = None


def load_spectrum(
    source: SpectrumSource, root: str | os.PathLike[str] | None = None
) -> tuple[str, np.ndarray, np.ndarray]:
    """Load a spectrum and subtract its minimum (v0 L188-208).

    Parameters
    ----------
    source : str, os.PathLike or sequence
        A CSV path, or ``(name, wavelengths, absorbance)``.
    root : str or os.PathLike, optional
        Input root for the sample-name rule (:func:`aunr_sma.io.spectra.sample_name`).

    Returns
    -------
    name : str
        Sample name (:func:`aunr_sma.io.spectra.sample_name` for paths).
    wavelengths : numpy.ndarray
        Wavelengths (a copy: v0 rounded the caller's array in place, A1-05).
    absorbance : numpy.ndarray
        Absorbance minus its minimum.

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.core.preprocessing import load_spectrum

        name, wl, absorbance = load_spectrum(["B2", np.arange(400, 1100), np.ones(700)])
    """
    if isinstance(source, str | os.PathLike):
        wavelengths, absorbance = read_spectrum_csv(source)
        return sample_name(source, root), wavelengths, absorbance
    name, raw_wavelengths, raw_absorbance = source
    # Arrays keep v0's numpy-scalar semantics (A1-35); v0 notebooks always passed arrays.
    raw_absorbance = np.asarray(raw_absorbance)
    return name, np.array(raw_wavelengths, copy=True), raw_absorbance - min(raw_absorbance)


def round_and_regrid(
    wavelengths: np.ndarray, absorbance: np.ndarray
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Round wavelengths and regrid to 1 nm when the spacing is irregular.

    v0: ``Absorption_decon.__init__`` L210-229.

    Parameters
    ----------
    wavelengths : numpy.ndarray
        Wavelengths; rounded **in place** element by element with ``round``.
    absorbance : numpy.ndarray
        Baseline-subtracted absorbance.

    Returns
    -------
    wavelengths, absorbance : numpy.ndarray
        On a 1 nm grid.
    interpolated : bool
        Whether linear interpolation was needed (40 dataset CSVs need it; none of
        them reaches a paper figure, KI-093).

    Examples
    --------
    .. code-block:: python

        wl, absorbance, interpolated = round_and_regrid(wl, absorbance)
    """
    # v0 rounds element-wise in place with builtin round (round-half-even), keeping the dtype.
    for i in range(0, len(wavelengths)):
        wavelengths[i] = round(wavelengths[i])
    interpolated = bool(np.any(np.diff(wavelengths) != 1))
    if interpolated:
        # v0 printed "BIG ISSUE STOPPPPPP" here; rounding happens before the check (A1-06).
        logger.warning("wavelength spacing is not 1 nm after rounding; interpolating linearly")
        f = interp1d(wavelengths, absorbance)
        one_int_wavelengths = np.arange(min(wavelengths), max(wavelengths) + 1)
        absorbance = f(one_int_wavelengths)
        wavelengths = one_int_wavelengths
    return wavelengths, absorbance, interpolated


def smooth_spectrum(
    intensities: np.ndarray, smoothing_parameters: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Savitzky-Golay smoothing followed by min-max normalisation.

    v0: ``Absorption_decon.smooth_spectrum`` (L701-755), without the plot.

    Parameters
    ----------
    intensities : numpy.ndarray
        Max-normalised absorbance over the full recorded range.
    smoothing_parameters : sequence of int
        ``(window, polyorder)``; the paper uses (5, 3), (51, 3) and (101, 3).

    Returns
    -------
    smoothed : numpy.ndarray
        Smoothed spectrum, min-subtracted and divided by its maximum.
    error : numpy.ndarray
        ``abs(smoothed - intensities)``.

    Examples
    --------
    .. code-block:: python

        smoothed, error = smooth_spectrum(intensities, (51, 3))
    """
    window_size, poly_order = smoothing_parameters[0], smoothing_parameters[1]
    yy_sg = savgol_filter(intensities, window_size, poly_order)
    # Both normalisations use the full recorded range, before trimming to 401 nm (A1-07).
    yy_sg = yy_sg - min(yy_sg)
    yy_sg = yy_sg / max(yy_sg)
    err = yy_sg - intensities
    return yy_sg, np.abs(err)


def _simulation_index(value: Any, what: str) -> Any:
    """Index of ``value`` on the simulation grid, or a clear error (v0: IndexError)."""
    matches = np.where(np.round(value, 0) == SIMULATION_WAVELENGTHS)
    if len(matches[0]) == 0:
        raise ValueError(f"{what} wavelength {value} nm is outside the simulated 401-1699 nm grid")
    return matches[0][0]


def set_wavelength_scale(
    wavelengths: np.ndarray, smoothed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    """Trim the spectrum to >= 401 nm and locate it on the simulation grid.

    v0: ``Absorption_decon.set_wavelength_scale`` (L474-493).

    Parameters
    ----------
    wavelengths, smoothed : numpy.ndarray
        Spectrum on a 1 nm grid.

    Returns
    -------
    wavelengths, smoothed : numpy.ndarray
        Without the points below 401 nm (only these two arrays are trimmed;
        v0 left ``intens`` and ``err`` untrimmed, A1-09).
    indices : list
        ``[first, last + 1, "Red" | "Blue"]`` on the simulation grid.

    Raises
    ------
    ValueError
        If the spectrum ends beyond 1699 nm (v0 raised IndexError, A1-10).

    Examples
    --------
    .. code-block:: python

        wl, smoothed, indices = set_wavelength_scale(wl, smoothed)
    """
    min_wavelength = min(wavelengths)
    if min_wavelength >= 401:
        index_first_wavelength = _simulation_index(min_wavelength, "first")
        start_type = "Red"
    if min_wavelength < 401:
        gap_to_401 = int(401 - min_wavelength)
        smoothed = smoothed[gap_to_401 : len(smoothed)]
        wavelengths = wavelengths[gap_to_401 : len(wavelengths)]
        index_first_wavelength = 0
        start_type = "Blue"
    index_last_wavelength = _simulation_index(max(wavelengths), "last")
    return wavelengths, smoothed, [index_first_wavelength, index_last_wavelength + 1, start_type]


@dataclass(frozen=True)
class ARGuess:
    """Result of v0's ``guess_AR`` peak search.

    Attributes
    ----------
    ar_prediction : numpy.float64 or str
        ``(peak - 420) / 95``, or ``'NA'`` when no usable peak was found.
    peak_wavelength, longitudinal, transverse_wavelength
        Longitudinal peak wavelength and intensity, transverse peak
        wavelength (``'NA'`` where v0 returned ``'NA'``).
    transverse_intensity
        Smoothed intensity at the transverse peak (``None`` if not searched).
    bad
        Whether ``guess_AR`` itself flagged the spectrum as bad.

    Examples
    --------
    .. code-block:: python

        guess = guess_ar(wavelengths_401, smoothed_401)
        print(guess.ar_prediction)
    """

    ar_prediction: Any
    peak_wavelength: Any
    longitudinal: Any
    transverse_wavelength: Any
    transverse_intensity: Any
    bad: bool


_NA_GUESS = ("NA", "NA", "NA", "NA")


def _longitudinal_guess(
    wavelengths: np.ndarray, smoothed: np.ndarray, start: int, transverse: Any, intensity: Any
) -> ARGuess:
    """Longitudinal part of ``guess_AR`` shared by the 500 nm and 600 nm branches."""
    longitudinal_peak = find_peaks(
        smoothed[start : len(smoothed)], height=0.15, distance=50, width=20
    )
    # v0 printed this maximum unconditionally (L571/L607): an empty tail raised ValueError there.
    tail_max = max(smoothed[start : len(smoothed)])
    if len(longitudinal_peak[0]) != 0:
        # v0 takes the FIRST peak found, not the highest (A1-12).
        peak_location = longitudinal_peak[0][0] + start
        longitudinal = smoothed[peak_location]
        peak_wavelength = wavelengths[peak_location]
        ar = (peak_wavelength - 420) / 95
        if longitudinal > 0.2:
            return ARGuess(ar, peak_wavelength, longitudinal, transverse, intensity, False)
        if longitudinal < 0.2:
            return ARGuess(*_NA_GUESS, intensity, True)
        # v0 returned None here and crashed with TypeError (A1-11).
        raise ValueError("longitudinal peak intensity is exactly 0.2; v0 cannot process this")
    if tail_max == 1:
        # No peak found but the global maximum lies red of the transverse peak (incomplete
        # spectra land here, A1-12); v0 takes the first point equal to 1 in the whole array.
        peak_location = list(smoothed).index(1)
        peak_wavelength = wavelengths[peak_location]
        ar = (peak_wavelength - 420) / 95
        longitudinal = smoothed[peak_location]
        return ARGuess(ar, peak_wavelength, longitudinal, transverse, intensity, False)
    return ARGuess(*_NA_GUESS, intensity, True)


def guess_ar(wavelengths: np.ndarray, smoothed: np.ndarray) -> ARGuess:
    """Find the plasmon peaks and the initial aspect-ratio guess.

    v0: ``Absorption_decon.guess_AR`` (L538-637). The aspect ratio follows
    ``LSPR = 420 + 95 AR``.

    Parameters
    ----------
    wavelengths, smoothed : numpy.ndarray
        The >= 401 nm spectrum.

    Returns
    -------
    ARGuess
        Peaks, aspect-ratio guess and v0's badness flag.

    Raises
    ------
    ValueError
        If the longitudinal intensity is exactly 0.2 (v0 crashed, A1-11).

    Examples
    --------
    .. code-block:: python

        guess = guess_ar(wavelengths_401, smoothed_401)
    """
    if 500 in wavelengths:
        blue_edge = list(wavelengths).index(500)
        window = smoothed[blue_edge : blue_edge + 75]
        transverse_peak = find_peaks(window, height=0.15, distance=50)
        if len(transverse_peak[0]) == 0:
            # No transverse peak: use the window maximum, located by value in the whole array.
            transverse_peak_index = list(smoothed).index(max(window))
            transverse_peak_wavelength = wavelengths[transverse_peak_index]
            start = transverse_peak_index + 5
        else:
            start = blue_edge + transverse_peak[0][0] + 5
            transverse_peak_wavelength = transverse_peak[0][0] + 500
        transverse_peak_index = list(wavelengths).index(transverse_peak_wavelength)
        intensity = smoothed[transverse_peak_index]
        return _longitudinal_guess(
            wavelengths, smoothed, int(start), transverse_peak_wavelength, intensity
        )
    if 600 in wavelengths:
        start = list(wavelengths).index(600)
        return _longitudinal_guess(wavelengths, smoothed, start, "NA", None)
    return ARGuess(*_NA_GUESS, None, True)


def find_longitudinal_threshold(
    wavelengths: np.ndarray,
    smoothed: np.ndarray,
    longitudinal_peak_wavelength: Any,
    min_longitudinal_threshold: float,
) -> tuple[Any, Any, Any]:
    """Absorbance thresholds around the longitudinal peak (route decision).

    v0: ``Absorption_decon.find_longitudinal_threshold`` (L424-471).
    ``blue_threshold`` decides the paper's route: ``<= 0.02`` means the
    spectrum returns to baseline between the peaks (650 nm procedure).

    Parameters
    ----------
    wavelengths, smoothed : numpy.ndarray
        The >= 401 nm spectrum.
    longitudinal_peak_wavelength
        Wavelength of the longitudinal peak.
    min_longitudinal_threshold : float
        Floor; 0.001 in the paper's first-pass classifier.

    Returns
    -------
    threshold, blue_threshold, red_threshold
        ``threshold`` is the larger of the two if both are below 1, else the
        smaller. Values are ``round(np.float64, 2)`` (numpy rounding, A1-13)
        or the floor itself.

    Examples
    --------
    .. code-block:: python

        threshold, blue, red = find_longitudinal_threshold(wl, smoothed, 1059.0, 0.001)
    """
    longitudinal = list(wavelengths).index(longitudinal_peak_wavelength)
    if smoothed[longitudinal] != max(smoothed):
        sample = smoothed / smoothed[longitudinal]
    else:
        sample = smoothed
    blue_threshold = None
    red_threshold = None
    # Any point at or red of the peak below the floor sets the red threshold to the floor.
    if np.any(sample[longitudinal:] < min_longitudinal_threshold):
        red_threshold = min_longitudinal_threshold
    # Blue side: v0 checks indices peak..1 and never index 0 (A1-13).
    if np.any(sample[1 : longitudinal + 1] < min_longitudinal_threshold):
        blue_threshold = min_longitudinal_threshold
    if blue_threshold is None:
        blue_threshold = min(sample[0:longitudinal])
        # round() of an np.float64 uses numpy rounding (0.015 -> 0.02, 0.025 -> 0.02), A1-13.
        blue_threshold = round(blue_threshold + 0.01, 2)
    if red_threshold is None:
        red_threshold = round(sample[len(sample) - 1] + 0.01, 2)
    if max([blue_threshold, red_threshold]) < 1.0:
        true_threshold = max([blue_threshold, red_threshold])
    else:
        true_threshold = min([blue_threshold, red_threshold])
    return true_threshold, blue_threshold, red_threshold


def find_longitudinal(
    wavelengths: np.ndarray,
    smoothed: np.ndarray,
    error: np.ndarray,
    threshold: Any,
    longitudinal_peak_wavelength: Any,
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Extract the longitudinal peak above ``threshold``.

    v0: ``Absorption_decon.find_longitudinal`` (L639-699). Only the
    first-pass classifier runs it; the paper discards the extraction.

    Parameters
    ----------
    wavelengths, smoothed : numpy.ndarray
        The >= 401 nm spectrum.
    error : numpy.ndarray
        Smoothing error over the full recorded range (indexed with the
        trimmed indices, as in v0, A1-09).
    threshold
        Extraction threshold from :func:`find_longitudinal_threshold`.
    longitudinal_peak_wavelength
        Wavelength of the longitudinal peak.

    Returns
    -------
    peak, peak_wavelengths, indices, peak_error : list
        Extracted intensities and wavelengths, ``[begin, end]`` indices and
        the matching error values.

    Examples
    --------
    .. code-block:: python

        peak, peak_wl, indices, err = find_longitudinal(wl, smoothed, error, 0.12, 1059.0)
    """
    longitudinal = list(wavelengths).index(longitudinal_peak_wavelength)
    if smoothed[longitudinal] != max(smoothed):
        sample = smoothed / smoothed[longitudinal]
    else:
        sample = smoothed
    if sample[longitudinal] != max(sample):
        sample = sample / sample[longitudinal]
    peak_location = longitudinal_peak_wavelength
    peak_begining = None
    peak_end = None
    peak_index_end = None
    peak_index_begining = None
    # Literal v0 loop: negative indices wrap around (A1-14; unreachable with automatic thresholds).
    for i in range(0, len(wavelengths)):
        if sample[longitudinal - i] < threshold and peak_begining is None:
            peak_index_begining = longitudinal - i
            peak_begining = peak_location - i
        if (
            longitudinal + i < len(wavelengths)
            and sample[longitudinal + i] < threshold
            and peak_end is None
        ):
            peak_index_end = longitudinal + i
            peak_end = peak_location + i
    if peak_index_end is None:
        peak_index_end = len(smoothed)
    longitudinal_peak = []
    longitudinal_peak_wavelengths = []
    err = []
    for i in range(peak_index_begining, peak_index_end):
        longitudinal_peak.append(sample[i])
        longitudinal_peak_wavelengths.append(wavelengths[i])
        err.append(error[i])
    return (
        longitudinal_peak,
        longitudinal_peak_wavelengths,
        [peak_index_begining, peak_index_end],
        err,
    )


def _check_simulation_index(index: Any) -> None:
    """Raise where v0 crashed printing ``simulation_wavelengths[index]`` (L412/L421)."""
    if not -len(SIMULATION_WAVELENGTHS) <= index < len(SIMULATION_WAVELENGTHS):
        raise ValueError(
            "the fit window reaches the end of the simulated grid (1699 nm); "
            "v0 crashed on such spectra (A1-10)"
        )


def prepare_spectrum(
    source: SpectrumSource,
    *,
    smoothing_parameters: Sequence[int] = (13, 3),
    pick_longitudinal: bool = False,
    blue_edge_location: Any = None,
    min_longitudinal_threshold: float = 0.12,
    root: str | os.PathLike[str] | None = None,
) -> PreparedSpectrum:
    """Preprocess a spectrum exactly like v0's ``Absorption_decon.__init__``.

    v0: ``Absorption_decon.__init__`` (L90-422) with ``smooth_spectrum=True``,
    ``blue_baseline=False`` and ``red_edge_threshold=None``.

    Parameters
    ----------
    source : str, os.PathLike or sequence
        CSV path or ``(name, wavelengths, absorbance)``.
    smoothing_parameters : sequence of int, default (13, 3)
        Savitzky-Golay ``(window, polyorder)``. v0's default (13, 3) is kept;
        the paper uses (5, 3), (51, 3) or (101, 3). Stored on results as given.
    pick_longitudinal : bool, default False
        True for the paper's first-pass classifier: compute the thresholds
        (``blue_threshold`` decides the route) and extract the longitudinal peak.
    blue_edge_location : int, optional
        Blue edge of the fit window in nm (650 or 790 on the paper path);
        must be one of the spectrum's wavelengths.
    min_longitudinal_threshold : float, default 0.12
        Threshold floor; the classifier uses 0.001.
    root : str or os.PathLike, optional
        Input root for the sample name of a CSV path (default: its directory).

    Returns
    -------
    PreparedSpectrum
        All preprocessing state.

    Raises
    ------
    ValueError
        Where v0 crashed (window beyond 1699 nm, blue edge not on the grid,
        longitudinal intensity exactly 0.2).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.core.preprocessing import prepare_spectrum

        # The first-pass classifier of the paper's procedure:
        classifier = prepare_spectrum(
            "Long Rod.csv", smoothing_parameters=(51, 3),
            pick_longitudinal=True, min_longitudinal_threshold=0.001,
        )
        print(classifier.bad_spectrum, classifier.blue_threshold)
    """
    name, wavelengths, absorbance = load_spectrum(source, root)
    wavelengths, absorbance, interpolated = round_and_regrid(wavelengths, absorbance)
    input_absorbance = absorbance
    input_wavelengths = wavelengths
    normalized = absorbance / max(absorbance)
    smoothed, error = smooth_spectrum(normalized, smoothing_parameters)

    # Trim to the simulated range; the >= 401 nm arrays are kept as the "_401" fields.
    wavelengths, smoothed, peak_indices_401 = set_wavelength_scale(wavelengths, smoothed)
    wavelengths_401, smoothed_401 = wavelengths, smoothed

    guess = guess_ar(wavelengths, smoothed)
    bad_spectrum = guess.bad
    if isinstance(guess.ar_prediction, str):
        bad_spectrum = True
    elif guess.longitudinal < 1.0:
        # The longitudinal peak must be the global maximum of the normalised spectrum.
        bad_spectrum = True

    prepared = PreparedSpectrum(
        name=name,
        input_wavelengths=input_wavelengths,
        input_absorbance=input_absorbance,
        normalized_absorbance=normalized,
        smoothing_error=error,
        wavelengths=wavelengths,
        smoothed=smoothed,
        wavelengths_401=wavelengths_401,
        smoothed_401=smoothed_401,
        peak_indices=None,
        peak_indices_401=peak_indices_401,
        ar_prediction=guess.ar_prediction,
        bad_spectrum=bad_spectrum,
        smoothing_parameters=smoothing_parameters,
        blue_edge_location=blue_edge_location,
        pick_longitudinal=pick_longitudinal,
        min_longitudinal_threshold=min_longitudinal_threshold,
        interpolated=interpolated,
        transverse_peak_intensity=guess.transverse_intensity,
    )
    if bad_spectrum:
        logger.info("%s: spectrum will not be fit (no dominant longitudinal peak)", name)
        return prepared

    prepared.transverse_peak_wavelength = guess.transverse_wavelength
    prepared.longitudinal_peak_wavelength = guess.peak_wavelength
    # Index of the first point equal to the peak intensity (1.0) in the >= 401 nm spectrum.
    longitudinal_index = list(smoothed_401).index(guess.longitudinal)

    if pick_longitudinal:
        threshold, blue, red = find_longitudinal_threshold(
            wavelengths,
            smoothed,
            wavelengths[longitudinal_index],
            min_longitudinal_threshold,
        )
        prepared.longitudinal_threshold = threshold
        prepared.blue_threshold = blue
        prepared.red_threshold = red
        peak, peak_wavelengths, peak_indices, peak_error = find_longitudinal(
            wavelengths, smoothed, error, threshold, wavelengths[longitudinal_index]
        )
        wavelengths, smoothed, error = peak_wavelengths, peak, peak_error
    else:
        # Second call: the spectrum already starts at >= 401 nm, so only the indices change.
        wavelengths, smoothed, peak_indices = set_wavelength_scale(wavelengths, smoothed)

    if blue_edge_location is not None:
        # Inclusive cut at the blue edge; it must be an exact grid point (A1-15).
        try:
            blue_edge_index = list(wavelengths).index(blue_edge_location)
        except ValueError:
            raise ValueError(
                f"{name}: blue edge {blue_edge_location} nm is not a wavelength of the spectrum"
            ) from None
        len_smoothed_intens_old = len(smoothed)
        wavelengths = wavelengths[blue_edge_index : len(wavelengths)]
        smoothed = smoothed[blue_edge_index : len(smoothed)]
        peak_indices[0] = blue_edge_index
        peak_indices[1] = len_smoothed_intens_old

    # Shift the window indices onto the simulation grid (v0 L410-422).
    _check_simulation_index(peak_indices[0])
    _check_simulation_index(peak_indices[1])
    if min(wavelengths) != SIMULATION_WAVELENGTHS[peak_indices[0]]:
        diff = int(min(wavelengths) - SIMULATION_WAVELENGTHS[peak_indices[0]])
        peak_indices[0] = peak_indices[0] + diff
        peak_indices[1] = peak_indices[1] + diff
        _check_simulation_index(peak_indices[0])
        _check_simulation_index(peak_indices[1])

    prepared.wavelengths = wavelengths
    prepared.smoothed = smoothed
    prepared.smoothing_error = error
    prepared.peak_indices = peak_indices
    return prepared
