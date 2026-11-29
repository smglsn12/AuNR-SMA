"""Preprocessing and routing on synthetic spectra (no dataset needed)."""

import numpy as np
import pytest

from aunr_sma.core.grids import SIMULATION_WAVELENGTHS
from aunr_sma.core.preprocessing import find_longitudinal_threshold, prepare_spectrum
from aunr_sma.pipeline import classify_spectrum

from .conftest import synthetic


@pytest.mark.parametrize(
    ("kwargs", "route"),
    [
        ({}, "constrained_650"),  # returns to baseline between the peaks
        ({"baseline": 0.2}, "variable_cutoff"),  # minimum on the red edge
        ({"longitudinal_nm": 700.0}, "peak_below_cutoff"),
        ({"transverse": 1.5}, "bad_spectrum"),  # longitudinal is not the maximum
        ({"stop": 900}, "constrained_650"),  # incomplete: peak at the red edge
    ],
)
def test_routes(kwargs: dict, route: str) -> None:
    assert classify_spectrum(synthetic(**kwargs), [51, 3]).route == route


def test_variable_cutoff_threshold_is_a_rounded_numpy_scalar() -> None:
    spectrum = classify_spectrum(synthetic(baseline=0.2), [51, 3]).spectrum
    assert isinstance(spectrum.blue_threshold, np.float64)
    assert spectrum.blue_threshold == 0.07


def test_threshold_uses_numpy_rounding() -> None:
    # min + 0.01 == 0.015: numpy rounds to 0.02 (constrained route), Python's round to 0.01.
    wl = np.arange(401, 431, dtype=float)
    smoothed = np.full(30, 0.5)
    smoothed[5] = np.float64(0.005)
    smoothed[20] = 1.0
    _, blue, _ = find_longitudinal_threshold(wl, smoothed, 421.0, 0.001)
    assert blue == 0.02 and round(0.005 + 0.01, 2) == 0.01


@pytest.mark.parametrize("edge", [650, 790])
def test_fit_window_is_aligned_with_the_simulation_grid(edge: int) -> None:
    prepared = prepare_spectrum(
        synthetic(start=380), smoothing_parameters=[51, 3], blue_edge_location=edge
    )
    start, stop = prepared.peak_indices[0], prepared.peak_indices[1]
    assert prepared.wavelengths[0] == edge == SIMULATION_WAVELENGTHS[start]
    assert stop - start == len(prepared.smoothed) == len(prepared.wavelengths)
    assert SIMULATION_WAVELENGTHS[stop - 1] == prepared.wavelengths[-1]


def test_spectrum_below_401_is_trimmed_but_raw_arrays_are_not() -> None:
    prepared = prepare_spectrum(synthetic(start=380), smoothing_parameters=[51, 3])
    assert prepared.peak_indices_401[2] == "Blue" and prepared.wavelengths_401[0] == 401
    # v0 quirk A1-09: the normalised raw spectrum keeps the full recorded range.
    assert len(prepared.normalized_absorbance) == len(prepared.input_wavelengths) == 921
    assert prepared.peak_indices[:2] == [0, 900]


def test_irregular_spacing_is_regridded_to_1_nm() -> None:
    prepared = prepare_spectrum(synthetic(step=2.0), smoothing_parameters=[51, 3])
    assert prepared.interpolated
    assert np.all(np.diff(prepared.input_wavelengths) == 1)


def test_caller_arrays_are_not_modified_and_settings_are_kept() -> None:
    source = synthetic()
    source[1] = source[1] + 0.3  # rounded by the preprocessing
    before = source[1].copy()
    smoothing = (51, 3)
    prepared = prepare_spectrum(source, smoothing_parameters=smoothing)
    assert np.array_equal(source[1], before)  # v0 rounded these in place (A1-05)
    assert prepared.input_wavelengths[0] == 400.0
    assert prepared.smoothing_parameters is smoothing


def test_errors_where_v0_crashed() -> None:
    with pytest.raises(ValueError, match="blue edge"):
        prepare_spectrum(synthetic(), smoothing_parameters=[51, 3], blue_edge_location=650.5)
    with pytest.raises(ValueError, match="1699"):
        prepare_spectrum(synthetic(stop=1750), smoothing_parameters=[51, 3])
