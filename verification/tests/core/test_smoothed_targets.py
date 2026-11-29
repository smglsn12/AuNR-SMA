"""The smoothed spectrum each fresh fit uses must match the one stored with the paper's fit.

For every stored result the T3 harness re-fits, v1 rebuilds the fit target (Savitzky-Golay
smoothing, normalisation, fit window and, where the stored fit used it, rebaselining) from
the input arrays stored in that result, with the stored settings, and compares it with the
stored ``smoothed_spectrum``. Bit-identity is not achievable on any machine: the paper-era
environment itself (Python 3.7, numpy 1.21.5, scipy 1.7.3) differs from the stored targets by
up to 3.6e-14, and GitHub's Linux runners by up to 6.9e-14, because the last digits of the
smoothing depend on the CPU and BLAS. The tolerance below sits above that platform noise and
far below anything a preprocessing change would produce (1e-4 or more). Ill-conditioned fits
can still switch minimum on such differences (KI-096).
"""

import sys
from pathlib import Path

import numpy as np

from aunr_sma import legacy
from aunr_sma.core.deconvolution import rebaseline
from aunr_sma.core.preprocessing import prepare_spectrum

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import run_t3  # the list of stored results is defined once, in the T3 harness

#: Largest accepted |v1 target - stored target| (targets are normalised to a maximum of 1).
TARGET_TOLERANCE = run_t3.TARGET_TOLERANCE


def test_fit_targets_match_the_stored_smoothed_spectra(data_root: Path) -> None:
    checked, problems, largest = 0, [], 0.0
    for relpath, *_ in run_t3.collect(["cases", "paper", "red", "app1"]):
        for stored in run_t3._objects(legacy.load(data_root / relpath)):
            prepared = prepare_spectrum(
                (stored.name, stored.wavelengths, stored.inputted_spectrum),
                smoothing_parameters=stored.smoothing_parameters,
                blue_edge_location=stored.blue_edge_location,
            )
            target = np.asarray(prepared.smoothed, dtype=float)
            if stored.rebaseline_spectrum:  # the fit rebaselined its target in place (v0)
                target = rebaseline(target)
            reference = np.asarray(stored.smoothed_spectrum, dtype=float)
            checked += 1
            # Same fit window on the same wavelength grid (v0 stores the window's wavelengths
            # in ``extracted_longitudinal``, KI-020).
            if not np.array_equal(prepared.wavelengths, stored.extracted_longitudinal):
                problems.append(f"{relpath}: different fit window")
                continue
            difference = float(np.max(np.abs(target - reference)))
            largest = max(largest, difference)
            if difference > TARGET_TOLERANCE:
                problems.append(f"{relpath}: max |diff| {difference:.1e}")
    assert checked == 268, checked  # 241 stored files; uncertain results hold two fits
    assert not problems, (f"largest difference {largest:.1e}", problems)
    print(f"{checked} fit targets within {largest:.1e} of the stored ones")
