"""SI S8 tip-geometry spectra, shipped with the package (no dataset needed)."""

import numpy as np
import pytest

from aunr_sma.analysis import si_extra


def test_si_s8_spectra_load_from_the_package():
    s8 = si_extra.si_s8_tip_geometry()
    assert (s8.diameter_nm, s8.length_nm) == (24.0, 56.988)
    assert len(s8.wavelengths) == len(s8.spherical_tips) == len(s8.flat_tips) == 129
    assert np.all(np.diff(s8.wavelengths) > 0)
    # The simulations span about 300-1853 nm, enough for the published 400-1000 nm.
    assert s8.wavelengths[0] == pytest.approx(300.0, abs=0.5)
    assert s8.wavelengths[-1] == pytest.approx(1852.7, abs=0.5)


def test_si_s8_flat_tips_red_shift_the_longitudinal_peak():
    # Published S8: spherical tips peak near 651 nm (1.09e-14), flat tips near 705 nm (1.57e-14).
    s8 = si_extra.si_s8_tip_geometry()
    assert s8.wavelengths[s8.spherical_tips.argmax()] == pytest.approx(651.9, abs=0.1)
    assert s8.wavelengths[s8.flat_tips.argmax()] == pytest.approx(704.7, abs=0.1)
    assert s8.spherical_tips.max() == pytest.approx(1.0901e-14, rel=1e-4)
    assert s8.flat_tips.max() == pytest.approx(1.5653e-14, rel=1e-4)
