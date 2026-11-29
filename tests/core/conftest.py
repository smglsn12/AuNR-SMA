"""Shared helpers for the core tests."""

import numpy as np


def synthetic(
    longitudinal_nm: float = 900.0,
    transverse: float = 0.3,
    baseline: float = 0.0,
    start: int = 400,
    stop: int = 1300,
    step: float = 1.0,
) -> list:
    """Two Gaussian plasmon peaks plus an optional decaying blue-side baseline."""
    wl = np.arange(start, stop + step, step, dtype=float)
    absorbance = (
        transverse * np.exp(-0.5 * ((wl - 520) / 15) ** 2)
        + np.exp(-0.5 * ((wl - longitudinal_nm) / 40) ** 2)
        + baseline * np.exp(-(wl - 400) / 400)
    )
    return ["synthetic", wl, absorbance]
