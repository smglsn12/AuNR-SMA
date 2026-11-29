"""Data for Supporting Information items that no :mod:`figure_data` function covers.

- SI S1a: the Long Rod sample spectrum as Figure 1 notebook cells 10-11 normalised it.
- SI S4: the Long Rod spectrum next to a mixture spectrum simulated from its TEM-measured
  size distribution. **No v0 code made this figure**; it is rebuilt from the published
  panel (see :func:`si_s4_tem_recreation`).
- SI S7: a sample spectrum with spheres (AuNS) and unreacted growth solution, fitted with
  simulated rods, simulated spheres and the growth-solution (H12) spectrum in three
  ways: rods only; rods, spheres and growth solution all fitted; the sphere amount fixed
  from the TEM-measured spheres. The original was made with a pre-release fitting
  procedure that was never version-controlled; the v1 panel is the TEM-informed case
  (see :func:`si_s7_cases` and :func:`si_s7_recreation`).
- SI S8: simulated spectra of one rod with hemispherical and with flat tips. **No v0 code
  made this figure**; the two SCUFF-EM spectra behind it ship with the package (see
  :func:`si_s8_tip_geometry`).
- Tables S1 and S2 in the SI layout (models as rows), with the published Table S2 values
  for the models that are too slow to recompute by default.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.constants import speed_of_light
from scipy.io import loadmat
from scipy.optimize import curve_fit

from aunr_sma import legacy
from aunr_sma.analysis.figure_data import LONG_ROD_040424
from aunr_sma.analysis.overlap import (
    OverlapResult,
    overlap_with_projected_normal,
    tem_population_matrix,
)
from aunr_sma.config import data_dir
from aunr_sma.core.grids import SIMULATION_WAVELENGTHS, default_diameters, default_lengths
from aunr_sma.core.kernels import calculate_spectrum
from aunr_sma.core.multistart import CHI2_REJECT, create_bounds, create_x0s
from aunr_sma.core.population import bivariate_gaussian_len_dia, model_spectrum
from aunr_sma.core.preprocessing import guess_ar, smooth_spectrum
from aunr_sma.io.profiles import (
    SPHERE_ASPECT_RATIOS,
    SPHERE_DIAMETERS,
    load_profiles,
    load_sphere_profiles,
)
from aunr_sma.io.tem import (
    CLASS_SWITCH_AR,
    ROD_CLASS,
    TEMSizes,
    particles_from_mat,
    truth_statistics,
)
from aunr_sma.workflows.application2 import OUTPUT_COLUMNS, PARAM_GRID, TABLE_S1_MODELS

__all__ = [
    "LONG_ROD_CSV",
    "MODEL_LABELS",
    "OUTPUT_LABELS",
    "S7_GROWTH_SOLUTION",
    "S7_SAMPLE",
    "S7_SPECTRA_CSV",
    "S7_TEM_FILE",
    "S8_SPECTRA_CSV",
    "TABLE_S2_PUBLISHED_PERCENT",
    "CompositeFit",
    "S7Cases",
    "SpectrumComparison",
    "TEMSpheres",
    "TipGeometrySpectra",
    "fit_from_starts",
    "long_rod_sample_spectrum",
    "published_table_s2",
    "si_s4_tem_recreation",
    "si_s7_cases",
    "si_s7_recreation",
    "si_s8_tip_geometry",
    "table_s1",
    "table_s2_si_layout",
    "tem_spheres",
    "usable_sphere_profiles",
    "valid_sphere_cells",
]

#: Long Rod spectrum read by the Figure 1 notebook (dataset root).
LONG_ROD_CSV: Path = Path("Long Rod.csv")

#: Model names used in Tables S1/S2 (v0 keys -> SI row labels).
MODEL_LABELS: dict[str, str] = {
    "ENET": "Elastic Net",
    "BR": "Bayesian Ridge",
    "KRR": "Kernel Ridge",
    "GPR": "Gaussian Process (not in SI)",
    "KNR": "K-Neighbors",
    "SVR": "Support Vector",
    "RFR": "Random Forest",
    "GBR": "Gradient Boosting",
}

_MU, _SIGMA = "\N{GREEK SMALL LETTER MU}", "\N{GREEK SMALL LETTER SIGMA}"
#: Table S2 column headers for the six output columns (mu/sigma Length, Diameter, AR).
OUTPUT_LABELS: dict[str, str] = dict(
    zip(
        OUTPUT_COLUMNS,
        [f"{symbol}{name}" for name in ("Length", "Diameter", "AR") for symbol in (_MU, _SIGMA)],
        strict=True,
    )
)

#: Table S2 as published (percent, rounded to 0.1); rows = models, columns = outputs.
TABLE_S2_PUBLISHED_PERCENT: dict[str, tuple[float, ...]] = {
    "ENET": (21.1, 39.5, 26.1, 56.5, 17.2, 16.3),
    "BR": (22.2, 41.0, 26.4, 58.8, 17.6, 16.6),
    "KRR": (20.6, 37.9, 25.4, 51.3, 16.5, 16.3),
    "KNR": (22.0, 33.2, 21.6, 39.5, 12.4, 13.6),
    "SVR": (18.5, 35.5, 19.3, 43.0, 14.2, 15.0),
    "RFR": (21.0, 31.9, 22.4, 38.6, 11.1, 14.0),
    "GBR": (21.2, 32.2, 24.0, 36.2, 10.2, 14.1),
}


@dataclass(frozen=True)
class SpectrumComparison:
    """A measured spectrum and a simulated one on the same wavelengths (SI S4).

    Parameters
    ----------
    name : str
        Sample name.
    wavelengths : numpy.ndarray
        Wavelengths (nm) shared by both curves.
    sample : numpy.ndarray
        Measured spectrum, min-subtracted and max-normalised.
    simulated : numpy.ndarray
        Simulated mixture spectrum, min-subtracted and max-normalised.
    population : numpy.ndarray
        Population the simulation used (diameters x lengths).

    Examples
    --------
    .. code-block:: python

        s4 = si_s4_tem_recreation()
        plt.plot(s4.wavelengths, s4.simulated)
    """

    name: str
    wavelengths: np.ndarray
    sample: np.ndarray
    simulated: np.ndarray
    population: np.ndarray


def long_rod_sample_spectrum(
    data_root: str | os.PathLike[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the Long Rod spectrum as Figure 1 notebook cells 10-11 plotted it (SI S1a).

    v0::

        sample_baselined = wang_long_rod['Abs.'][0:900] - min(wang_long_rod['Abs.'][0:900])
        plt.plot(wang_long_rod['Wavelength nm.'], sample_baselined / max(sample_baselined))

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    tuple of numpy.ndarray
        ``(wavelengths, absorbance)``: 401-1299 nm, minimum 0 and maximum 1. The raw
        (unsmoothed) absorbance is used.

    Examples
    --------
    .. code-block:: python

        wavelengths, absorbance = long_rod_sample_spectrum()
    """
    table = pd.read_csv(data_dir(data_root) / LONG_ROD_CSV)
    # The file holds 899 rows (401-1299 nm), so v0's [0:900] slice keeps all of them.
    absorbance = table["Abs."][0:900]
    baselined = absorbance - min(absorbance)
    normalised = baselined / max(baselined)
    return table["Wavelength nm."].to_numpy(dtype=float), normalised.to_numpy(dtype=float)


def si_s4_tem_recreation(
    data_root: str | os.PathLike[str] | None = None,
    profiles: np.ndarray | None = None,
) -> SpectrumComparison:
    """SI S4 (rebuilt): Long Rod spectrum vs the mixture spectrum of its TEM sizes.

    No v0 code made S4; this reconstruction was identified from the published panel:

    * Sample: **Long Rod**. The orange "Sample Spectrum" curve digitised from a 300-dpi
      render of the SI page agrees with :func:`long_rod_sample_spectrum` to 0.003
      (mean offset 0.0025, SD 0.0035 over 560-900 nm); its peak (1059 nm),
      transverse shoulder and noise match.
    * Population: the 2-D density histogram of the 7564 measured particles on 1 nm
      bins (:func:`~aunr_sma.analysis.overlap.tem_population_matrix`, identical to the
      stored ``true_pop_matrix``), transposed to diameters x lengths.
    * Simulation: the mixture spectrum of that population over the whole simulated
      range (401-1699 nm, :func:`~aunr_sma.core.kernels.calculate_spectrum`),
      min-subtracted and max-normalised like the sample spectrum, shown on the sample's
      401-1299 nm. Its minimum (0.014 of the peak) lies at 1699 nm, outside the plot,
      so the plotted curve stays near 0.03 at 700-750 nm as published.

    Fit to the digitised published blue curve (where it is not hidden under the orange
    one; digitiser offset of +0.0025 removed): mean residual -0.0007, -0.0018 and
    -0.0004 over 405-500, 540-600 and 640-760 nm, +0.004 on the steep rising edge
    (850-1040 nm). Alternatives fit worse: dividing by the maximum only (v0 ``sim``
    without baseline) leaves -0.013 to -0.015 in all three flat regions; v0 ``sim``
    with ``simulation_baseline=True`` subtracts the 401-1299 nm minimum (0.040) and
    would touch 0 at about 740 nm; a correlated normal with the TEM moments, the
    fitted population and the uncorrelated "projected" normal miss the rising edge by
    -0.06, -0.10 and -0.16.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    profiles : numpy.ndarray, optional
        Single-particle profiles (loaded on first use when omitted).

    Returns
    -------
    SpectrumComparison
        Both curves on 401-1299 nm.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.si_extra import si_s4_tem_recreation

        s4 = si_s4_tem_recreation()
        print(s4.wavelengths[[0, -1]])  # [ 401. 1299.]
    """
    root = data_dir(data_root)
    result = legacy.load(root / LONG_ROD_040424)
    tem = result.tem_sizes()
    # tem_population_matrix is length x diameter (v0's true_pop_matrix); the profiles
    # are indexed diameter x length.
    population = tem_population_matrix(tem.lengths, tem.diameters).T
    profiles = load_profiles() if profiles is None else profiles
    spectrum = calculate_spectrum(profiles, population, np.zeros(len(SIMULATION_WAVELENGTHS)))
    # Min-max normalised over 401-1699 nm (the reading that fits the published curve).
    spectrum = spectrum - min(spectrum)
    spectrum = spectrum / max(spectrum)
    wavelengths, sample = long_rod_sample_spectrum(root)
    # Both grids start at 401 nm in 1 nm steps: keep the sample's 401-1299 nm.
    simulated = spectrum[: len(wavelengths)]
    return SpectrumComparison(result.name, wavelengths, sample, simulated, population)


#: SI S7 spectra: the post-clean spectra of the validation and Nimbus runs (dataset root).
S7_SPECTRA_CSV: Path = Path("Nimbus_070721_post_clean_use.csv")

#: SI S7 sample (row of :data:`S7_SPECTRA_CSV`), identified from the published curve.
S7_SAMPLE: str = "H2_nimbus_052621"

#: SI S7 growth-solution spectrum: well H12 of the 07/07/2021 plate (row of
#: :data:`S7_SPECTRA_CSV`; ``Nimbus_070721.csv`` holds the same values as ``H12_Pre_Clean``).
S7_GROWTH_SOLUTION: str = "H12_0707"

#: SI S7 TEM sizes of the sample (dataset root).
S7_TEM_FILE: Path = Path("TEM_Results") / "H2_nimbus_052621.mat"

# Savitzky-Golay window and order of the lab-spectrometer spectra (SI text; the stored
# results of the same 05/26/2021 run, e.g. C4_nimbus_052621, used (101, 3)).
_S7_SMOOTHING: tuple[int, int] = (101, 3)
# The growth solution has no sharp features, and its raw spectrum is dominated by detector
# noise above about 900 nm: a wide window removes the noise (lighter smoothing leaves bumps
# near 850 and 1200 nm).
_S7_GROWTH_SMOOTHING: tuple[int, int] = (251, 1)

# v0 fit_spheres_distributions (L3370-3479): seeds (create_x0s('fit_spheres_temp'), L4912)
# and bounds of the sphere population (mean diameter, SD diameter, mean AR, SD AR,
# correlation).
_SPHERE_SEEDS: tuple[tuple[float, ...], ...] = ((20, 2, 1.2, 0.2, 0.4), (40, 4, 1.2, 0.2, 0.4))
_SPHERE_BOUNDS: tuple[tuple[float, ...], tuple[float, ...]] = (
    (12, 0.5, 1, 0.1, 0.2),
    (95, 25, 1.6, 0.3, 0.8),
)
# Starting amounts: (spheres, growth solution) in the a priori case, growth solution in the
# TEM-informed case.
_AMOUNT_SEEDS: tuple[tuple[float, float], ...] = ((0.5, 0.1), (0.2, 0.3), (0.8, 0.05))
_GROWTH_SEEDS: tuple[float, ...] = (0.1, 0.3)
_A_PRIORI_LABEL = "2. A priori (all free)"

# Particles of the TEM sphere class with an aspect ratio at or above this (the AR 1.5 and 1.6
# sphere simulations, mostly empty) are counted as rods in SI S7.
_S7_ROD_LIKE_AR = 1.45

# Parameter names in the per-start tables: the rods (the paper's len_dia_correlation model)
# and the sphere population.
_ROD_PARAMETERS: tuple[str, ...] = ("L", "sL", "D", "sD", "rho")
_SPHERE_PARAMETERS: tuple[str, ...] = (
    "sphere D",
    "sphere sD",
    "sphere AR",
    "sphere sAR",
    "sphere rho",
)
# Parameters of the a priori case after the rods'.
_A_PRIORI_PARAMETERS: tuple[str, ...] = (*_SPHERE_PARAMETERS, "f_s", "f_gs")


def valid_sphere_cells(sphere_profiles: np.ndarray, n_points: int) -> np.ndarray:
    """Mark the sphere simulations whose spectrum is physically plausible (KI-098).

    ``sphere_profiles_091321.joblib`` holds empty cells and cells with negative
    absorption. Over the first ``n_points`` wavelengths (from 401 nm) a cell is valid
    when its maximum is positive, its minimum is not below -0.1 % of the maximum, the
    maximum lies at 500-700 nm and the value at 401 nm is 15-80 % of the maximum. Over
    401-1300 nm, 513 of the 637 cells are valid.

    Parameters
    ----------
    sphere_profiles : numpy.ndarray
        ``(aspect ratios, diameters, wavelengths)`` profiles on the simulation grid from
        401 nm (:func:`aunr_sma.io.profiles.load_sphere_profiles`).
    n_points : int
        Number of wavelengths checked.

    Returns
    -------
    numpy.ndarray
        Boolean ``(aspect ratios, diameters)`` mask, True for valid cells.

    Examples
    --------
    .. code-block:: python

        valid = valid_sphere_cells(load_sphere_profiles(), 900)
        print(valid.sum())  # 513
    """
    window = sphere_profiles[:, :, :n_points]
    peak = window.max(axis=2)
    peak_wavelength = SIMULATION_WAVELENGTHS[window.argmax(axis=2)]
    first = window[:, :, 0]
    return (
        (peak > 0)
        & (window.min(axis=2) >= -1e-3 * peak)
        & (peak_wavelength >= 500)
        & (peak_wavelength <= 700)
        & (first >= 0.15 * peak)
        & (first <= 0.80 * peak)
    )


def usable_sphere_profiles(
    sphere_profiles: np.ndarray, n_points: int
) -> tuple[np.ndarray, np.ndarray]:
    """Sphere profiles for SI S7: isolated invalid cells filled, the other invalid cells zero.

    An invalid cell (:func:`valid_sphere_cells`) whose two neighbours at the same aspect
    ratio (diameter -1 and +1 nm) are both valid is a single failed simulation inside a
    valid region. It is filled with the mean of its neighbours, each scaled to the cell's
    volume ((D / D_neighbour)^3; absorption scales with volume for particles much smaller
    than the wavelength). The remaining invalid cells, mostly the contiguous run at small
    diameters, are set to zero and their particles are discarded (KI-098).

    Parameters
    ----------
    sphere_profiles : numpy.ndarray
        ``(aspect ratios, diameters, wavelengths)`` sphere profiles.
    n_points : int
        Number of wavelengths (from 401 nm) used by the validity check.

    Returns
    -------
    profiles : numpy.ndarray
        Profiles with the isolated invalid cells filled and the other invalid cells zero.
    usable : numpy.ndarray
        Boolean ``(aspect ratios, diameters)`` mask of the valid and filled cells.

    Examples
    --------
    .. code-block:: python

        profiles, usable = usable_sphere_profiles(load_sphere_profiles(), 900)
        print(usable.sum())  # 531: 513 valid + 18 filled
    """
    valid = valid_sphere_cells(sphere_profiles, n_points)
    isolated = np.zeros_like(valid)
    isolated[:, 1:-1] = ~valid[:, 1:-1] & valid[:, :-2] & valid[:, 2:]
    profiles = sphere_profiles.copy()
    for row, column in zip(*np.nonzero(isolated), strict=True):
        diameter = SPHERE_DIAMETERS[column]
        profiles[row, column] = 0.5 * sum(
            sphere_profiles[row, column + step] * (diameter / (diameter + step)) ** 3
            for step in (-1, 1)
        )
    usable = valid | isolated
    return profiles * usable[:, :, None], usable


@dataclass(frozen=True)
class TEMSpheres:
    """TEM-measured spheres of a sample on the sphere simulations, and the rods beside them.

    Parameters
    ----------
    rods : TEMSizes
        The particles :func:`aunr_sma.io.tem.particles_from_mat` keeps as rods.
    lengths, aspect_ratios : numpy.ndarray
        Long axis (nm) and long / short axis of every particle of the other class.
    used : numpy.ndarray
        Boolean, True for the spheres on a usable simulated cell.
    as_rods : numpy.ndarray
        Boolean, True for the particles of this class with an aspect ratio of 1.45 or more
        (the AR 1.5 sphere simulations and above, mostly empty), which are counted as rods.
    too_small, on_invalid_cells : int
        Spheres discarded: long axis below 9.5 nm (the grid starts at 10 nm), and spheres
        whose cell is not usable (:func:`usable_sphere_profiles`).
    spectrum : numpy.ndarray
        Sum of the simulated spectra of the used spheres on the first ``n_points``
        wavelengths, divided by its maximum.
    amount : float
        Peak of that sum relative to the peak of the counted rods' sum over the whole
        simulated range: the sphere amount on the scale of the composite model, where the
        rods peak at 1.

    Examples
    --------
    .. code-block:: python

        tem = si_s7_cases().tem
        print(tem.used.sum(), f"{tem.amount:.3f}")  # 1398 0.509
    """

    rods: TEMSizes
    lengths: np.ndarray
    aspect_ratios: np.ndarray
    used: np.ndarray
    as_rods: np.ndarray
    too_small: int
    on_invalid_cells: int
    spectrum: np.ndarray
    amount: float


def tem_spheres(
    tem_results: Mapping[str, Any],
    profiles: np.ndarray,
    sphere_profiles: np.ndarray,
    n_points: int,
) -> TEMSpheres:
    """Place the TEM-measured spheres on the sphere simulations and weigh them against the rods.

    Each sphere goes to the simulated cell of its long axis (the simulations' diameter is
    the long axis, KI-098) and its aspect ratio (long / short), on the 1 nm and 0.1 grids.
    Particles of this class with an aspect ratio of 1.45 or more fall on the AR 1.5 and 1.6
    sphere simulations, which are mostly empty; they are counted as rods. Spheres below the
    10 nm grid or on a cell that is not usable (:func:`usable_sphere_profiles`) are
    discarded. The used spheres' simulated spectra are summed, as are the counted rods'
    (1 nm bins on the rod profiles), and the ratio of the two peaks is the sphere amount
    implied by TEM.

    Parameters
    ----------
    tem_results : mapping
        A loaded ``.mat`` TEM result with a ``lengths`` table (length, width, aspect
        ratio, class).
    profiles : numpy.ndarray
        Rod profiles ``(46, 491, n)`` (:func:`aunr_sma.io.profiles.load_profiles`).
    sphere_profiles : numpy.ndarray
        Sphere profiles ``(7, 91, n)``.
    n_points : int
        Number of wavelengths (from 401 nm) of the sphere spectrum and of the validity check.

    Returns
    -------
    TEMSpheres

    Examples
    --------
    .. code-block:: python

        from scipy.io import loadmat

        tem = tem_spheres(
            loadmat(data_dir() / S7_TEM_FILE), load_profiles(), load_sphere_profiles(), 900
        )
    """
    table = np.asarray(tem_results["lengths"], dtype=float)
    rods = particles_from_mat(tem_results)
    # The spheres are the class particles_from_mat does not keep: it keeps class 2, or
    # class 1 when class 2 averages an aspect ratio below 1.5.
    class_2 = table[:, 3] == ROD_CLASS
    sphere_class = ROD_CLASS if np.mean(table[class_2, 2]) < CLASS_SWITCH_AR else 1
    spheres = table[table[:, 3] == sphere_class]
    lengths, aspect_ratios = spheres[:, 0], spheres[:, 0] / spheres[:, 1]

    # Elongated particles of the sphere class are counted as rods.
    as_rods = aspect_ratios >= _S7_ROD_LIKE_AR
    # Simulated cell of each sphere: AR 1.0-1.4 in steps of 0.1, long axis 10-100 nm.
    too_small = ~as_rods & (lengths < 9.5)
    on_grid = ~as_rods & ~too_small & (lengths < 100.5) & (aspect_ratios >= 0.95)
    rows = np.clip(
        np.round((aspect_ratios - 1) / 0.1).astype(int), 0, len(SPHERE_ASPECT_RATIOS) - 1
    )
    columns = np.clip(np.round(lengths).astype(int) - 10, 0, len(SPHERE_DIAMETERS) - 1)
    usable_profiles, usable = usable_sphere_profiles(sphere_profiles, n_points)
    used = on_grid & usable[rows, columns]

    counts = np.zeros(sphere_profiles.shape[:2])
    np.add.at(counts, (rows[used], columns[used]), 1)
    sphere_sum = np.tensordot(counts, usable_profiles, axes=([0, 1], [0, 1]))[:n_points]
    # Counted rods on 1 nm bins (diameters x lengths), as the rod profiles are indexed.
    rod_counts, _, _ = np.histogram2d(
        np.concatenate([rods.diameters, lengths[as_rods] / aspect_ratios[as_rods]]),
        np.concatenate([rods.lengths, lengths[as_rods]]),
        bins=(np.arange(4.5, 51.5), np.arange(9.5, 501.5)),
    )
    rod_sum = np.tensordot(rod_counts, profiles, axes=([0, 1], [0, 1]))
    # Rods are normalised over the whole simulated range in the model (model_spectrum),
    # the sphere shape over the plotted range.
    return TEMSpheres(
        rods=rods,
        lengths=lengths,
        aspect_ratios=aspect_ratios,
        used=used,
        as_rods=as_rods,
        too_small=int(too_small.sum()),
        on_invalid_cells=int((on_grid & ~used).sum()),
        spectrum=sphere_sum / sphere_sum.max(),
        amount=float(sphere_sum.max() / rod_sum.max()),
    )


def fit_from_starts(
    model: Callable[..., np.ndarray],
    wavelengths: np.ndarray,
    sample: np.ndarray,
    starts: Sequence[tuple[str, Sequence[float]]],
    bounds: tuple[Sequence[float], Sequence[float]],
    names: Sequence[str],
) -> pd.DataFrame:
    """Fit a model from several start points and apply the paper's rejection rule.

    Each start is fitted with ``curve_fit`` with the paper's uniform sigma of 0.01 and
    v0's sphere-method maxfev of 80000. A start is rejected as in the paper
    (:func:`aunr_sma.core.multistart.hit_bound`) when one of the first four parameters
    (the rods' L, sL, D and sD) rounded to 2 decimals equals a bound, when the reduced
    chi-square exceeds 200, or when ``curve_fit`` gives up (maxfev). The correlation and
    any further parameters are not checked; ``at_bounds`` lists every parameter within
    1e-3 of a bound.

    Parameters
    ----------
    model : callable
        ``model(wavelengths, *parameters)``, as for :func:`scipy.optimize.curve_fit`.
    wavelengths, sample : numpy.ndarray
        Data to fit.
    starts : sequence of (str, sequence of float)
        Labelled start points.
    bounds : tuple of two sequences
        Lower and upper bounds; the first four belong to the rods' L, sL, D and sD.
    names : sequence of str
        Parameter names (table columns).

    Returns
    -------
    pandas.DataFrame
        One row per start (index = label): the fitted parameters, ``reduced_chi2``,
        ``rms`` (of the residual), ``rejected`` and ``at_bounds`` (comma-separated
        names). A start that stopped at maxfev is rejected and has NaN values.

    Examples
    --------
    .. code-block:: python

        table = fit_from_starts(model, wavelengths, sample, [("x0 1", x0)], bounds, names)
        best = table.loc[~table["rejected"], "reduced_chi2"].idxmin()
    """
    sigma = np.full(len(sample), 0.01)
    lower, upper = bounds
    rows = []
    for label, start in starts:
        try:
            fitted, _ = curve_fit(
                model, wavelengths, sample, p0=start, sigma=sigma, bounds=bounds, maxfev=80000
            )
        except RuntimeError:  # maxfev reached: v0's 'runtime error', a rejected start
            rows.append({"start": label, "rejected": True})
            continue
        residual = model(wavelengths, *fitted) - sample
        reduced_chi2 = float(np.sum(residual**2 / sigma**2) / (len(sample) - len(fitted)))
        # The paper's rule: NumPy rounding (np.float64); the correlation is not checked.
        hit = any(round(fitted[i], 2) in (lower[i], upper[i]) for i in range(4))
        at_bounds = [
            name
            for name, value, low, high in zip(names, fitted, lower, upper, strict=True)
            if min(value - low, high - value) < 1e-3
        ]
        rows.append(
            {
                "start": label,
                **dict(zip(names, fitted, strict=True)),
                "reduced_chi2": reduced_chi2,
                "rms": float(np.sqrt(np.mean(residual**2))),
                "rejected": hit or reduced_chi2 > CHI2_REJECT,
                "at_bounds": ", ".join(at_bounds),
            }
        )
    columns = ["start", *names, "reduced_chi2", "rms", "rejected", "at_bounds"]
    return pd.DataFrame(rows, columns=columns).set_index("start")


@dataclass(frozen=True)
class CompositeFit:
    """A sample fitted with rods, spheres and growth solution (one SI S7 case).

    All curves are on the plotted scale of v0's ``fit_jakob_sphere_method``: ``rods``
    peaks at 1 over the whole simulated range, ``spheres`` and ``growth_solution`` are
    their shapes (peak 1) times their amounts, and ``prediction`` is the sum of the three
    divided by its maximum.

    Parameters
    ----------
    label : str
        Short model type, e.g. ``'1. Rods only'``.
    wavelengths : numpy.ndarray
        Wavelengths (nm), 401-1300 nm.
    sample : numpy.ndarray
        Smoothed, min-subtracted and max-normalised sample spectrum.
    prediction : numpy.ndarray
        ``(rods + spheres + growth_solution) / max(...)``.
    rods : numpy.ndarray
        Spectrum of the fitted rod population, divided by its maximum over 401-1699 nm.
    spheres, growth_solution : numpy.ndarray or None
        Scaled component spectra (None when the case has no such component).
    sphere_fraction, growth_solution_fraction : float
        Amounts (v0 ``sphere_ratio`` and ``h12_ratio``; 0 without the component).
    parameters : dict
        Best values of the fitted parameters by name: the rods' ``L``, ``sL``, ``D``,
        ``sD`` and ``rho``, then the case's own (``sphere D``, ``sphere sD``,
        ``sphere AR``, ``sphere sAR``, ``sphere rho``, ``f_s``, ``f_gs``).
    best_start : str
        Label of the accepted start with the lowest reduced chi-square (the first one
        on ties).
    starts : pandas.DataFrame
        Every start (:func:`fit_from_starts`).
    population : numpy.ndarray
        Fitted rod population (diameters 5-50 nm x lengths 10-500 nm).
    size_statistics : tuple of float
        Population-weighted mean and SD of length, diameter and aspect ratio.
    truth : tuple of float
        TEM statistics of the rods (:func:`aunr_sma.io.tem.truth_statistics`).
    overlap : OverlapResult
        The paper's overlap of ``population`` with ``truth``.

    Examples
    --------
    .. code-block:: python

        s7 = si_s7_recreation()
        print(s7.parameters["L"], s7.overlap.overlap)
    """

    label: str
    wavelengths: np.ndarray
    sample: np.ndarray
    prediction: np.ndarray
    rods: np.ndarray
    spheres: np.ndarray | None
    growth_solution: np.ndarray | None
    sphere_fraction: float
    growth_solution_fraction: float
    parameters: dict[str, float]
    best_start: str
    starts: pd.DataFrame
    population: np.ndarray
    size_statistics: tuple[float, ...]
    truth: tuple[float, ...]
    overlap: OverlapResult


def _rod_population(parameters: Sequence[float]) -> np.ndarray:
    """Correlated normal (length, diameter) population on the default grids (v0 L3074-3098)."""
    mean_len, std_len, mean_dia, std_dia, correlation = parameters
    cov = correlation * std_len * std_dia
    return bivariate_gaussian_len_dia(
        default_lengths(),
        default_diameters(),
        [mean_dia, mean_len],
        [[std_dia**2, cov], [cov, std_len**2]],
    )


def _sphere_spectrum(
    sizes: Sequence[float], sphere_profiles: np.ndarray, n_points: int
) -> np.ndarray:
    """Max-normalised sphere spectrum on the first ``n_points`` simulated wavelengths.

    v0 ``fit_jakob_sphere_method`` L3057-3071 without the ``sphere_ratio`` factor.
    """
    mean_dia, std_dia, mean_ar, std_ar, correlation = sizes
    cov = correlation * std_dia * std_ar
    # v0 passes the AR grid as "lengths": the pdf is diameters x aspect ratios.
    population = bivariate_gaussian_len_dia(
        SPHERE_ASPECT_RATIOS,
        SPHERE_DIAMETERS,
        [mean_dia, mean_ar],
        [[std_dia**2, cov], [cov, std_ar**2]],
    )
    spectrum = model_spectrum(population, sphere_profiles, [0, n_points])
    return spectrum / max(spectrum)


def _combine(
    rods: np.ndarray, spheres: np.ndarray | None, growth_solution: np.ndarray | None
) -> np.ndarray:
    """v0 composite (L3102-3104): rods plus the scaled components, divided by the maximum."""
    total = rods
    for component in (spheres, growth_solution):
        if component is not None:
            total = total + component
    return total / max(total)


def _population_statistics(population: np.ndarray) -> tuple[float, ...]:
    """Population-weighted mean and SD of length, diameter and aspect ratio."""
    lengths, diameters = np.meshgrid(default_lengths(), default_diameters())
    weights = population / population.sum()
    statistics = []
    for grid in (lengths, diameters, lengths / diameters):
        mean = float((weights * grid).sum())
        statistics += [mean, float(np.sqrt((weights * (grid - mean) ** 2).sum()))]
    return tuple(statistics)


def _s7_spectrum(absorbance: np.ndarray, smoothing: tuple[int, int] = _S7_SMOOTHING) -> np.ndarray:
    """Min-subtract, max-normalise and smooth a lab spectrum (v0 load + smooth_spectrum)."""
    absorbance = absorbance - min(absorbance)
    return smooth_spectrum(absorbance / max(absorbance), smoothing)[0]


#: Model components of one case for given parameters: rods, scaled spheres (or None) and
#: scaled growth solution (or None).
_Components = Callable[[Sequence[float]], tuple[np.ndarray, np.ndarray | None, np.ndarray | None]]


@dataclass(frozen=True)
class S7Cases:
    """SI S7: one sample fitted three ways, with the TEM data that inform the third.

    Each case is fitted on first access and then kept. All three use the paper's rod
    model (``len_dia_correlation``: its nine start points from the sample's peak, its
    bounds and its bound-hit rule; :func:`fit_from_starts`) and v0's composite
    ``(rods + spheres + growth solution) / max``:

    * :attr:`rods_only`: rods alone (9 starts, a few seconds).
    * :attr:`a_priori`: rods, a normal sphere population (mean and SD of diameter and AR,
      correlation; v0's bounds) on the usable sphere cells, and both amounts, all fitted
      (9 x 2 x 3 = 54 starts, about 8 minutes; :meth:`evaluate_a_priori` evaluates the
      same model at given parameters without fitting).
    * :attr:`tem_informed`: the sphere shape and amount from the TEM spheres
      (:func:`tem_spheres`), fixed; rods and the growth-solution amount fitted
      (9 x 2 = 18 starts, about 20 seconds). This is the v1 SI S7 panel.

    Parameters
    ----------
    wavelengths : numpy.ndarray
        401-1300 nm.
    sample, growth_solution : numpy.ndarray
        Smoothed sample and min-max normalised growth-solution spectra.
    profiles, sphere_profiles : numpy.ndarray
        Rod and sphere profiles.
    start_points : tuple of list
        The paper's nine rod start points for the sample's peak.
    tem : TEMSpheres
        The sample's TEM spheres and rods.
    truth : tuple of float
        TEM statistics of the rods (the overlap's reference).

    Examples
    --------
    .. code-block:: python

        s7 = si_s7_cases()
        print(s7.tem_informed.parameters["L"])
    """

    wavelengths: np.ndarray
    sample: np.ndarray
    growth_solution: np.ndarray
    profiles: np.ndarray
    sphere_profiles: np.ndarray
    start_points: tuple[list[float], ...]
    tem: TEMSpheres
    truth: tuple[float, ...]

    def _rods(self, parameters: Sequence[float]) -> np.ndarray:
        """Rod spectrum on the plotted range, max = 1 over the whole simulated range."""
        population = _rod_population(parameters)
        return model_spectrum(population, self.profiles, [0, len(self.wavelengths)])

    def _fit(
        self,
        label: str,
        components: _Components,
        starts: Sequence[tuple[str, Sequence[float]]],
        extra_bounds: tuple[Sequence[float], Sequence[float]],
        extra_names: Sequence[str],
    ) -> CompositeFit:
        """Fit one case from its starts and collect the best accepted fit."""
        names = [*_ROD_PARAMETERS, *extra_names]
        lower, upper = create_bounds("len_dia_correlation")
        bounds = ([*lower, *extra_bounds[0]], [*upper, *extra_bounds[1]])

        def model(_: np.ndarray, *parameters: float) -> np.ndarray:
            return _combine(*components(parameters))

        table = fit_from_starts(model, self.wavelengths, self.sample, starts, bounds, names)
        # idxmin returns the first label on ties, as the paper's best-start rule.
        best = table.loc[~table["rejected"], "reduced_chi2"].idxmin()
        parameters = table.loc[best, names].to_numpy(dtype=float)
        return self._evaluate(label, components, names, parameters, table, str(best))

    def _evaluate(
        self,
        label: str,
        components: _Components,
        names: Sequence[str],
        parameters: np.ndarray,
        starts: pd.DataFrame,
        best_start: str,
    ) -> CompositeFit:
        """Collect one case at given parameters."""
        rods, spheres, growth_solution = components(parameters)
        population = _rod_population(parameters[:5])
        return CompositeFit(
            label=label,
            wavelengths=self.wavelengths,
            sample=self.sample,
            prediction=_combine(rods, spheres, growth_solution),
            rods=rods,
            spheres=spheres,
            growth_solution=growth_solution,
            # Both shapes peak at 1, so each scaled curve peaks at its amount.
            sphere_fraction=0.0 if spheres is None else float(max(spheres)),
            growth_solution_fraction=0.0
            if growth_solution is None
            else float(max(growth_solution)),
            parameters={name: float(value) for name, value in zip(names, parameters, strict=True)},
            best_start=best_start,
            starts=starts,
            population=population,
            size_statistics=_population_statistics(population),
            truth=self.truth,
            overlap=overlap_with_projected_normal(population, self.truth),
        )

    @cached_property
    def rods_only(self) -> CompositeFit:
        """Case 1: rods alone, fitted to the whole spectrum (9 starts)."""
        starts = [(f"x0 {i}", x0) for i, x0 in enumerate(self.start_points, start=1)]
        return self._fit(
            "1. Rods only", lambda p: (self._rods(p[:5]), None, None), starts, ((), ()), ()
        )

    @cached_property
    def _valid_sphere_profiles(self) -> np.ndarray:
        """Sphere profiles with isolated invalid cells filled and the others zero (KI-098)."""
        return usable_sphere_profiles(self.sphere_profiles, len(self.wavelengths))[0]

    def _a_priori_components(self, p: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Case 2 components: rods, sphere population on the valid cells, growth solution."""
        spheres = _sphere_spectrum(p[5:10], self._valid_sphere_profiles, len(self.wavelengths))
        return self._rods(p[:5]), p[10] * spheres, p[11] * self.growth_solution

    @cached_property
    def a_priori(self) -> CompositeFit:
        """Case 2: rods, sphere sizes and both amounts all fitted (54 starts, ~8 min)."""
        starts = [
            (f"x0 {i}, sph {j}, f ({f_s}, {f_gs})", [*x0, *seed, f_s, f_gs])
            for i, x0 in enumerate(self.start_points, start=1)
            for j, seed in enumerate(_SPHERE_SEEDS, start=1)
            for f_s, f_gs in _AMOUNT_SEEDS
        ]
        bounds = ([*_SPHERE_BOUNDS[0], 0, 0], [*_SPHERE_BOUNDS[1], 1, 1])
        return self._fit(
            _A_PRIORI_LABEL, self._a_priori_components, starts, bounds, _A_PRIORI_PARAMETERS
        )

    def evaluate_a_priori(self, parameters: Sequence[float]) -> CompositeFit:
        """Case 2 at given parameters, without fitting.

        One model evaluation instead of the 54-start sweep of :attr:`a_priori` (about 8
        minutes), e.g. to check a known best fit in seconds.

        Parameters
        ----------
        parameters : sequence of float
            The rods' L, sL, D, sD and rho, the sphere population (mean and SD of
            diameter and AR, correlation), ``f_s`` and ``f_gs``: the order of
            ``a_priori.parameters``.

        Returns
        -------
        CompositeFit
            With an empty ``starts`` table and ``best_start`` ''.

        Examples
        --------
        .. code-block:: python

            case = si_s7_cases().evaluate_a_priori(best_parameters)
            print(np.sqrt(np.mean((case.prediction - case.sample) ** 2)))
        """
        names = [*_ROD_PARAMETERS, *_A_PRIORI_PARAMETERS]
        values = np.asarray(parameters, dtype=float)
        return self._evaluate(
            _A_PRIORI_LABEL, self._a_priori_components, names, values, pd.DataFrame(), ""
        )

    @cached_property
    def tem_informed(self) -> CompositeFit:
        """Case 3: TEM sphere shape and amount fixed; rods and growth fitted (18 starts)."""
        spheres = self.tem.amount * self.tem.spectrum

        def components(p: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return self._rods(p[:5]), spheres, p[5] * self.growth_solution

        starts = [
            (f"x0 {i}, f_gs {f_gs}", [*x0, f_gs])
            for i, x0 in enumerate(self.start_points, start=1)
            for f_gs in _GROWTH_SEEDS
        ]
        label = f"3. TEM spheres ({self.tem.amount:.3f})"
        return self._fit(label, components, starts, ([0], [1]), ["f_gs"])


def si_s7_cases(
    data_root: str | os.PathLike[str] | None = None,
    profiles: np.ndarray | None = None,
    sphere_profiles: np.ndarray | None = None,
) -> S7Cases:
    """SI S7 (rebuilt): a sample with spheres and growth solution, fitted three ways.

    The published figure was made with a pre-release fitting procedure that was never
    version-controlled. v1 rebuilds it as three fits that show why a sample
    with spheres and unreacted growth solution defeats a full-spectrum fit, and draws the
    third, TEM-informed one as the panel (:class:`S7Cases`). Inputs, identified from the
    published panel:

    * **Sample: H2_nimbus_052621** (05/26/2021 Nimbus run, row of
      ``Nimbus_070721_post_clean_use.csv``). Of all 52 rows of that file, its spectrum
      is the only one that matches the digitised published "Sample" curve: RMS 0.006
      (largest deviation 0.02) over 400-1300 nm; the runner-up, H2_Post_Clean, is at
      0.055. Smoothing as for the lab spectra (Savitzky-Golay 101, 3); the curve is
      insensitive to it (RMS 0.006 for windows 5-101). Peak 784 nm, so the paper's
      start points use the aspect-ratio guess (784 - 420) / 95 = 3.83.
    * **Growth solution: H12_0707**, the H12 well of the 07/07/2021 validation plate
      (same values as ``H12_Pre_Clean`` in ``Nimbus_070721.csv``), smoothed with
      Savitzky-Golay (251, 1), cut to 401-1300 nm and min-max normalised (v0
      L3048-3050). Its raw spectrum is dominated by detector noise above about 900 nm
      and it has no sharp features, so a wide window fits; scaled to the published
      purple curve its shape agrees to RMS 0.0011. The 05/26/2021 run's own H12 is not
      in the dataset.
    * **TEM:** ``TEM_Results/H2_nimbus_052621.mat``: 2358 rods (class 2; length
      33.0 +- 8.7 nm, diameter 9.6 +- 2.5 nm, the overlap's reference) and 2848
      near-spherical particles (class 1). The 179 with an aspect ratio of 1.45 or more are
      counted as rods, and 1398 lie on usable simulated cells (:func:`tem_spheres`); they
      imply a sphere amount of 0.509.
    * **Spheres:** ``sphere_profiles_091321.joblib``, isolated invalid cells filled from
      their neighbors and the other invalid cells discarded
      (:func:`usable_sphere_profiles`, KI-098).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    profiles : numpy.ndarray, optional
        Rod profiles (loaded on first use when omitted).
    sphere_profiles : numpy.ndarray, optional
        Sphere profiles (loaded on first use when omitted).

    Returns
    -------
    S7Cases
        Inputs loaded; each case is fitted when first accessed.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.si_extra import si_s7_cases

        s7 = si_s7_cases()
        for case in (s7.rods_only, s7.tem_informed):
            print(case.label, f"{case.overlap.overlap:.4f}")
    """
    root = data_dir(data_root)
    profiles = load_profiles() if profiles is None else profiles
    sphere_profiles = load_sphere_profiles() if sphere_profiles is None else sphere_profiles
    table = pd.read_csv(root / S7_SPECTRA_CSV).set_index("Name")
    # Columns 'a400' .. 'a1300' (nm).
    all_wavelengths = np.array([float(column[1:]) for column in table.columns])
    keep = all_wavelengths >= SIMULATION_WAVELENGTHS[0]
    wavelengths = all_wavelengths[keep].astype(SIMULATION_WAVELENGTHS.dtype)
    sample = _s7_spectrum(table.loc[S7_SAMPLE].to_numpy(dtype=float))[keep]
    growth_solution = _s7_spectrum(
        table.loc[S7_GROWTH_SOLUTION].to_numpy(dtype=float), _S7_GROWTH_SMOOTHING
    )[keep]
    # v0 renormalised self.h12 after cutting it to the fit range (L3049-3050).
    growth_solution = growth_solution - min(growth_solution)
    growth_solution = growth_solution / max(growth_solution)
    tem = tem_spheres(loadmat(root / S7_TEM_FILE), profiles, sphere_profiles, len(wavelengths))
    return S7Cases(
        wavelengths=wavelengths,
        sample=sample,
        growth_solution=growth_solution,
        profiles=profiles,
        sphere_profiles=sphere_profiles,
        # The paper's start points from the aspect-ratio guess of the longitudinal peak.
        start_points=create_x0s("len_dia_correlation", guess_ar(wavelengths, sample).ar_prediction),
        tem=tem,
        truth=tuple(truth_statistics(tem.rods)),
    )


def si_s7_recreation(
    data_root: str | os.PathLike[str] | None = None,
    profiles: np.ndarray | None = None,
    sphere_profiles: np.ndarray | None = None,
) -> CompositeFit:
    """SI S7 panel (rebuilt): the TEM-informed case of :func:`si_s7_cases`.

    The sphere shape and amount (0.509) come from the TEM-measured spheres; the rods
    (the paper's model and start points) and the growth-solution amount are fitted. All
    18 starts agree: rods 28.2 +- 3.0 x 7.4 +- 0.7 nm (TEM 33.0 +- 8.7 x 9.6 +- 2.5),
    growth solution 0.300, fit RMS 0.018, overlap 0.19.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    profiles : numpy.ndarray, optional
        Rod profiles (loaded on first use when omitted).
    sphere_profiles : numpy.ndarray, optional
        Sphere profiles (loaded on first use when omitted).

    Returns
    -------
    CompositeFit
        Curves on 401-1300 nm.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.si_extra import si_s7_recreation

        s7 = si_s7_recreation()
        print(f"{s7.sphere_fraction:.3f} {s7.growth_solution_fraction:.3f}")
    """
    return si_s7_cases(data_root, profiles, sphere_profiles).tem_informed


#: SI S8 spectra shipped in ``aunr_sma/resources`` (provenance in the file's header).
S8_SPECTRA_CSV: str = "si_s8_tip_geometry.csv"


@dataclass(frozen=True)
class TipGeometrySpectra:
    """Simulated spectra of one rod with two tip geometries (SI S8).

    Parameters
    ----------
    wavelengths : numpy.ndarray
        Wavelengths (nm), ascending; the simulations' own (uneven) grid.
    spherical_tips : numpy.ndarray
        Orientation-averaged absorption cross-section (m^2), hemispherically capped rod.
    flat_tips : numpy.ndarray
        The same for the flat-tipped rod.
    diameter_nm : float
        Rod diameter.
    length_nm : float
        Rod length.

    Examples
    --------
    .. code-block:: python

        s8 = si_s8_tip_geometry()
        plt.plot(s8.wavelengths, s8.flat_tips)
    """

    wavelengths: np.ndarray
    spherical_tips: np.ndarray
    flat_tips: np.ndarray
    diameter_nm: float
    length_nm: float


def si_s8_tip_geometry() -> TipGeometrySpectra:
    """Return the two simulated spectra of SI S8 (rods of identical size, two tip shapes).

    **No v0 code made this figure.** The spectra are our SCUFF-EM simulations of
    a 24 x 56.988 nm gold rod (aspect ratio 2.375) with hemispherical ("wireSphEnds")
    and flat ("wire") tips, identified among the simulated rods by matching the published
    panel. They ship with the package as ``aunr_sma/resources/si_s8_tip_geometry.csv``.
    The simulations' angular frequencies are converted with wavelength = 2 pi c / omega.

    Returns
    -------
    TipGeometrySpectra
        Both spectra on the simulations' 129 wavelengths (about 300-1850 nm).

    Examples
    --------
    .. code-block:: python

        s8 = si_s8_tip_geometry()
        print(s8.wavelengths[s8.flat_tips.argmax()])  # about 705 nm
    """
    with files("aunr_sma").joinpath("resources", S8_SPECTRA_CSV).open() as handle:
        table = pd.read_csv(handle, comment="#")
    wavelengths = 2 * np.pi * speed_of_light / table["omega_rad_per_s"].to_numpy() * 1e9
    # Frequencies ascend, so wavelengths descend: reverse everything to ascending wavelength.
    order = np.argsort(wavelengths)
    return TipGeometrySpectra(
        wavelengths=wavelengths[order],
        spherical_tips=table["spherical_tips_m2"].to_numpy()[order],
        flat_tips=table["flat_tips_m2"].to_numpy()[order],
        diameter_nm=24.0,
        length_nm=56.988,
    )


def table_s1(
    param_grid: Mapping[str, Mapping[str, Sequence[Any]]] = PARAM_GRID,
    models: Sequence[str] = (*TABLE_S1_MODELS, "GPR"),
) -> pd.DataFrame:
    """Lay out the hyper-parameter grids as SI Table S1 (one row per model).

    Parameters
    ----------
    param_grid : mapping, default :data:`~aunr_sma.workflows.application2.PARAM_GRID`
        ``{model: {parameter: values}}``.
    models : sequence of str
        Rows, in order. The default is the SI order plus the Gaussian-process grid that
        v0 searched but the SI leaves out (A7-06).

    Returns
    -------
    pandas.DataFrame
        Index = model labels; columns ``Parameter 1``, ``Values 1``, ... in v0's
        parameter order (empty cells where a model has fewer parameters). The values
        are the grid lists as text, e.g. ``'[1e-09, 0.0001, 1.0, 1000.0]'``.

    Examples
    --------
    .. code-block:: python

        print(table_s1().to_string())
    """
    rows = {}
    for model in models:
        row: dict[str, Any] = {}
        for k, (name, values) in enumerate(param_grid[model].items(), start=1):
            row[f"Parameter {k}"] = name
            # As text: pandas would print 1e-09 inside a list as 0.0.
            row[f"Values {k}"] = str(list(values))
        rows[MODEL_LABELS[model]] = row
    return pd.DataFrame.from_dict(rows, orient="index").fillna("")


def table_s2_si_layout(scores: pd.DataFrame) -> pd.DataFrame:
    """Turn :func:`~aunr_sma.workflows.application2.table_s2` output into the SI layout.

    Parameters
    ----------
    scores : pandas.DataFrame
        Rows = output columns, columns = model keys, values = MAPE fractions.

    Returns
    -------
    pandas.DataFrame
        Rows = model labels (in the order of ``scores``' columns), columns = SI headers,
        values in percent rounded to 0.1 as printed in the SI.

    Examples
    --------
    .. code-block:: python

        print(table_s2_si_layout(table_s2(searches)))
    """
    frame = (100 * scores.T).round(1)
    frame.index = [MODEL_LABELS[model] for model in frame.index]
    return frame.rename(columns=OUTPUT_LABELS)


def published_table_s2(models: Sequence[str] = TABLE_S1_MODELS) -> pd.DataFrame:
    """Return SI Table S2 as published, in the layout of :func:`table_s2_si_layout`.

    Parameters
    ----------
    models : sequence of str
        Model keys to include (default: all seven published rows).

    Returns
    -------
    pandas.DataFrame
        Percent values; rows = model labels, columns = SI headers.

    Examples
    --------
    .. code-block:: python

        print(published_table_s2(("SVR", "RFR", "GBR")))
    """
    return pd.DataFrame(
        [TABLE_S2_PUBLISHED_PERCENT[model] for model in models],
        index=[MODEL_LABELS[model] for model in models],
        columns=list(OUTPUT_LABELS.values()),
    )
