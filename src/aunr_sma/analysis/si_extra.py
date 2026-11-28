"""Data for Supporting Information items that no :mod:`figure_data` function covers.

- SI S1a: the Long Rod sample spectrum as Figure 1 notebook cells 10-11 normalised it.
- SI S4: the Long Rod spectrum next to a mixture spectrum simulated from its TEM-measured
  size distribution. **No v0 code made this figure**; it is rebuilt from the published
  panel (see :func:`si_s4_tem_recreation`), and the author confirmed the rebuild.
- SI S7: a sample spectrum with spheres (AuNS) and unreacted growth solution recreated
  from simulated rods, simulated spheres and the growth-solution (H12) spectrum. The
  original was made with a pre-release fitting procedure that was never
  version-controlled; it is rebuilt approximately (see :func:`si_s7_recreation`).
- SI S8: simulated spectra of one rod with hemispherical and with flat tips. **No v0 code
  made this figure**; the two SCUFF-EM spectra behind it ship with the package (see
  :func:`si_s8_tip_geometry`).
- Tables S1 and S2 in the SI layout (models as rows), with the published Table S2 values
  for the models that are too slow to recompute by default.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.constants import speed_of_light
from scipy.optimize import curve_fit

from aunr_sma import legacy
from aunr_sma.analysis.figure_data import LONG_ROD_040424
from aunr_sma.analysis.overlap import tem_population_matrix
from aunr_sma.config import data_dir
from aunr_sma.core.grids import SIMULATION_WAVELENGTHS, default_diameters, default_lengths
from aunr_sma.core.kernels import calculate_spectrum
from aunr_sma.core.population import bivariate_gaussian_len_dia, model_spectrum
from aunr_sma.core.preprocessing import smooth_spectrum
from aunr_sma.io.profiles import (
    SPHERE_ASPECT_RATIOS,
    SPHERE_DIAMETERS,
    load_profiles,
    load_sphere_profiles,
)
from aunr_sma.io.tem import TEMSizes, read_tem_file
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
    "SpectrumComparison",
    "SpheresGrowthRecreation",
    "TipGeometrySpectra",
    "fit_sphere_sizes",
    "long_rod_sample_spectrum",
    "published_table_s2",
    "recreate_spheres_growth_solution",
    "si_s4_tem_recreation",
    "si_s7_recreation",
    "si_s8_tip_geometry",
    "table_s1",
    "table_s2_si_layout",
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

    No v0 code made S4; this reconstruction was identified from the published panel
    and **confirmed by the author**:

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

# v0 fit_spheres_distributions (L3370-3479, called by full_fit 'fit_spheres_temp'
# L5339-5348): fit window as indices on the 401 nm-based grid (501-575 nm), seeds
# (create_x0s('fit_spheres_temp'), L4912) and bounds of (mean diameter, SD diameter,
# mean AR, SD AR, correlation).
_SPHERE_WINDOW: tuple[int, int] = (100, 175)
_SPHERE_SEEDS: tuple[tuple[float, ...], ...] = ((20, 2, 1.2, 0.2, 0.4), (40, 4, 1.2, 0.2, 0.4))
_SPHERE_BOUNDS: tuple[tuple[float, ...], tuple[float, ...]] = (
    (12, 0.5, 1, 0.1, 0.2),
    (95, 25, 1.6, 0.3, 0.8),
)

# v0 full_fit 'fit_spheres_temp' with fit_h12 (L5363-5364): bounds of the rods
# (mean length, SD length, mean diameter, SD diameter, correlation) and of the
# growth-solution fraction; the sphere fraction gets the same [0, 1] bound.
_ROD_BOUNDS: tuple[tuple[float, ...], tuple[float, ...]] = (
    (12, 1, 6, 0.5, 0.2),
    (180, 50, 50, 20, 0.8),
)
_FRACTION_BOUNDS: tuple[float, float] = (0.0, 1.0)
_FRACTION_SEED: tuple[float, float] = (0.5, 0.1)


@dataclass(frozen=True)
class SpheresGrowthRecreation:
    """A sample spectrum recreated from rods, spheres and growth solution (SI S7).

    All curves are on the plotted scale of v0's ``fit_jakob_sphere_method``: ``rods``
    peaks at 1, ``spheres`` and ``growth_solution`` are scaled by their fitted
    fractions, and ``prediction`` is their sum divided by its maximum.

    Parameters
    ----------
    name : str
        Sample name.
    wavelengths : numpy.ndarray
        Wavelengths (nm), 401-1300 nm for the paper sample.
    sample : numpy.ndarray
        Smoothed, min-subtracted and max-normalised sample spectrum.
    prediction : numpy.ndarray
        ``(rods + spheres + growth_solution) / max(...)``.
    rods : numpy.ndarray
        Rod spectrum, divided by its maximum over 401-1699 nm.
    spheres : numpy.ndarray
        Sphere spectrum, max-normalised and multiplied by ``sphere_fraction``.
    growth_solution : numpy.ndarray
        Growth-solution spectrum, min-max normalised and multiplied by
        ``growth_solution_fraction``.
    sphere_fraction, growth_solution_fraction : float
        Fitted fractions (v0 ``sphere_ratio`` and ``h12_ratio``).
    sphere_sizes : tuple of float
        Sphere population (mean diameter, SD diameter, mean AR, SD AR, correlation).
    rod_parameters : tuple of float
        Rod population (mean length, SD length, mean diameter, SD diameter,
        correlation): fitted when ``rods_fitted``, else the TEM values.
    tem_parameters : tuple of float
        The same five statistics of the TEM-measured rods.
    rods_fitted : bool
        Whether the rods were fitted (normal population) or taken from the TEM histogram.

    Examples
    --------
    .. code-block:: python

        s7 = si_s7_recreation()
        print(s7.sphere_fraction, s7.growth_solution_fraction)
    """

    name: str
    wavelengths: np.ndarray
    sample: np.ndarray
    prediction: np.ndarray
    rods: np.ndarray
    spheres: np.ndarray
    growth_solution: np.ndarray
    sphere_fraction: float
    growth_solution_fraction: float
    sphere_sizes: tuple[float, ...]
    rod_parameters: tuple[float, ...]
    tem_parameters: tuple[float, ...]
    rods_fitted: bool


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


def _gaussian_rod_spectrum(
    parameters: Sequence[float], profiles: np.ndarray, n_points: int
) -> np.ndarray:
    """Rod spectrum of a correlated normal (length, diameter) population (v0 L3074-3098)."""
    mean_len, std_len, mean_dia, std_dia, correlation = parameters
    cov = correlation * std_len * std_dia
    population = bivariate_gaussian_len_dia(
        default_lengths(),
        default_diameters(),
        [mean_dia, mean_len],
        [[std_dia**2, cov], [cov, std_len**2]],
    )
    return model_spectrum(population, profiles, [0, n_points])


def _combine(
    rods: np.ndarray,
    spheres: np.ndarray,
    growth_solution: np.ndarray,
    sphere_fraction: float,
    growth_solution_fraction: float,
) -> np.ndarray:
    """v0 composite (L3102-3104): rods + scaled spheres + scaled growth solution, max = 1."""
    total = rods + spheres * sphere_fraction + growth_solution * growth_solution_fraction
    return total / max(total)


def _tem_parameters(tem: TEMSizes) -> tuple[float, ...]:
    """Mean and SD (ddof 0) of length and diameter, and their correlation."""
    lengths, diameters = np.asarray(tem.lengths, float), np.asarray(tem.diameters, float)
    correlation = np.corrcoef(lengths, diameters)[0, 1]
    return tuple(
        float(v)
        for v in (lengths.mean(), lengths.std(), diameters.mean(), diameters.std(), correlation)
    )


def fit_sphere_sizes(sample: np.ndarray, sphere_profiles: np.ndarray) -> tuple[float, ...]:
    """Fit the sphere population to the transverse window of a spectrum.

    Port of v0 ``fit_spheres_distributions`` (L3370-3479), the first stage of
    ``full_fit('fit_spheres_temp')``: the max-normalised sphere spectrum is fitted to
    the max-normalised sample on indices 100-174 (501-575 nm for a spectrum that starts
    at 401 nm) from v0's two seeds; the fit with the smaller residual is kept.

    Parameters
    ----------
    sample : numpy.ndarray
        Spectrum on the simulation grid from 401 nm (at least 175 points).
    sphere_profiles : numpy.ndarray
        Sphere profiles (:func:`aunr_sma.io.profiles.load_sphere_profiles`).

    Returns
    -------
    tuple of float
        (mean diameter, SD diameter, mean AR, SD AR, correlation).

    Examples
    --------
    .. code-block:: python

        sizes = fit_sphere_sizes(sample, load_sphere_profiles())
    """
    lo, hi = _SPHERE_WINDOW
    target = sample[lo:hi] / max(sample[lo:hi])

    def window_model(_: np.ndarray, *sizes: float) -> np.ndarray:
        spectrum = _sphere_spectrum(sizes, sphere_profiles, len(sample))[lo:hi]
        return spectrum / max(spectrum)

    window = np.arange(lo, hi)
    fits = []
    for seed in _SPHERE_SEEDS:
        sizes, _ = curve_fit(
            window_model,
            window,
            target,
            p0=seed,
            sigma=np.full(hi - lo, 0.01),
            bounds=_SPHERE_BOUNDS,
            maxfev=80000,
        )
        residual = float(np.sum((window_model(window, *sizes) - target) ** 2))
        fits.append((residual, tuple(float(v) for v in sizes)))
    # v0 kept the seed with the lowest reduced chi-square, i.e. the lowest residual.
    return min(fits)[1]


def recreate_spheres_growth_solution(
    name: str,
    wavelengths: np.ndarray,
    sample: np.ndarray,
    growth_solution: np.ndarray,
    tem: TEMSizes,
    profiles: np.ndarray,
    sphere_profiles: np.ndarray,
    *,
    sphere_sizes: Sequence[float] | None = None,
    fit_rods: bool = True,
) -> SpheresGrowthRecreation:
    """Recreate a spectrum from rods, spheres and growth solution (SI S7 method).

    The structure is v0's ``fit_jakob_sphere_method`` with its growth-solution branch
    (L2996-3161), the closest surviving code to the unrecorded pre-release procedure
    behind SI S7:

    * spheres: the normal (diameter, AR) population of ``sphere_sizes`` on the sphere
      profiles, max-normalised (default: fitted by :func:`fit_sphere_sizes`, as v0's
      ``full_fit('fit_spheres_temp')`` did before calling the method);
    * growth solution: ``growth_solution``, already min-max normalised (v0 ``self.h12``);
    * rods: with ``fit_rods`` a correlated normal (length, diameter) population fitted
      together with the two fractions, starting from the TEM statistics (v0 fitted the
      rods and ``h12_ratio``; the sphere fraction was a fixed argument, here it is
      fitted as the S7 caption says). Without ``fit_rods`` the rods are the TEM
      histogram (as SI S4) and only the two fractions are fitted.
    * model: ``(rods + f_s * spheres + f_gs * growth_solution) / max``, least squares
      against ``sample`` with equal weights (v0: ``curve_fit``, sigma 0.01, maxfev 80000).

    Parameters
    ----------
    name : str
        Sample name (carried into the result).
    wavelengths : numpy.ndarray
        Sample wavelengths: the simulation grid from 401 nm in 1 nm steps.
    sample : numpy.ndarray
        Normalised sample spectrum on ``wavelengths``.
    growth_solution : numpy.ndarray
        Min-max normalised growth-solution spectrum on ``wavelengths``.
    tem : TEMSizes
        TEM-measured rods of the sample.
    profiles : numpy.ndarray
        Rod profiles ``(46, 491, n)`` with ``n >= len(wavelengths)``.
    sphere_profiles : numpy.ndarray
        Sphere profiles ``(7, 91, n)``.
    sphere_sizes : sequence of float, optional
        Sphere population (mean diameter, SD diameter, mean AR, SD AR, correlation).
    fit_rods : bool, default True
        Fit the rod population (True) or use the TEM histogram (False).

    Returns
    -------
    SpheresGrowthRecreation

    Raises
    ------
    ValueError
        If ``wavelengths`` is not the simulation grid from 401 nm.

    Examples
    --------
    .. code-block:: python

        result = recreate_spheres_growth_solution(
            "H2", wavelengths, sample, h12, tem, load_profiles(), load_sphere_profiles()
        )
    """
    n_points = len(wavelengths)
    if not np.array_equal(wavelengths, SIMULATION_WAVELENGTHS[:n_points]):
        raise ValueError("wavelengths must be the simulation grid from 401 nm in 1 nm steps")
    if sphere_sizes is None:
        sphere_sizes = fit_sphere_sizes(sample, sphere_profiles)
    spheres = _sphere_spectrum(sphere_sizes, sphere_profiles, n_points)
    tem_parameters = _tem_parameters(tem)
    sigma = np.full(n_points, 0.01)
    low, high = _FRACTION_BOUNDS
    if fit_rods:

        def full_model(_: np.ndarray, *parameters: float) -> np.ndarray:
            rods = _gaussian_rod_spectrum(parameters[:5], profiles, n_points)
            return _combine(rods, spheres, growth_solution, parameters[5], parameters[6])

        # Start from the TEM statistics, moved inside v0's bounds if needed.
        seed = [*np.clip(tem_parameters, *_ROD_BOUNDS), *_FRACTION_SEED]
        bounds = ([*_ROD_BOUNDS[0], low, low], [*_ROD_BOUNDS[1], high, high])
        fitted, _ = curve_fit(
            full_model, wavelengths, sample, p0=seed, sigma=sigma, bounds=bounds, maxfev=80000
        )
        rod_parameters = tuple(float(v) for v in fitted[:5])
        rods = _gaussian_rod_spectrum(rod_parameters, profiles, n_points)
        sphere_fraction, growth_solution_fraction = float(fitted[5]), float(fitted[6])
    else:
        # As SI S4: density histogram of the measured rods (diameters x lengths).
        population = tem_population_matrix(tem.lengths, tem.diameters).T
        rods = model_spectrum(population, profiles, [0, n_points])

        def fraction_model(_: np.ndarray, *fractions: float) -> np.ndarray:
            return _combine(rods, spheres, growth_solution, *fractions)

        fitted, _ = curve_fit(
            fraction_model,
            wavelengths,
            sample,
            p0=_FRACTION_SEED,
            sigma=sigma,
            bounds=([low, low], [high, high]),
            maxfev=80000,
        )
        rod_parameters = tem_parameters
        sphere_fraction, growth_solution_fraction = float(fitted[0]), float(fitted[1])
    return SpheresGrowthRecreation(
        name=name,
        wavelengths=wavelengths,
        sample=sample,
        prediction=_combine(
            rods, spheres, growth_solution, sphere_fraction, growth_solution_fraction
        ),
        rods=rods,
        spheres=spheres * sphere_fraction,
        growth_solution=growth_solution * growth_solution_fraction,
        sphere_fraction=sphere_fraction,
        growth_solution_fraction=growth_solution_fraction,
        sphere_sizes=tuple(float(v) for v in sphere_sizes),
        rod_parameters=rod_parameters,
        tem_parameters=tem_parameters,
        rods_fitted=fit_rods,
    )


def _s7_spectrum(absorbance: np.ndarray) -> np.ndarray:
    """Min-subtract, max-normalise and smooth a lab spectrum (v0 load + smooth_spectrum)."""
    absorbance = absorbance - min(absorbance)
    return smooth_spectrum(absorbance / max(absorbance), _S7_SMOOTHING)[0]


def si_s7_recreation(
    data_root: str | os.PathLike[str] | None = None,
    profiles: np.ndarray | None = None,
    sphere_profiles: np.ndarray | None = None,
    *,
    fit_rods: bool = True,
) -> SpheresGrowthRecreation:
    """SI S7 (rebuilt approximately): sample with spheres and growth solution, recreated.

    The published figure was made with a pre-release version of the fitting procedure
    that was never version-controlled (the author). This rebuild uses the closest
    surviving code, v0's ``fit_jakob_sphere_method`` with its growth-solution branch
    (:func:`recreate_spheres_growth_solution`), on inputs identified from the published
    panel:

    * **Sample: H2_nimbus_052621** (05/26/2021 Nimbus run, row of
      ``Nimbus_070721_post_clean_use.csv``). Of all 52 rows of that file, its spectrum
      is the only one that matches the digitised published "Sample" curve: RMS 0.006
      (largest deviation 0.02) over 400-1300 nm; the runner-up, H2_Post_Clean, is at
      0.055. Smoothing as for the lab spectra (Savitzky-Golay 101, 3); the curve is
      insensitive to it (RMS 0.006 for windows 5-101).
    * **TEM:** ``TEM_Results/H2_nimbus_052621.mat``, 2358 class-2 rods (length
      33.0 +- 8.7 nm, diameter 9.6 +- 2.5 nm).
    * **Growth solution: H12_0707**, the H12 well of the 07/07/2021 validation plate
      (same values as ``H12_Pre_Clean`` in ``Nimbus_070721.csv``), smoothed like the
      sample, cut to 401-1300 nm and min-max normalised (v0 L3048-3050). Scaled to the
      published purple curve its shape agrees to RMS 0.004. The 05/26/2021 run's own
      H12 is not in the dataset; the unlabelled ``H12`` row of the same file falls to 0
      by 894 nm and does not match (RMS 0.028).
    * **Spheres:** sizes fitted to the 501-575 nm window as v0 did
      (:func:`fit_sphere_sizes`), on ``sphere_profiles_091321.joblib``.
    * **Rods:** fitted (default) as v0's method did, from the TEM statistics. The TEM
      histogram alone (``fit_rods=False``, the S4 method) peaks at 765 nm, 20 nm blue of
      the sample and of the published "Pure Rods" curve, so the published black curve
      cannot be the plain TEM histogram.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    profiles : numpy.ndarray, optional
        Rod profiles (loaded on first use when omitted).
    sphere_profiles : numpy.ndarray, optional
        Sphere profiles (loaded on first use when omitted).
    fit_rods : bool, default True
        Fit the rod population (True) or use the TEM histogram (False).

    Returns
    -------
    SpheresGrowthRecreation
        Curves on 401-1300 nm and the fitted fractions.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.si_extra import si_s7_recreation

        s7 = si_s7_recreation()
        print(f"{s7.sphere_fraction:.3f} {s7.growth_solution_fraction:.3f}")
    """
    root = data_dir(data_root)
    table = pd.read_csv(root / S7_SPECTRA_CSV).set_index("Name")
    # Columns 'a400' .. 'a1300' (nm).
    all_wavelengths = np.array([float(column[1:]) for column in table.columns])
    keep = all_wavelengths >= SIMULATION_WAVELENGTHS[0]
    sample = _s7_spectrum(table.loc[S7_SAMPLE].to_numpy(dtype=float))[keep]
    growth_solution = _s7_spectrum(table.loc[S7_GROWTH_SOLUTION].to_numpy(dtype=float))[keep]
    # v0 renormalised self.h12 after cutting it to the fit range (L3049-3050).
    growth_solution = growth_solution - min(growth_solution)
    growth_solution = growth_solution / max(growth_solution)
    return recreate_spheres_growth_solution(
        S7_SAMPLE,
        all_wavelengths[keep].astype(SIMULATION_WAVELENGTHS.dtype),
        sample,
        growth_solution,
        read_tem_file(root / S7_TEM_FILE),
        load_profiles() if profiles is None else profiles,
        load_sphere_profiles() if sphere_profiles is None else sphere_profiles,
        fit_rods=fit_rods,
    )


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

    **No v0 code made this figure.** The spectra are the authors' SCUFF-EM simulations of
    a 24 x 56.988 nm gold rod (aspect ratio 2.375) with hemispherical ("wireSphEnds")
    and flat ("wire") tips, identified among their simulations by matching the published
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
