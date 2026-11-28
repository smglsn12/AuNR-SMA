"""Figure 1: outline of the SMA (profile matrix, predicted population, fit vs sample).

==============  ==========================================  ================================
Panel           Function                                    v0 code
==============  ==========================================  ================================
Fig 1a          none: a drawing (no code)                   --
Fig 1b          :func:`plot_profile_matrix`                 Figure 1 nb cells 14-16
Fig 1c          :func:`plot_predicted_population`           ``Absorption_decon.sim`` (cell 9)
Fig 1d          :func:`plot_prediction_vs_sample`           Figure 1 nb cell 12
==============  ==========================================  ================================

**Approximate panels (1b and the dotted curves of 1d).** v0 drew them from the
single-particle table ``AuNR Simulations/DF_Full_1_20_2021.joblib``, which is not
in the dataset (KNOWN_ISSUES KI-067). With the author's approval they are redrawn
from the simulated profiles (:func:`aunr_sma.io.profiles.load_profiles`, 1 nm
grids) at the closest sizes, chosen by matching the longitudinal peak wavelength
of each profile to the peak read off the v0 notebook PNGs (about 4 nm per pixel).
The match is exact to the reading accuracy for every panel, and it shows which
sizes v0's table rows really held (:data:`FIG1B_SIZES`):

* the coloured middle row (DF_Full rows 7641/7652/7663) peaks at 995/1060/1125 nm,
  i.e. 110, 121 and 132 x 21 nm as the Fig 1d legend says, not the 100/115/130 x 21
  nm of cell 14's file names and of Fig 1c's markers (KI-056);
* the row cell 15 named "100/115/130 x 16 nm" peaks at 1127/1239/1352 nm, which
  matches 100/115/130 x **15** nm (x 16 nm would peak at 1088/1193/1300 nm);
* the row cell 16 named "100/115/130 x 27 nm" matches its names (827/902/979 nm).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure, SubFigure

from aunr_sma.core.grids import SIMULATION_WAVELENGTHS, default_diameters, default_lengths

__all__ = [
    "FIG1B_SIZES",
    "FIG1C_MARKERS",
    "FIG1D_SIZES",
    "SingleParticleSpectrum",
    "plot_predicted_population",
    "plot_prediction_vs_sample",
    "plot_profile_matrix",
    "plot_single_particle",
    "sample_spectrum",
    "single_particle_spectra",
]

#: Fig 1b rows, top to bottom: ``(length, diameter, colour)`` of the profiles drawn.
#: Rows follow Fig 1a (thin rods on top). v0 file names: cell 15 "100/115/130x16nm",
#: cell 14 "100/115/130x21nm", cell 16 "100/115/130x27nm"; the sizes here are the
#: profiles whose peaks match the v0 panels (see the module docstring).
FIG1B_SIZES: tuple[tuple[tuple[int, int, str], ...], ...] = (
    ((100, 15, "k"), (115, 15, "k"), (130, 15, "k")),
    ((110, 21, "g"), (121, 21, "orange"), (132, 21, "r")),
    ((100, 27, "k"), (115, 27, "k"), (130, 27, "k")),
)

#: Fig 1d dotted curves: ``(length, diameter, colour, scale)``; v0 cell 12 scaled the
#: max-normalised single-particle spectra by 0.75, 1 and 0.75.
FIG1D_SIZES: tuple[tuple[int, int, str, float], ...] = (
    (110, 21, "g", 0.75),
    (121, 21, "orange", 1.0),
    (132, 21, "r", 0.75),
)

#: Fig 1c markers ``(length, diameter, colour)``, hard-coded in v0 ``sim`` (KI-038). They
#: mark 100/115/130 x 21 nm although the Fig 1d curves are 110/121/132 x 21 nm (KI-056).
FIG1C_MARKERS: tuple[tuple[int, int, str], ...] = (
    (100, 21, "g"),
    (115, 21, "orange"),
    (130, 21, "r"),
)


@dataclass(frozen=True)
class SingleParticleSpectrum:
    """Simulated absorption spectrum of one nanorod size (a profile of the basis set).

    Parameters
    ----------
    length, diameter : int
        Rod size (nm).
    wavelengths : numpy.ndarray
        401-1699 nm.
    intensity : numpy.ndarray
        Profile values (orientation-averaged absorption, arbitrary units).

    Examples
    --------
    .. code-block:: python

        spectrum = single_particle_spectra(profiles, [(110, 21)])[0]
        print(spectrum.label)  # 110x21nm
    """

    length: int
    diameter: int
    wavelengths: np.ndarray
    intensity: np.ndarray

    @property
    def label(self) -> str:
        """v0-style legend label, e.g. ``'110x21nm'``."""
        return f"{self.length}x{self.diameter}nm"


def single_particle_spectra(
    profiles: np.ndarray, sizes: Sequence[tuple[int, int]]
) -> list[SingleParticleSpectrum]:
    """Pick single-particle spectra out of the profile matrix by size.

    Stands in for v0's ``DF_Full_1_20_2021.joblib`` lookups (Figure 1 notebook
    cells 12 and 14-16), whose file is missing; see the module docstring.

    Parameters
    ----------
    profiles : numpy.ndarray
        ``(46, 491, 1299)`` profiles from :func:`aunr_sma.io.profiles.load_profiles`.
    sizes : sequence of (int, int)
        ``(length, diameter)`` in nm, on the 10-500 x 5-50 nm grid.

    Returns
    -------
    list of SingleParticleSpectrum
        One spectrum per size, in order.

    Raises
    ------
    ValueError
        If a size is not on the profile grid.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.profiles import load_profiles

        spectra = single_particle_spectra(load_profiles(), [(110, 21), (121, 21)])
    """
    lengths, diameters = default_lengths(), default_diameters()
    spectra = []
    for length, diameter in sizes:
        li, di = np.flatnonzero(lengths == length), np.flatnonzero(diameters == diameter)
        if li.size == 0 or di.size == 0:
            raise ValueError(f"{length} x {diameter} nm is not on the profile grid")
        spectra.append(
            SingleParticleSpectrum(
                int(length),
                int(diameter),
                np.asarray(SIMULATION_WAVELENGTHS),
                np.asarray(profiles[di[0], li[0]]),
            )
        )
    return spectra


def sample_spectrum(csv_path: str | os.PathLike[str]) -> tuple[np.ndarray, np.ndarray]:
    """Baselined, max-normalised raw sample spectrum (Figure 1 notebook cells 3, 10, 11).

    v0 read ``Long Rod.csv`` with ``pd.read_csv`` (header row kept as header),
    subtracted the minimum of the first 900 rows and divided by the maximum.

    Parameters
    ----------
    csv_path : str or os.PathLike
        Two-column spectrum CSV with a header row (wavelength, absorbance).

    Returns
    -------
    tuple of numpy.ndarray
        Wavelengths and the normalised absorbance (first 900 rows).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir

        wavelengths, absorbance = sample_spectrum(data_dir() / "Long Rod.csv")
    """
    frame = pd.read_csv(csv_path)
    wavelengths = frame.iloc[:, 0].to_numpy(dtype=float)
    absorbance = frame.iloc[:, 1].to_numpy(dtype=float)[0:900]
    baselined = absorbance - min(absorbance)
    return wavelengths[0:900], baselined / max(baselined)


def plot_single_particle(
    spectrum: SingleParticleSpectrum,
    color: str = "k",
    linewidth: float = 10,
    ax: Axes | None = None,
) -> Axes:
    """One Fig 1b panel: a single-particle spectrum without ticks (cells 14-16).

    Parameters
    ----------
    spectrum : SingleParticleSpectrum
        Spectrum to draw (unnormalised, as v0 drew it).
    color : str, default ``'k'``
        Line colour (``'g'``, ``'orange'``, ``'r'`` for the middle row in v0).
    linewidth : float, default 10
        v0's line width for a 7 x 6 in panel.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 7 x 6 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    .. code-block:: python

        spectrum = single_particle_spectra(load_profiles(), [(110, 21)])[0]
        plot_single_particle(spectrum, color="g")
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 6.0))
    ax.plot(spectrum.wavelengths, spectrum.intensity, color=color, linewidth=linewidth)
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_profile_matrix(
    profiles: np.ndarray,
    sizes: Sequence[Sequence[tuple[int, int, str]]] = FIG1B_SIZES,
    linewidth: float = 2.5,
    labels: bool = True,
    fig: Figure | SubFigure | None = None,
) -> Figure | SubFigure:
    """Fig 1b: the 3 x 3 grid of single-particle spectra.

    v0 saved nine separate panels (cells 14-16) that were arranged into the
    matrix by hand, with ellipses and brackets drawn in an illustration
    program; this function only lays the nine panels out on a grid.

    Parameters
    ----------
    profiles : numpy.ndarray
        Profile matrix (:func:`aunr_sma.io.profiles.load_profiles`).
    sizes : sequence of rows of (length, diameter, colour)
        Grid content, top row first; default :data:`FIG1B_SIZES`.
    linewidth : float, default 2.5
        Line width (v0's 10 scaled to the smaller panels).
    labels : bool, default True
        Title each panel with the size drawn (not in the paper; it makes the
        approximate size choice visible).
    fig : matplotlib.figure.Figure or SubFigure, optional
        Figure to draw into; a 7 x 6 in figure is created when omitted.

    Returns
    -------
    matplotlib.figure.Figure or SubFigure
        The figure; its axes are in row order.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.profiles import load_profiles

        plot_profile_matrix(load_profiles())
    """
    fig = plt.figure(figsize=(7.0, 6.0)) if fig is None else fig
    axes = fig.subplots(len(sizes), len(sizes[0]), squeeze=False)
    for row_axes, row in zip(axes, sizes, strict=True):
        spectra = single_particle_spectra(profiles, [(length, dia) for length, dia, _ in row])
        for ax, spectrum, (_, _, color) in zip(row_axes, spectra, row, strict=True):
            plot_single_particle(spectrum, color=color, linewidth=linewidth, ax=ax)
            if labels:
                ax.set_title(spectrum.label, fontsize=10)
    return fig


def plot_predicted_population(
    lengths: np.ndarray,
    diameters: np.ndarray,
    population: np.ndarray,
    fit_values: Sequence[float] | None = None,
    markers: Sequence[tuple[int, int, str]] = FIG1C_MARKERS,
    ax: Axes | None = None,
) -> tuple[Axes, Colorbar]:
    """Fig 1c: the predicted population with v0's guide lines (``Absorption_decon.sim``).

    Parameters
    ----------
    lengths, diameters : numpy.ndarray
        Population grid axes (10-500 and 5-50 nm).
    population : numpy.ndarray
        ``(46, 491)`` population matrix (diameter x length).
    fit_values : sequence of float, optional
        Size statistics ``[L mean, L SD, D mean, ...]`` (v0 ``fit_vals_from_pop``);
        when given, the dotted/dashed lines to the mean diameter and length and
        the hard-coded diagonal are drawn, as in Figure 1 notebook cell 9.
    markers : sequence of (length, diameter, colour)
        Points marked on the population; default the hard-coded v0 markers
        (KI-038, KI-056).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; an 8 x 6 in figure is created when omitted.

    Returns
    -------
    tuple
        The axes and the (tick-less) colour bar.

    Notes
    -----
    The published panel is titled "Predicted Population" and carries the
    hand-drawn "Length sigma"/"Diameter sigma" braces (KI-070).

    Examples
    --------
    .. code-block:: python

        result = legacy.load(".../len_dia_rel_stdLong Rod650_nm_on.joblib")
        best = result.fit_results["len_dia_correlation_rel_std"][0][0]
        plot_predicted_population(result.lengths, result.diameters, best[0], best[4])
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 6.0))
    mesh = ax.contourf(lengths, diameters, population, cmap="Purples")
    colorbar = ax.figure.colorbar(mesh, ax=ax, ticks=[])
    ax.set_xlim(10, 200)
    ax.set_ylim(5, 40)
    ax.set_xlabel("Lengths (nm)", fontsize=34)
    ax.set_ylabel("Diameters (nm)", fontsize=34)
    ax.set_xticks([50, 100, 150])
    ax.set_yticks([15, 25, 35])
    ax.tick_params(labelsize=30)
    ax.set_title("Predicted AuNR Population", fontsize=38)
    for length, diameter, color in markers:
        ax.scatter(length, diameter, s=200, color=color)
    if fit_values is not None:
        mean_length, mean_diameter = fit_values[0], fit_values[2]
        ax.hlines(mean_diameter, 10, mean_length, linestyle=":", color="k", linewidth=5)
        ax.vlines(mean_length, mean_diameter, 40, linestyle="--", color="k", linewidth=5)
        # v0 quirk KI-038: the diagonal is hard-coded, not computed from the fit.
        ax.plot(np.linspace(62.5, 150, 10), np.linspace(11.75, 26.75, 10), color="k", linewidth=3)
    return ax, colorbar


def plot_prediction_vs_sample(
    sample_wavelengths: np.ndarray,
    sample: np.ndarray,
    fitted: np.ndarray,
    singles: Sequence[SingleParticleSpectrum],
    colors: Sequence[str] = tuple(color for _, _, color, _ in FIG1D_SIZES),
    scales: Sequence[float] = tuple(scale for _, _, _, scale in FIG1D_SIZES),
    ax: Axes | None = None,
) -> Axes:
    """Fig 1d: sample, fitted spectrum and three single-particle spectra (cell 12).

    Parameters
    ----------
    sample_wavelengths : numpy.ndarray
        Wavelengths of the sample (also used for the fitted spectrum, as in v0).
    sample : numpy.ndarray
        Baselined, normalised sample (:func:`sample_spectrum`).
    fitted : numpy.ndarray
        Simulated spectrum of the stored population
        (:meth:`aunr_sma.core.AbsorptionDeconvolution.simulate`, ``.simulated``).
    singles : sequence of SingleParticleSpectrum
        Dotted curves; each is max-normalised and multiplied by its ``scales``
        entry. Approximate: redrawn from the profiles (module docstring).
    colors, scales : sequence
        Colour and scale of each dotted curve (v0: g/orange/r, 0.75/1/0.75).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 7 x 6 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Notes
    -----
    The published panel is titled "Prediction vs Sample" (KI-070).

    Examples
    --------
    .. code-block:: python

        wl, sample = sample_spectrum(data_dir() / "Long Rod.csv")
        singles = single_particle_spectra(load_profiles(), [(110, 21), (121, 21), (132, 21)])
        plot_prediction_vs_sample(wl, sample, simulation.simulated, singles)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7.0, 6.0))
    ax.plot(sample_wavelengths, sample, "k", linewidth=5, label="AuNR Sample")
    ax.plot(sample_wavelengths, fitted, color="skyblue", linewidth=3)
    for spectrum, color, scale in zip(singles, colors, scales, strict=True):
        intensity = spectrum.intensity / max(spectrum.intensity)
        ax.plot(spectrum.wavelengths, intensity * scale, color=color, linewidth=3, linestyle=":")
    ax.set_xticks([600, 900, 1200])
    ax.set_yticks([0.2, 0.6, 1])
    ax.set_xlim([390, 1310])
    # v0 set the final title and fonts inside its loop (the trailing space is v0's).
    ax.set_title("Single Particle Spectrum ", fontsize=32)
    ax.set_xlabel("Wavelength (nm)", fontsize=30)
    ax.set_ylabel("Absorbance", fontsize=30)
    ax.legend(["AuNR Sample", "Fitted Spectrum", *[s.label for s in singles]], fontsize=20)
    ax.tick_params(labelsize=26)
    return ax
