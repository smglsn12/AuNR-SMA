"""Figure 4: how the SMA decides whether and how to fit a spectrum.

==============  ==========================================  =====================================
Panel           Function                                    v0 code
==============  ==========================================  =====================================
Fig 4a, 4c      :func:`fig4ac_example_spectra` +           AuNR_SMA cells 70-73
                :func:`plot_example_spectrum`
Fig 4b, 4d, 4e  :func:`plot_example_spectrum`               AuNR_SMA cells 74-76
Fig 4f          :func:`plot_example_spectrum` (4b data)     none: cell 75's panel edited by hand
Fig 4g, 4h      :func:`fig4gh_refit` +                      AuNR_SMA cells 24-34
                :func:`fit_trajectories` +
                :func:`plot_fit_trajectories`
Fig 4i          :func:`plot_population_density`             ``calculate_overlap(show_plot=True)``
                                                            (best match, see below)
Fig 4j          :func:`plot_edge_cutoff`                    Edge cell 22
Fig 4k, 4l      :func:`plot_overlap_bars`                   flowchart cells 23, 24
==============  ==========================================  =====================================

The flowchart (decision boxes, arrows, the bin icon) was drawn in an
illustration program; only the data panels are reproduced. Hand edits of the
published panels (KNOWN_ISSUES KI-070): 4e shows a horizontal dashed baseline
where the code drew a vertical line at 790 nm; 4f is cell 75's panel (= 4b)
with a hand-drawn baseline; 4g/h were retitled; 4i lost its tick labels and got
the labels "Lengths", "Diameters" and "AuNR density".

**Fig 4i source.** No notebook output records it (A4 Q7, KI-071). The best
match is the "Predicted Population" plot of v0
``Deconvolution_Output.calculate_overlap(show_plot=True)`` (saved as
``Fig_3_predicted_population.pdf``, draft numbering KI-058) for the Long Rod
result: viridis filled contours, 10-200 x 10-40 nm axes, 4 x 3 in figure.
Evidence: every successfully fitted population of the two validation runs (PAPER
FILES and 040424) was drawn this way and compared with the published plot area (300-dpi
page render). Long Rod scores 1 - r = 0.025 on the grey levels and 1 - IoU = 0.034
on the blob footprint; the next sample scores 0.15 / 0.51. Drawing Long Rod with
any other plausible limits (e.g. Fig 1c's 10-200 x 5-40 nm) scores >= 0.14 / 0.40.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import Normalize

from aunr_sma.analysis.overlap import normalize_population
from aunr_sma.config import data_dir
from aunr_sma.core import AbsorptionDeconvolution
from aunr_sma.plotting.style import scientific_formatter, set_tick_fontsize
from aunr_sma.results import DeconvolutionOutput

__all__ = [
    "FIG4AC_EXAMPLES",
    "FIG4GH_EXAMPLES",
    "FIG4I_RESULT",
    "LITERATURE_DIR",
    "fig4ac_example_spectra",
    "fig4gh_refit",
    "fit_trajectories",
    "plot_edge_cutoff",
    "plot_example_spectrum",
    "plot_fit_trajectories",
    "plot_overlap_bars",
    "plot_population_density",
]

#: Literature spectra folder (dataset-relative).
LITERATURE_DIR = Path("All Spectra Corrected 11_23")

#: Fig 4a and 4c: raw literature spectra v0 picked by position in an unsorted glob
#: (``Test_spectra[6]`` and ``[0]``, resolved to names by the audit A5).
FIG4AC_EXAMPLES: dict[str, dict[str, Any]] = {
    "4a": {"name": "Chang_2018_Figure_3_Pink", "title": "Incomplete Spectrum", "vline": None},
    "4c": {"name": "Chang_2018_Figure_2_Blue", "title": "Peak Bluer Than 795 nm", "vline": 795},
}

#: Fig 4g and 4h: spectra re-fitted with ``store_fits=True`` (AuNR_SMA cells 30 and 24;
#: ``Test_spectra[74]`` and ``[79]``).
FIG4GH_EXAMPLES: dict[str, dict[str, str]] = {
    "4g": {"name": "Katherinne_Requejo_2018_Figure_3B_Blue", "title": "Multiple Stable Fits"},
    "4h": {"name": "Katherinne_Requejo_2018_Figure_6_Red", "title": "One Stable Fit"},
}

#: Fig 4i: stored result whose predicted population best matches the published panel
#: (dataset-relative; the 040424 re-run of the same spectrum is indistinguishable).
FIG4I_RESULT = (
    Path("PAPER FILES 790 nm on processed") / "790 nm on with true vals" / "Long Rod.joblib"
)


def fig4ac_example_spectra(
    data_root: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fig 4a and 4c: raw literature spectra normalised to their maximum.

    v0 (AuNR_SMA cells 70-73) built ``Absorption_decon(path, pick_longitudinal=True,
    smoothing_parameters=[51, 3], min_longitudinal_threshold=0.001)`` and plotted
    ``inputted_intens / max(inputted_intens)`` against ``inputted_wavelengths``.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (:func:`aunr_sma.config.data_dir`).

    Returns
    -------
    dict
        ``{'4a' | '4c': {'name', 'title', 'vline', 'wavelengths', 'absorbance'}}``,
        the same layout as :func:`aunr_sma.analysis.figure_data.fig4_example_spectra`.

    Examples
    --------
    .. code-block:: python

        panels = fig4ac_example_spectra()
        plot_example_spectrum(panels["4a"])
    """
    root = data_dir(data_root)
    panels = {}
    for panel, spec in FIG4AC_EXAMPLES.items():
        decon = AbsorptionDeconvolution(
            root / LITERATURE_DIR / f"{spec['name']}.csv",
            smoothing_parameters=[51, 3],
            pick_longitudinal=True,
            min_longitudinal_threshold=0.001,
        )
        absorbance = np.asarray(decon.spectrum.input_absorbance)
        panels[panel] = {
            **spec,
            "wavelengths": np.asarray(decon.spectrum.input_wavelengths),
            "absorbance": absorbance / max(absorbance),
        }
    return panels


def plot_example_spectrum(panel: Mapping[str, Any], ax: Axes | None = None) -> Axes:
    """One Fig 4a-f panel: a normalised spectrum with an optional cutoff line.

    Parameters
    ----------
    panel : mapping
        ``'wavelengths'``, ``'absorbance'``, ``'title'`` and ``'vline'`` (nm or
        ``None``), from :func:`fig4ac_example_spectra` or
        :func:`aunr_sma.analysis.figure_data.fig4_example_spectra`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 3.5 x 3 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.figure_data import fig4_example_spectra

        plot_example_spectrum(fig4_example_spectra()["4d"])
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.plot(panel["wavelengths"], panel["absorbance"], linewidth=3, color="k")
    if panel["vline"] is not None:
        ax.vlines(panel["vline"], 0, 1, linestyle="--", label="Cutoff", linewidth=3, color="r")
    ax.set_title(panel["title"], fontsize=20)
    ax.set_xlabel("Wavelength (nm)", fontsize=20)
    ax.set_ylabel("Absorbance", fontsize=20)
    ax.set_xlim([350, 1350])
    ax.set_xticks([400, 800, 1200])
    set_tick_fontsize(ax, 20)
    return ax


def fig4gh_refit(name: str, data_root: str | os.PathLike[str] | None = None) -> DeconvolutionOutput:
    """Re-fit one Fig 4g/h spectrum recording every model evaluation (AuNR_SMA cells 24/30).

    Runs ``AbsorptionDeconvolution(csv, smoothing_parameters=(51, 3),
    blue_edge_location=650).fit_frontend('len_dia_correlation',
    simulation_baseline=True, rebaseline_spectrum=True, store_fits=True)``.
    Takes 15-40 s.

    Parameters
    ----------
    name : str
        Spectrum name in ``All Spectra Corrected 11_23`` (see :data:`FIG4GH_EXAMPLES`).
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    DeconvolutionOutput
        Fit result with per-evaluation traces in
        ``fit_results['len_dia_correlation'][0][1][k][6]``.

    Examples
    --------
    .. code-block:: python

        output = fig4gh_refit("Katherinne_Requejo_2018_Figure_6_Red")
        trajectories = fit_trajectories(output)
    """
    decon = AbsorptionDeconvolution(
        data_dir(data_root) / LITERATURE_DIR / f"{name}.csv",
        smoothing_parameters=(51, 3),
        blue_edge_location=650,
    )
    return decon.fit_frontend(
        "len_dia_correlation",
        simulation_baseline=True,
        rebaseline_spectrum=True,
        store_fits=True,
    )


def fit_trajectories(
    output: DeconvolutionOutput,
    fit_type: str = "len_dia_correlation",
    positions: Sequence[int] = (1, 4, 7),
) -> list[np.ndarray]:
    """Mean length at every model evaluation of three accepted start points (Fig 4g/h).

    v0 cells 26-28 / 31-33 read ``fit_results[fit_type][0][1][k][6][i][0]`` for
    ``k`` = 1, 4, 7: positions in the list of *accepted* start points, so a
    rejected start shifts which initial guesses are shown (KI-035).

    Parameters
    ----------
    output : DeconvolutionOutput
        Fit run with ``store_fits=True`` (:func:`fig4gh_refit`).
    fit_type : str, default ``'len_dia_correlation'``
        Fit whose traces to read (only this model records traces).
    positions : sequence of int, default (1, 4, 7)
        Positions in the accepted-fit list.

    Returns
    -------
    list of numpy.ndarray
        One mean-length trajectory per position (finite-difference probes included).

    Examples
    --------
    .. code-block:: python

        trajectories = fit_trajectories(fig4gh_refit("Katherinne_Requejo_2018_Figure_6_Red"))
    """
    fits = output.fit_results[fit_type][0][1]
    return [np.array([row[0] for row in fits[k][6]], dtype=float) for k in positions]


def plot_fit_trajectories(
    trajectories: Sequence[np.ndarray], title: str, ax: Axes | None = None
) -> Axes:
    """Fig 4g/h: predicted mean length versus model evaluation for three start points.

    Parameters
    ----------
    trajectories : sequence of numpy.ndarray
        From :func:`fit_trajectories`.
    title : str
        ``'Multiple Stable Fits'`` (4g) or ``'One Stable Fit'`` (4h).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 3 x 2.5 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Notes
    -----
    The traces include SciPy's finite-difference probes, so their length and
    spikes depend on the SciPy version: compare shapes, not pixels (KI-035).
    The published x label is "Fitting Progress" without ticks (KI-070).

    Examples
    --------
    .. code-block:: python

        plot_fit_trajectories(trajectories, "One Stable Fit")
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3.0, 2.5))
    for lengths in trajectories:
        ax.plot(np.arange(len(lengths)), lengths, linewidth=3)
    set_tick_fontsize(ax, 16)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel("Step", fontsize=16)
    ax.set_ylabel("Predicted Length", fontsize=16)
    return ax


def plot_population_density(
    lengths: np.ndarray,
    diameters: np.ndarray,
    population: np.ndarray,
    ax: Axes | None = None,
) -> tuple[Axes, Colorbar]:
    """Fig 4i (best match): a predicted population as v0 ``calculate_overlap`` drew it.

    The population is normalised to sum 1 and drawn as filled contours with
    matplotlib's default (viridis) colour map on 10-200 x 10-40 nm axes, with
    v0's scientific colour-bar format.

    Parameters
    ----------
    lengths, diameters : numpy.ndarray
        Grid axes (10-500 and 5-50 nm).
    population : numpy.ndarray
        ``(46, 491)`` population, e.g. ``fit_results[key][0][0][0]``.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 4 x 3 in figure is created when omitted.

    Returns
    -------
    tuple
        The axes and the colour bar.

    Notes
    -----
    v0 normalised by a row-wise running sum; :func:`normalize_population` sums
    element by element (differences ~1e-16, invisible in a contour plot).

    Examples
    --------
    .. code-block:: python

        result = legacy.load(data_dir() / FIG4I_RESULT)
        plot_population_density(result.lengths, result.diameters, result.best_fit()[0])
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.0, 3.0))
    mesh = ax.contourf(lengths, diameters, normalize_population(population), cmap="viridis")
    ax.set_ylim(10, 40)
    ax.set_xlim(10, 200)
    ax.set_xlabel("Lengths (nm)", fontsize=20)
    ax.set_ylabel("Diameters (nm)", fontsize=20)
    ax.set_yticks([15, 25, 35])
    set_tick_fontsize(ax, 18)
    ax.set_title("Predicted Population", fontsize=20)
    colorbar = ax.figure.colorbar(mesh, ax=ax, format=scientific_formatter())
    colorbar.ax.tick_params(labelsize=14)
    return ax, colorbar


def plot_edge_cutoff(frame: pd.DataFrame, ax: Axes | None = None) -> tuple[Axes, Colorbar]:
    """Fig 4j: mean overlap per tested cutoff, bars coloured by the number of fits.

    Parameters
    ----------
    frame : pandas.DataFrame
        :func:`aunr_sma.analysis.figure_data.fig4j_edge_cutoff` (``cutoff``,
        ``mean_variable``, ``n_variable``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 3.5 x 2.5 in figure is created when omitted.

    Returns
    -------
    tuple
        The axes and the colour bar.

    Examples
    --------
    .. code-block:: python

        frame = fig4j_edge_cutoff(data_dir() / "Edge_cutoff_data" / "edge_cutoff_data")
        plot_edge_cutoff(frame)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 2.5))
    counts = frame["n_variable"].to_numpy()
    cmap = plt.get_cmap("viridis")
    colors = cmap([count / max(counts) for count in counts])
    mappable = ScalarMappable(cmap=cmap, norm=Normalize(0, max(counts)))
    mappable.set_array([])
    colorbar = ax.figure.colorbar(mappable, ax=ax)
    colorbar.set_label("Num Spectra Fit", fontsize=14, rotation=270, labelpad=25)
    colorbar.ax.tick_params(labelsize=14)
    ax.set_title("Mean Overlap vs Cutoff", fontsize=14)
    ax.bar(frame["cutoff"], frame["mean_variable"], width=5, color=colors)
    ax.set_ylabel("Average Overlap", fontsize=14, color="k")
    ax.set_xlabel("Cutoff Wavelength (nm)", fontsize=14)
    ax.tick_params(labelcolor="k", labelsize=14)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    return ax, colorbar


def plot_overlap_bars(
    heights: Sequence[float], labels: Sequence[str], title: str, ax: Axes | None = None
) -> Axes:
    """Fig 4k/4l: average overlap of two groups (flowchart cells 23 and 24).

    Parameters
    ----------
    heights : sequence of float
        Bar heights, e.g. ``[bars['blue'], bars['red']]`` from
        :func:`aunr_sma.analysis.figure_data.fig4k_cutoff_type`.
    labels : sequence of str
        Tick labels (``['Blue Cutoff', 'Red Cutoff']``, ``['One Fit', 'Multiple Fits']``).
    title : str
        ``'Overlap Method'`` (4k) or ``'Overlap Less Flexible'`` (4l).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 3.5 x 2.6 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    .. code-block:: python

        bars = fig4k_cutoff_type()
        labels = ["Blue Cutoff", "Red Cutoff"]
        plot_overlap_bars([bars["blue"], bars["red"]], labels, "Overlap Method")
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(3.5, 2.6))
    ax.set_title(title, fontsize=20)
    ax.bar(list(labels), list(heights), width=0.5)
    ax.set_ylabel("Average Overlap", fontsize=18, color="k")
    ax.tick_params(axis="y", labelcolor="k", labelsize=18)
    ax.tick_params(axis="x", labelcolor="k", labelsize=16)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    return ax
