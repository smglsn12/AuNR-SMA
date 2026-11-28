"""Figure 2: accuracy of the SMA on the validation set.

Each function reproduces the plotting code v0 ran for one panel (figure size,
font sizes, limits, colours). The published panels were then trimmed by hand
(titles and some tick labels removed or renamed, KNOWN_ISSUES KI-070); those
edits are not reproduced, except by :func:`style_sample_spectrum_as_published`
and :func:`style_size_distributions_as_published`, which restyle Fig 2a-d like
the paper (the same drawing functions also make SI Figure S1a-d).

==============  ==========================================  ================================
Panel           Function                                    v0 plotting code
==============  ==========================================  ================================
Fig 2a          :func:`plot_sample_spectrum`                Figure 1 nb cell 11
Fig 2b-d        :func:`plot_size_distributions`             ``plot_all_distributions``
Fig 2e-h        :func:`plot_parity`                         ``test_spectra_fit.r_squared``
Fig 2i          :func:`plot_overlap_histogram`              ``visualize_overlaps``
==============  ==========================================  ================================

The data come from :mod:`aunr_sma.analysis.figure_data` (Fig 2b-i) and
:func:`aunr_sma.plotting.fig1.sample_spectrum` (Fig 2a).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.axes import Axes

from aunr_sma.analysis.figure_data import HistogramData, OverlapHistogram
from aunr_sma.plotting.style import (
    ASPECT_RATIO_COLOR,
    DIAMETER_COLOR,
    HIGH_THROUGHPUT_COLOR,
    LENGTH_COLOR,
    LITERATURE_COLOR,
    new_axes,
    set_tick_fontsize,
)

__all__ = [
    "FIG2BD_PUBLISHED_XTICKS",
    "PARITY_STYLE",
    "SIZE_DISTRIBUTION_STYLE",
    "plot_overlap_histogram",
    "plot_parity",
    "plot_sample_spectrum",
    "plot_size_distribution",
    "plot_size_distributions",
    "style_sample_spectrum_as_published",
    "style_size_distributions_as_published",
]

#: Fig 2b-d: colour and y ticks per panel (v0 ``plot_all_distributions``).
SIZE_DISTRIBUTION_STYLE: dict[str, dict[str, Any]] = {
    "Length": {"color": LENGTH_COLOR, "yticks": [0.00, 0.01, 0.02, 0.03]},
    "Diameter": {"color": DIAMETER_COLOR, "yticks": [0.00, 0.04, 0.08, 0.12]},
    "Aspect Ratio": {"color": ASPECT_RATIO_COLOR, "yticks": [0.0, 0.2, 0.4]},
}

#: Fig 2b-d x tick positions as published (v0's aspect-ratio panel had a tick every 2.5).
FIG2BD_PUBLISHED_XTICKS: dict[str, list[float]] = {
    "Length": [0, 100, 200],
    "Diameter": [0, 20, 40],
    "Aspect Ratio": [2.5, 7.5, 12.5],
}

# Text size (pt) of the published labels and tick labels on v0's figure sizes: the paper
# re-set all Fig 2a-d text at one size, about 1.6 times v0's on the 7 x 6 in Fig 2a and
# 1.2 times on the 3 x 3 in Fig 2b-d.
_FIG2A_PUBLISHED_FONTSIZE = 38
_FIG2BD_PUBLISHED_FONTSIZE = 20

#: Fig 2e-h: identity-line grid, axis limits and axis label per v0 parameter code
#: (``test_spectra_fit.r_squared``).
PARITY_STYLE: dict[str, dict[str, Any]] = {
    "len_mean": {"grid": np.arange(20, 140, 1), "limits": (20, 135), "label": r"$\tilde{L}$"},
    "len_std": {"grid": np.arange(2, 27, 1), "limits": (2, 26), "label": "\u03c3L"},
    "ar_mean": {"grid": np.arange(2.5, 9.5, 1), "limits": (2.5, 8), "label": r"$\tilde{AR}$"},
    "ar_std": {"grid": np.arange(0.3, 10, 1), "limits": (0.3, 1.55), "label": "\u03c3AR"},
}


def plot_sample_spectrum(
    wavelengths: Sequence[float] | np.ndarray,
    absorbance: Sequence[float] | np.ndarray,
    ax: Axes | None = None,
) -> Axes:
    """Fig 2a: the Long Rod sample spectrum (Figure 1 notebook cell 11).

    Parameters
    ----------
    wavelengths, absorbance : array-like
        Baselined and normalised spectrum, e.g. from
        :func:`aunr_sma.plotting.fig1.sample_spectrum`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 7 x 6 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Notes
    -----
    The published panel has no title, y label or y tick labels (removed after
    export, KI-070).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.plotting.fig1 import sample_spectrum
        from aunr_sma.plotting.fig2 import plot_sample_spectrum

        ax = plot_sample_spectrum(*sample_spectrum("data/Long Rod.csv"))
    """
    ax = new_axes(ax, (7.0, 6.0))
    ax.plot(wavelengths, absorbance, "k", linewidth=5, label="AuNR Sample")
    ax.set_title("Sample Spectrum", fontsize=24)
    ax.set_xlabel("Wavelength (nm)", fontsize=24)
    ax.set_ylabel("Absorbance", fontsize=24)
    ax.set_xticks([600, 900, 1200])
    ax.set_yticks([0.2, 0.6, 1])
    ax.tick_params(labelsize=22)
    ax.set_xlim([390, 1310])
    return ax


def plot_size_distribution(
    histogram: HistogramData,
    x: np.ndarray,
    pdf: np.ndarray,
    label: str,
    color: str,
    yticks: Sequence[float],
    ax: Axes | None = None,
) -> Axes:
    """One Fig 2b-d panel: TEM histogram with the fitted normal (v0 ``plot_distributions``).

    Parameters
    ----------
    histogram : HistogramData
        TEM sizes and their density histogram.
    x, pdf : numpy.ndarray
        Normal density curve of the fitted mean and SD.
    label : str
        ``'Length'``, ``'Diameter'`` or ``'Aspect Ratio'`` (title and x label).
    color : str
        Curve colour.
    yticks : sequence of float
        y tick positions (hard-coded per panel in v0).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 3 x 3 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    .. code-block:: python

        panel = fig2_size_distributions()["Length"]
        plot_size_distribution(
            panel["histogram"], panel["x"], panel["pdf"], "Length", "red", [0, 0.01, 0.02, 0.03]
        )
    """
    ax = new_axes(ax, (3.0, 3.0))
    # Same bars as v0's plt.hist(sizes, bins=20, density=True).
    ax.hist(
        histogram.values, bins=histogram.edges, density=True, color="grey", label="TEM Analysis"
    )
    ax.plot(x, pdf, linewidth=3, color=color, label="Fitted Distribution")
    ax.set_yticks(yticks)
    # v0 appended " (nm)" to every label, the aspect ratio included (KI-059).
    ax.set_xlabel(label + " (nm)", fontsize=18)
    ax.set_ylabel("Proportion", fontsize=18)
    ax.set_title(label + " Distribution", fontsize=18)
    set_tick_fontsize(ax, 16)
    return ax


def plot_size_distributions(
    panels: Mapping[str, Mapping[str, Any]], axes: Sequence[Axes] | None = None
) -> list[Axes]:
    """Fig 2b-d: length, diameter and aspect-ratio panels of the Long Rod sample.

    Parameters
    ----------
    panels : mapping
        Output of :func:`aunr_sma.analysis.figure_data.fig2_size_distributions`.
    axes : sequence of matplotlib.axes.Axes, optional
        Three axes; three 3 x 3 in figures are created when omitted (v0 drew
        each panel as its own figure).

    Returns
    -------
    list of matplotlib.axes.Axes
        Length, diameter and aspect-ratio axes.

    Notes
    -----
    The published panels have no titles or y tick labels and the aspect ratio
    is labelled without "(nm)" (edited after export, KI-070).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.figure_data import fig2_size_distributions

        plot_size_distributions(fig2_size_distributions())
    """
    drawn = []
    for i, (label, style) in enumerate(SIZE_DISTRIBUTION_STYLE.items()):
        panel = panels[label]
        drawn.append(
            plot_size_distribution(
                panel["histogram"],
                panel["x"],
                panel["pdf"],
                label,
                style["color"],
                style["yticks"],
                ax=None if axes is None else axes[i],
            )
        )
    return drawn


def plot_parity(panel: Mapping[str, Any], ax: Axes | None = None) -> Axes:
    """One Fig 2e-h panel: predicted versus true statistic (v0 ``r_squared``).

    Parameters
    ----------
    panel : mapping
        One entry of :func:`aunr_sma.analysis.figure_data.fig2_parity`
        (``'parameter'`` and ``'points'``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 7 x 6 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Notes
    -----
    The published panels were restyled after export (titles such as
    "μLength", axis labels "True (nm)"/"Predicted (nm)", one shared legend;
    KI-070).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.figure_data import fig2_parity

        plot_parity(fig2_parity()["2e"])
    """
    ax = new_axes(ax, (7.0, 6.0))
    style = PARITY_STYLE[panel["parameter"]]
    ht_true, ht_predicted = panel["points"]["HT"]
    lit_true, lit_predicted = panel["points"]["literature"]
    ax.scatter(ht_true, ht_predicted, label="High Throughput", s=50, color=HIGH_THROUGHPUT_COLOR)
    ax.scatter(lit_true, lit_predicted, label="Literature", s=50, color=LITERATURE_COLOR)
    grid = style["grid"]
    ax.plot(grid, grid, color="k", linewidth=3)
    ax.plot(grid, grid * 1.2, color="k", linestyle="--", label="20% error", linewidth=3)
    ax.plot(grid, grid * 0.8, color="k", linestyle="--", linewidth=3)
    ax.set_xlim(style["limits"])
    ax.set_ylim(style["limits"])
    ax.set_xlabel("True " + style["label"], fontsize=26)
    ax.set_ylabel("Predicted " + style["label"], fontsize=26)
    set_tick_fontsize(ax, 24)
    ax.legend(fontsize=16)
    return ax


def plot_overlap_histogram(
    histogram: OverlapHistogram, title: str = " ", ax: Axes | None = None
) -> Axes:
    """Fig 2i: histogram of the overlaps with the mean marked (v0 ``visualize_overlaps``).

    Parameters
    ----------
    histogram : OverlapHistogram
        Output of :func:`aunr_sma.analysis.figure_data.fig2i_overlaps`.
    title : str, default ``' '``
        Panel title (AuNR_SMA cell 64 passed ``' '``; the flowchart notebook,
        whose output is the published panel, passed ``'All Fits No Uncertian'``).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 7 x 6 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.analysis.figure_data import fig2i_overlaps

        plot_overlap_histogram(fig2i_overlaps("published"))
    """
    ax = new_axes(ax, (7.0, 6.0))
    # Same bars as v0's plt.hist(overlaps, bins=15).
    edges = np.asarray(histogram.edges)
    ax.hist(edges[:-1], bins=edges, weights=np.asarray(histogram.counts))
    # v0 drew the mean line from 0 to 5 whatever the bar heights.
    ax.vlines(
        histogram.summary.mean,
        0,
        5,
        color="red",
        linestyles="--",
        label="Mean Overlap",
        linewidth=3,
    )
    ax.legend(fontsize=20)
    ax.set_title(title, fontsize=30)
    ax.set_xlabel("Overlap", fontsize=26)
    ax.set_ylabel("Count", fontsize=26)
    set_tick_fontsize(ax, 26)
    return ax


def _remove_y_axis_text(ax: Axes) -> None:
    # The paper removed the title, the y label and the y ticks of every Fig 2a-d panel.
    ax.set_title("")
    ax.set_ylabel("")
    ax.set_yticks([])


def style_sample_spectrum_as_published(ax: Axes) -> Axes:
    """Restyle a :func:`plot_sample_spectrum` panel like the published Fig 2a.

    The paper removed the title, the y label and the y ticks after export and set
    the x label and tick labels about 1.6 times larger (KI-070). The x ticks
    (600, 900, 1200), the curve and the limits are v0's.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes drawn by :func:`plot_sample_spectrum`.

    Returns
    -------
    matplotlib.axes.Axes
        The restyled axes.

    Examples
    --------
    .. code-block:: python

        style_sample_spectrum_as_published(plot_sample_spectrum(wavelengths, absorbance))
    """
    _remove_y_axis_text(ax)
    ax.xaxis.label.set_fontsize(_FIG2A_PUBLISHED_FONTSIZE)
    ax.tick_params(labelsize=_FIG2A_PUBLISHED_FONTSIZE)
    return ax


def style_size_distributions_as_published(axes: Sequence[Axes]) -> list[Axes]:
    """Restyle the :func:`plot_size_distributions` panels like the published Fig 2b-d.

    The paper removed the titles, the y labels and the y ticks after export, labelled
    the aspect ratio without v0's "(nm)" (KI-059), kept three x ticks per panel
    (:data:`FIG2BD_PUBLISHED_XTICKS`) and set the text about 1.2 times larger
    (KI-070). The bars, curves and limits are v0's. The legend box of the paper was
    drawn at figure assembly and is not reproduced.

    Parameters
    ----------
    axes : sequence of matplotlib.axes.Axes
        Length, diameter and aspect-ratio axes drawn by
        :func:`plot_size_distributions`.

    Returns
    -------
    list of matplotlib.axes.Axes
        The restyled axes.

    Examples
    --------
    .. code-block:: python

        axes = plot_size_distributions(fig2_size_distributions())
        style_size_distributions_as_published(axes)
    """
    for ax, label in zip(axes, SIZE_DISTRIBUTION_STYLE, strict=True):
        _remove_y_axis_text(ax)
        ax.set_xticks(FIG2BD_PUBLISHED_XTICKS[label])
        ax.set_xlabel(
            label if label == "Aspect Ratio" else f"{label} (nm)",
            fontsize=_FIG2BD_PUBLISHED_FONTSIZE,
        )
        ax.tick_params(labelsize=_FIG2BD_PUBLISHED_FONTSIZE)
    return list(axes)
