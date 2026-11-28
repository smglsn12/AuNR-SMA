"""Figure 3: the three applications.

==============  ==========================================  ==================================
Panel           Function                                    v0 plotting code
==============  ==========================================  ==================================
Fig 3a-d        :func:`plot_synthesis_contour`              AuNR_SMA cells 104/106
                                                            (``twod_synthesis_visualization``)
Fig 3e-h        :func:`plot_ml_parity`                      Application_2_Fig cell 12
Fig 3i-l        :func:`plot_unlabeled_histogram`            AuNR_SMA cells 45, 46, 49, 50
==============  ==========================================  ==================================

Data: :func:`aunr_sma.workflows.application1.fig3_contour_data`,
:func:`aunr_sma.workflows.application2.fig3eh_data` and
:func:`aunr_sma.analysis.figure_data.fig3_unlabeled_histograms`. The column
headers ("Application #1" ...), the shared legend of e-h and the restyled axis
labels of e-h and i-l were added after export (KNOWN_ISSUES KI-070); the
functions draw what v0's code drew, and :func:`style_ml_parity_as_published` and
:func:`style_unlabeled_histogram_as_published` restyle a Fig 3e-h or 3i-l panel like the
published one.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar

from aunr_sma.analysis.figure_data import HistogramData
from aunr_sma.plotting.style import TEST_COLOR, TRAIN_COLOR
from aunr_sma.workflows.application1 import ContourPanel
from aunr_sma.workflows.application2 import ParityData

__all__ = [
    "CONTOUR_LABELS",
    "FIG3EH_PUBLISHED_LABELS",
    "FIG3EH_PUBLISHED_TICKS",
    "FIG3IL_PUBLISHED_LABELS",
    "FIG3IL_PUBLISHED_TICKS",
    "UNLABELED_TITLES",
    "plot_ml_parity",
    "plot_synthesis_contour",
    "plot_unlabeled_histogram",
    "style_ml_parity_as_published",
    "style_unlabeled_histogram_as_published",
]

#: Fig 3a-d colour-bar labels (v0 cell 104, by panel order).
CONTOUR_LABELS: dict[str, str] = {
    "Length Mean": "Predicted " + r"$\tilde{L}$",
    "Length Std": "Predicted " + "\u03c3" + "L",
    "AR Mean": "Predicted " + r"$\tilde{AR}$",
    "AR Std": "Predicted " + "\u03c3" + "AR",
}

#: Fig 3e-h (x label, y label) as published, by output. The published text has uneven
#: spacing ("μL(nm)", "ML  Predicted"), normalised here to single spaces; the y label of
#: panel g is "AR", not "μAR", in the paper.
FIG3EH_PUBLISHED_LABELS: dict[str, tuple[str, str]] = {
    "Predicted Length Mean": ("AuNP-SMA Predicted \u03bcL (nm)", "ML Predicted \u03bcL (nm)"),
    "Predicted Length Std": ("AuNP-SMA Predicted \u03c3L (nm)", "ML Predicted \u03c3L (nm)"),
    "Predicted AR Mean": ("AuNP-SMA Predicted \u03bcAR", "ML Predicted AR"),
    "Predicted AR Std": ("AuNP-SMA Predicted \u03c3AR", "ML Predicted \u03c3AR"),
}

#: Fig 3e-h tick positions (both axes) as published; v0's panel h had a tick every 0.2.
FIG3EH_PUBLISHED_TICKS: dict[str, list[float]] = {
    "Predicted Length Mean": [40, 60, 80],
    "Predicted Length Std": [5, 10, 15],
    "Predicted AR Mean": [3, 4, 5],
    "Predicted AR Std": [0.6, 1.0, 1.4],
}

# Text size (pt) of the published Fig 3e-h labels and tick labels on v0's 6 x 4 in panel:
# the paper re-set them about 1.5 times larger than v0's 16 pt.
_FIG3EH_PUBLISHED_FONTSIZE = 24

#: Fig 3i-l titles v0 gave its histograms (cells 45, 46, 49, 50).
UNLABELED_TITLES: dict[str, str] = {
    "3i": "len means",
    "3j": "len stds",
    "3k": "ar means",
    "3l": "ar stds",
}

#: Fig 3i-l x labels as published, by panel; every published y label is "# Spectra".
FIG3IL_PUBLISHED_LABELS: dict[str, str] = {
    "3i": "\u03bcLength (nm)",
    "3j": "\u03c3Length (nm)",
    "3k": "\u03bcAR",
    "3l": "\u03c3AR",
}

#: Fig 3i-l (x ticks, y ticks) as published, by panel.
FIG3IL_PUBLISHED_TICKS: dict[str, tuple[list[float], list[float]]] = {
    "3i": ([40, 80, 120, 160], [0, 4, 8, 12]),
    "3j": ([5, 15, 25], [0, 5, 10, 15, 20]),
    "3k": ([3, 5, 7], [0, 4, 8, 12]),
    "3l": ([0.4, 0.8, 1.2], [0, 4, 8, 12]),
}


def plot_synthesis_contour(
    panel: ContourPanel, xlabel: bool | None = None, ax: Axes | None = None
) -> tuple[Axes, Colorbar]:
    """One Fig 3a-d panel: predicted statistic over the synthesis conditions.

    v0 ``twod_synthesis_visualization`` (AuNR_SMA cell 104, called in cell 106):
    filled triangulated contours of the predicted value over (HQ / initial NaBH4,
    Ag) with the wells as black dots.

    Parameters
    ----------
    panel : ContourPanel
        One entry of :func:`aunr_sma.workflows.application1.fig3_contour_data`.
    xlabel : bool, optional
        Draw the x label. v0 labelled only its fourth panel (AR SD); the default
        does the same.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 4 x 3 in figure is created when omitted.

    Returns
    -------
    tuple
        The axes and the colour bar.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.application1 import (
            fig3_contour_data,
            stored_predicted_sizes_table,
        )

        for panel in fig3_contour_data(stored_predicted_sizes_table()):
            plot_synthesis_contour(panel)
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(4.0, 3.0))
    # Point order matters: qhull keeps one replicate per site (KI-031, A5-07).
    mesh = ax.tricontourf(
        panel.hq_ratio, panel.silver, panel.values, panel.levels, cmap="viridis", alpha=0.75
    )
    ax.set_ylabel("Ag Concentration", fontsize=16)
    if xlabel if xlabel is not None else panel.parameter == "AR Std":
        ax.set_xlabel("HQ/Initial NaBH4", fontsize=16)
    colorbar = ax.figure.colorbar(mesh, ax=ax, ticks=panel.ticks)
    colorbar.set_label(label=CONTOUR_LABELS[panel.parameter], size=16, weight="bold")
    colorbar.ax.tick_params(labelsize=16)
    ax.scatter(panel.hq_ratio, panel.silver, color="k", s=12)
    # v0 enlarged only the y tick labels; the x ticks keep the default size.
    ax.set_yticks([25, 50, 75])
    ax.tick_params(axis="y", labelsize=16)
    ax.set_ylim(list(panel.silver_limits))
    ax.set_xlim([0, 4])
    return ax, colorbar


def _arial() -> str | None:
    # Application_2_Fig set Arial globally; use it when installed, else matplotlib's default.
    try:
        font_manager.findfont(
            font_manager.FontProperties(family="Arial"), fallback_to_default=False
        )
    except ValueError:
        return None
    return "Arial"


def plot_ml_parity(panel: ParityData, title: str | None = None, ax: Axes | None = None) -> Axes:
    """One Fig 3e-h panel: random-forest prediction versus SMA value.

    v0 Application_2_Fig cell 12 (with cell 0's global font size 16 and Arial
    font, applied here to this panel only). Training points blue, test points
    orange, identity line and +/-20 % lines over the data range.

    Parameters
    ----------
    panel : ParityData
        One entry of :func:`aunr_sma.workflows.application2.fig3eh_data`.
    title : str, optional
        Panel title; v0 used the output column name (default).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; a 6 x 4 in figure is created when omitted (v0 used the
        default size, which the notebook's inline backend set to 6 x 4 in).

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Notes
    -----
    The predicted (y) values match the paper only as closely as the forest
    seeds of :data:`~aunr_sma.workflows.application2.FIG3EH_PUBLISHED_SETTINGS`
    allow (v0 never seeded the shuffle or the forests, KI-039/KI-040). The
    published panels were restyled (labels "AuNP-SMA Predicted μL" / "ML
    Predicted μL", shared legend; KI-070): see
    :func:`style_ml_parity_as_published`.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.application2 import application2_dataset, fig3eh_data

        panels = fig3eh_data(application2_dataset())
        plot_ml_parity(panels[0])
    """
    if ax is None:
        # The v0 outputs are 432 x 288 px at 72 dpi: the inline backend's 6 x 4 in default.
        _, ax = plt.subplots(figsize=(6.0, 4.0))
    font: dict[str, Any] = {"fontsize": 16}
    family = _arial()
    if family is not None:
        font["fontfamily"] = family
        ax.tick_params(labelfontfamily=family)
    ax.tick_params(labelsize=16)
    # Font size 16 everywhere; the title is matplotlib's "large" (1.2 x 16), as in v0.
    ax.set_title(panel.output if title is None else title, **(font | {"fontsize": 19.2}))
    ax.scatter(panel.train_true, panel.train_predicted, label="training", color=TRAIN_COLOR)
    ax.scatter(panel.test_true, panel.test_predicted, label="testing", color=TEST_COLOR)
    ax.set_xlabel("Calculated Values", **font)
    ax.set_ylabel("Predicted Values", **font)
    # v0: range over [y_test, y_train, pred_test, pred_train].
    series = (panel.test_true, panel.train_true, panel.test_predicted, panel.train_predicted)
    max_value = max(max(values) for values in series)
    min_value = min(min(values) for values in series)
    grid = np.linspace(min_value, max_value, 10)
    ax.plot(grid, 1.2 * grid, color="k", linestyle="--", label="20% error")
    legend_font = {"size": 16} | ({"family": family} if family else {})
    ax.legend(prop=legend_font)
    ax.plot(grid, grid, color="k")
    ax.plot(grid, 0.8 * grid, color="k", linestyle="--")
    ax.set_xlim(min_value, max_value)
    ax.set_ylim(min_value, max_value)
    return ax


def style_ml_parity_as_published(ax: Axes, output: str) -> Axes:
    """Restyle a :func:`plot_ml_parity` panel like the published Fig 3e-h panel.

    The paper replaced v0's text after export (KI-070): no title and no legend
    (the paper has one legend for the column, drawn at assembly), the axis labels
    of :data:`FIG3EH_PUBLISHED_LABELS`, the ticks of
    :data:`FIG3EH_PUBLISHED_TICKS`, and labels and tick labels about 1.5 times
    v0's size. The font family stays as drawn (the paper's labels are set in
    another sans-serif typeface). The data, lines and limits are unchanged.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes drawn by :func:`plot_ml_parity`.
    output : str
        The panel's output column, e.g. ``'Predicted Length Mean'`` (panel e).

    Returns
    -------
    matplotlib.axes.Axes
        The restyled axes.

    Examples
    --------
    .. code-block:: python

        panel = fig3eh_data(application2_dataset())[0]
        style_ml_parity_as_published(plot_ml_parity(panel), panel.output)
    """
    xlabel, ylabel = FIG3EH_PUBLISHED_LABELS[output]
    ax.set_title("")
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    # Relabelling keeps the label's font family (Arial when v0's font is installed).
    ax.set_xlabel(xlabel, fontsize=_FIG3EH_PUBLISHED_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=_FIG3EH_PUBLISHED_FONTSIZE)
    ticks = FIG3EH_PUBLISHED_TICKS[output]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.tick_params(labelsize=_FIG3EH_PUBLISHED_FONTSIZE)
    return ax


def plot_unlabeled_histogram(
    histogram: HistogramData, title: str = "", ax: Axes | None = None
) -> Axes:
    """One Fig 3i-l panel: distribution of a size statistic over the unlabeled spectra.

    Parameters
    ----------
    histogram : HistogramData
        One panel of :func:`aunr_sma.analysis.figure_data.fig3_unlabeled_histograms`.
    title : str, optional
        v0's title (:data:`UNLABELED_TITLES`).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on; an 8 x 7 in figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
        The axes drawn on.

    Notes
    -----
    The published panels carry axis labels ("# Spectra", "μLength (nm)", ...)
    added after export (KI-070).

    Examples
    --------
    .. code-block:: python

        data = fig3_unlabeled_histograms()
        plot_unlabeled_histogram(data["3i"], UNLABELED_TITLES["3i"])
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 7.0))
    # Same bars as v0's plt.hist(values, bins=edges).
    ax.hist(histogram.values, bins=histogram.edges)
    ax.set_title(title)
    return ax


def style_unlabeled_histogram_as_published(ax: Axes, panel: str) -> Axes:
    """Restyle a :func:`plot_unlabeled_histogram` panel like the published Fig 3i-l panel.

    The paper replaced v0's text after export (KI-070): no title, "# Spectra" on the
    y axis, the x labels of :data:`FIG3IL_PUBLISHED_LABELS`, the ticks of
    :data:`FIG3IL_PUBLISHED_TICKS`, and labels and tick labels the size of the
    published Fig 3e-h text. The bars and limits are unchanged. The published i-l axes
    are about 1.2 times as wide as tall; a row of four panels on a 17.2 x 3.7 in figure
    gives that shape.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes drawn by :func:`plot_unlabeled_histogram`.
    panel : str
        ``'3i'``, ``'3j'``, ``'3k'`` or ``'3l'``.

    Returns
    -------
    matplotlib.axes.Axes
        The restyled axes.

    Examples
    --------
    .. code-block:: python

        data = fig3_unlabeled_histograms()
        style_unlabeled_histogram_as_published(plot_unlabeled_histogram(data["3i"]), "3i")
    """
    ax.set_title("")
    # The published i-l text is the size of the e-h text in the same figure.
    ax.set_xlabel(FIG3IL_PUBLISHED_LABELS[panel], fontsize=_FIG3EH_PUBLISHED_FONTSIZE)
    ax.set_ylabel("# Spectra", fontsize=_FIG3EH_PUBLISHED_FONTSIZE)
    xticks, yticks = FIG3IL_PUBLISHED_TICKS[panel]
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.tick_params(labelsize=_FIG3EH_PUBLISHED_FONTSIZE)
    return ax
