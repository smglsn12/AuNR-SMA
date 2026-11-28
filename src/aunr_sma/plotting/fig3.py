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
functions draw what v0's code drew.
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
    "UNLABELED_TITLES",
    "plot_ml_parity",
    "plot_synthesis_contour",
    "plot_unlabeled_histogram",
]

#: Fig 3a-d colour-bar labels (v0 cell 104, by panel order).
CONTOUR_LABELS: dict[str, str] = {
    "Length Mean": "Predicted " + r"$\tilde{L}$",
    "Length Std": "Predicted " + "\u03c3" + "L",
    "AR Mean": "Predicted " + r"$\tilde{AR}$",
    "AR Std": "Predicted " + "\u03c3" + "AR",
}

#: Fig 3i-l titles v0 gave its histograms (cells 45, 46, 49, 50).
UNLABELED_TITLES: dict[str, str] = {
    "3i": "len means",
    "3j": "len stds",
    "3k": "ar means",
    "3l": "ar stds",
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
    The predicted (y) values cannot match the paper exactly: v0 never seeded
    the shuffle or the forests (KI-039/KI-040). The published panels were
    restyled (labels "AuNP-SMA Predicted μL" / "ML Predicted μL", shared legend;
    KI-070).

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
