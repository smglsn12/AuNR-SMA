"""Supporting Information figures S1-S6 and S9.

Each function reproduces the v0 plotting code of its panel (figure size, font sizes,
line widths, colours, limits), draws on the axes it is given (or on a new figure of
v0's size) and returns the matplotlib objects. The numbers come from
:mod:`aunr_sma.analysis.figure_data`, :mod:`aunr_sma.analysis.si_extra` and
:mod:`aunr_sma.workflows`.

==========  =================================  ==========================================
SI item     Function                           v0 plotting code
==========  =================================  ==========================================
S1a-d       the Fig 2a-d panels of :mod:`aunr_sma.plotting.fig2` (same data and v0 code)
S1e-g, S2   :func:`plot_population`            ``calc_overlap_from_lit(show_plot=True)``
S2          :func:`plot_si_s2`                 three rows of :func:`plot_population`
S3          :func:`plot_si_s3`                 Edge-cutoff notebook cells 14-15
S4          :func:`plot_si_s4`                 none (rebuilt from the published panel)
S5          :func:`plot_si_s5`                 NaBH4_in_diglyme_experiments_2 cell 12
S6          :func:`plot_si_s6`                 NaBH4_in_diglyme_experiments cell 14
S9          :func:`plot_si_s9`                 HT validation notebook cells 7-8
==========  =================================  ==========================================
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.figure import Figure

from aunr_sma.analysis.figure_data import (
    S1_S2_LIMITS,
    S3_LIMITS,
    OverlapIllustration,
)
from aunr_sma.analysis.si_extra import SpectrumComparison
from aunr_sma.plotting.style import (
    new_axes,
    scientific_formatter,
    set_tick_fontsize,
)
from aunr_sma.workflows.ht_validation import ReagentSlices
from aunr_sma.workflows.nabh4 import Trace

__all__ = [
    "S9_COLORS",
    "plot_population",
    "plot_si_s2",
    "plot_si_s3",
    "plot_si_s4",
    "plot_si_s5",
    "plot_si_s6",
    "plot_si_s9",
]

#: SI S9 colours: seaborn ``color_palette("Spectral", 9)`` reversed (v0 HT validation
#: cell 7), i.e. the colormap sampled at 9 interior points of 11, RGB only.
S9_COLORS: np.ndarray = plt.colormaps["Spectral"](np.linspace(0, 1, 11)[1:-1])[::-1, :3]

#: Titles of the three SI S3 panels (the measured-population panel v0 also drew is not
#: in the figure).
_S3_PANELS: tuple[tuple[str, str], ...] = (
    ("predicted", "Predicted Population"),
    ("truth", "Measured Population Projected"),
    ("overlap_matrix", "Overlap Matrix"),
)


#: Size (in) of one population panel in a multi-panel figure: room for the labels and
#: colour bar around an axes box of v0's size.
_CELL_IN: tuple[float, float] = (5.8, 3.7)
#: Axes box (left, bottom, width, height; in) inside a cell. Width and height are the
#: default subplot box of v0's 4 x 3 in figure (0.775 x 4, 0.77 x 3), so tick spacing
#: and the colour bar (taken from the axes, as ``plt.colorbar`` did) come out as in v0.
_AXES_IN: tuple[float, float, float, float] = (1.15, 0.8, 0.775 * 4.0, 0.77 * 3.0)


def _panel_grid(nrows: int, ncols: int, extra_height: float = 0.0) -> tuple[Figure, np.ndarray]:
    """Create a figure of ``nrows x ncols`` population panels with v0's axes size.

    ``extra_height`` (in) is left free above each row (for the S3 tables).
    """
    cell_w, cell_h = _CELL_IN[0], _CELL_IN[1] + extra_height
    fig_w, fig_h = ncols * cell_w, nrows * cell_h
    fig = plt.figure(figsize=(fig_w, fig_h))
    left, bottom, width, height = _AXES_IN
    axes = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            x0, y0 = c * cell_w + left, (nrows - 1 - r) * cell_h + bottom
            axes[r, c] = fig.add_axes((x0 / fig_w, y0 / fig_h, width / fig_w, height / fig_h))
    return fig, axes


def plot_population(
    lengths: np.ndarray,
    diameters: np.ndarray,
    matrix: np.ndarray,
    title: str,
    *,
    limits: Mapping[str, tuple[float, float]] = S1_S2_LIMITS,
    ax: Axes | None = None,
) -> tuple[Axes, Colorbar]:
    """Draw one length x diameter population as v0's overlap illustration did.

    v0: ``calc_overlap_from_lit(show_plot=True)``: filled contours with matplotlib's
    automatic levels, viridis, a colour bar in ``a.bc x 10^n`` format.

    Parameters
    ----------
    lengths, diameters : numpy.ndarray
        Axis values (10-500 nm, 5-50 nm).
    matrix : numpy.ndarray
        ``(len(diameters), len(lengths))`` population.
    title : str
        Panel title, e.g. ``'Predicted Population'``.
    limits : mapping, default :data:`~aunr_sma.analysis.figure_data.S1_S2_LIMITS`
        ``{'xlim': ..., 'ylim': ...}``: 10-200 x 5-40 nm for S1/S2, 10-80 x 5-20 nm
        (:data:`~aunr_sma.analysis.figure_data.S3_LIMITS`) for S3.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 4 x 3 in figure, as in v0).

    Returns
    -------
    tuple
        ``(axes, colorbar)``.

    Examples
    --------
    .. code-block:: python

        s1 = si_s1_overlap_illustration()
        plot_population(s1.lengths, s1.diameters, s1.overlap.overlap_matrix, "Overlap Matrix")
    """
    ax = new_axes(ax, (4.0, 3.0))
    mesh = ax.contourf(lengths, diameters, matrix)
    ax.set_yticks([5, 15, 25, 35])
    ax.set_ylim(*limits["ylim"])
    ax.set_xlim(*limits["xlim"])
    ax.set_xlabel("Lengths (nm)", fontsize=20)
    ax.set_ylabel("Diameters (nm)", fontsize=20)
    set_tick_fontsize(ax, 18)
    ax.set_title(title, fontsize=20)
    colorbar = ax.figure.colorbar(mesh, ax=ax, format=scientific_formatter())
    colorbar.ax.tick_params(labelsize=14)
    return ax, colorbar


def plot_si_s2(rows: Sequence[OverlapIllustration]) -> Figure:
    """SI S2: measured TEM populations (left) and their projected normals (right).

    v0 drew each panel on its own 4 x 3 in figure; here every panel keeps that axes
    size, so tick spacing, contour levels and font proportions are v0's.

    Parameters
    ----------
    rows : sequence of OverlapIllustration
        Output of :func:`aunr_sma.analysis.figure_data.si_s2_projection_examples`.

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    .. code-block:: python

        fig = plot_si_s2(si_s2_projection_examples())
    """
    fig, axes = _panel_grid(len(rows), 2)
    for row, (left, right) in zip(rows, axes, strict=True):
        panels = (
            (left, row.measured, "Measured Population"),
            (right, row.overlap.truth, "Measured Population Projected"),
        )
        for ax, matrix, title in panels:
            plot_population(row.lengths, row.diameters, matrix, title, limits=row.limits, ax=ax)
    return fig


def plot_si_s3(rows: Mapping[str, Mapping[str, Any]]) -> Figure:
    """SI S3: results table and overlap panels of two samples (Edge notebook cells 14-15).

    The published figure is a screenshot of the notebook: for each sample, v0's
    ``tabulate`` results table (truth in the header, overlap and prediction in the row)
    above the predicted, projected-truth and overlap panels (10-80 x 5-20 nm).

    Parameters
    ----------
    rows : mapping
        Output of :func:`aunr_sma.analysis.figure_data.si_s3_examples` (top row first).

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    .. code-block:: python

        fig = plot_si_s3(si_s3_examples())
    """
    table_height = 0.7
    fig, axes = _panel_grid(len(rows), 3, extra_height=table_height)
    fig_h = fig.get_figheight()
    row_h = _CELL_IN[1] + table_height
    for r, (panel_axes, row) in enumerate(zip(axes, rows.values(), strict=True)):
        # Table strip above the row's panels, centred over the three panels.
        y0 = (len(rows) - r) * row_h - table_height
        table_ax = fig.add_axes((0.2, y0 / fig_h, 0.6, table_height / fig_h))
        illustration: OverlapIllustration = row["illustration"]
        # The table as v0's tabulate printed it: overlap in "g" format (6 significant digits).
        table_ax.axis("off")
        cells = [row["fit_type"], f"{illustration.overlap.overlap:g}", row["prediction_summary"]]
        table = table_ax.table(
            cellText=[cells],
            colLabels=["Model Type", "Overlap", f"Predictions {row['truth_summary']}"],
            cellLoc="left",
            loc="center",
            colWidths=[0.36, 0.14, 0.5],
        )
        table.auto_set_font_size(False)
        table.scale(1.0, 1.8)
        for cell in table.get_celld().values():
            cell.get_text().set_fontfamily("monospace")
            cell.get_text().set_fontsize(13)
        for ax, (attribute, title) in zip(panel_axes, _S3_PANELS, strict=True):
            matrix = getattr(illustration.overlap, attribute)
            plot_population(
                illustration.lengths, illustration.diameters, matrix, title, limits=S3_LIMITS, ax=ax
            )
    return fig


def plot_si_s4(comparison: SpectrumComparison, *, ax: Axes | None = None) -> Axes:
    """SI S4 (rebuilt): measured spectrum vs mixture spectrum of the TEM sizes.

    No v0 code drew S4. Figure size, font sizes and line widths were measured on the
    published panel (title 16 pt, labels 16 pt, ticks and legend 12 pt on a 7 x 6 in
    figure); the title keeps the published spelling.

    Parameters
    ----------
    comparison : SpectrumComparison
        Output of :func:`aunr_sma.analysis.si_extra.si_s4_tem_recreation`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 7 x 6 in figure).

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    .. code-block:: python

        ax = plot_si_s4(si_s4_tem_recreation())
    """
    ax = new_axes(ax, (7.0, 6.0))
    label = "Recreation From Simulations"
    ax.plot(comparison.wavelengths, comparison.simulated, linewidth=3, label=label)
    ax.plot(comparison.wavelengths, comparison.sample, linewidth=3, label="Sample Spectrum")
    ax.set_title("Recration From Simualtions Using Measured Sizes", fontsize=16)
    ax.set_xlabel("Wavelength (nm)", fontsize=16)
    ax.set_ylabel("Absorption (normalized)", fontsize=16)
    set_tick_fontsize(ax, 12)
    ax.legend(fontsize=12)
    return ax


def plot_si_s5(traces: Sequence[Trace], *, ax: Axes | None = None) -> Axes:
    """SI S5: fresh vs one-day-old NaBH4 stock (v0 NaBH4_in_diglyme_experiments_2 cell 12).

    The x label reads "Energy (nm)", as published.

    Parameters
    ----------
    traces : sequence of Trace
        Output of :func:`aunr_sma.workflows.nabh4.si_s5_data`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 8 x 6 in figure, as in v0).

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    .. code-block:: python

        ax = plot_si_s5(si_s5_data())
    """
    ax = new_axes(ax, (8.0, 6.0))
    ax.set_xlabel("Energy (nm)", fontsize=22)
    ax.set_ylabel("Normalized Intensity", fontsize=22)
    ax.set_title("Aged NaBH4 in Diglyme Comparison", fontsize=24)
    set_tick_fontsize(ax, 22)
    for trace in traces:
        ax.plot(trace.wavelengths, trace.values, label=trace.label, linewidth=3)
    ax.legend(fontsize=16)
    return ax


def plot_si_s6(traces: Sequence[Trace], *, ax: Axes | None = None) -> Axes:
    """SI S6: four NaBH4 stock batches, offset by 0.2 (v0 NaBH4_in_diglyme_experiments cell 14).

    v0 labelled the y axis "Wavelength" (A7-19); the published panel crops that label,
    so it is not drawn.

    Parameters
    ----------
    traces : sequence of Trace
        Output of :func:`aunr_sma.workflows.nabh4.si_s6_data` (offsets included).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 7 x 6 in figure, as in v0).

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    .. code-block:: python

        ax = plot_si_s6(si_s6_data(stock_solution_run()))
    """
    ax = new_axes(ax, (7.0, 6.0))
    for trace in traces:
        ax.plot(trace.wavelengths, trace.values, label=trace.label)
    ax.set_title("Impact of NaBH4 Stock Solution", fontsize=20)
    set_tick_fontsize(ax, 16)
    ax.set_xlabel("Wavelength", fontsize=18)
    return ax


def plot_si_s9(panels: Sequence[ReagentSlices], *, axes: Sequence[Axes] | None = None) -> Figure:
    """SI S9: mean +- SD spectra by CTAB and HQ concentration (v0 HT validation cell 8).

    Parameters
    ----------
    panels : sequence of ReagentSlices
        Output of :func:`aunr_sma.workflows.ht_validation.si_s9_data`.
    axes : sequence of matplotlib.axes.Axes, optional
        One axes per panel (default: a new 16 x 8 in figure with two panels, as in v0).

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    .. code-block:: python

        fig = plot_si_s9(si_s9_data(*si_s9_inputs()))
    """
    if axes is None:
        _, axes = plt.subplots(1, len(panels), figsize=(16, 8))
    for i, (ax, panel) in enumerate(zip(axes, panels, strict=True)):
        # One colour per volume in order, as v0's color_list[count] (at most 9 volumes).
        for count, (label, mean, std) in enumerate(
            zip(panel.labels, panel.mean, panel.std, strict=True)
        ):
            color = S9_COLORS[count]
            ax.plot(panel.wavelengths, mean, label=label, color=color, linewidth=5)
            ax.fill_between(panel.wavelengths, mean - std, mean + std, alpha=0.3, color=color)
        ax.set_title(f"Vary {panel.reagent} Concentration", fontsize=30)
        ax.legend(fontsize=15)
        ax.set_xlabel("Wavelength(nm)", fontsize=26)
        if i == 0:
            ax.set_ylabel("Absorption (O.D.)", fontsize=26)
        ax.set_xlim(400, 1400)
        set_tick_fontsize(ax, 24)
    return axes[0].figure
