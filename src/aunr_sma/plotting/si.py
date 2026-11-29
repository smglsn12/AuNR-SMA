"""Supporting Information figures S1-S7 and S9.

Each function reproduces the v0 plotting code of its panel (figure size, font sizes,
line widths, colours, limits), draws on the axes it is given (or on a new figure of
v0's size) and returns the matplotlib objects. S1 and S3 instead follow the published
figures, which were edited after v0's code drew them (labels, ticks, layout, axis
range); their data are unchanged. The numbers come from
:mod:`aunr_sma.analysis.figure_data`, :mod:`aunr_sma.analysis.si_extra` and
:mod:`aunr_sma.workflows`.

==========  =================================  ==========================================
SI item     Function                           v0 plotting code
==========  =================================  ==========================================
S1          :func:`plot_si_s1`                 Fig 2a-d panels + :func:`plot_population`,
                                               restyled as published
S1e-g, S2   :func:`plot_population`            ``calc_overlap_from_lit(show_plot=True)``
S2          :func:`plot_si_s2`                 three rows of :func:`plot_population`
S3          :func:`plot_si_s3`                 Edge-cutoff notebook cells 14-15
S4          :func:`plot_si_s4`                 none (rebuilt from the published panel)
S5          :func:`plot_si_s5`                 NaBH4_in_diglyme_experiments_2 cell 12
                                               (other samples, KI-097)
S6          :func:`plot_si_s6`                 NaBH4_in_diglyme_experiments cell 14
S7          :func:`plot_si_s7`                 ``fit_jakob_sphere_method`` show_plot
                                               (rebuilt: TEM-informed case);
            :func:`plot_si_s7_overlap`,        S3-style overlap row and TEM particle
            :func:`plot_si_s7_tem_particles`   sizes of the three-case analysis
S8          :func:`plot_si_s8`                 none (rebuilt from SCUFF-EM simulations)
S9          :func:`plot_si_s9`                 HT validation notebook cells 7-8
==========  =================================  ==========================================
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colorbar import Colorbar
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure

from aunr_sma.analysis.figure_data import (
    S1_S2_LIMITS,
    OverlapIllustration,
)
from aunr_sma.analysis.overlap import OverlapResult
from aunr_sma.analysis.si_extra import (
    CompositeFit,
    SpectrumComparison,
    TEMSpheres,
    TipGeometrySpectra,
)
from aunr_sma.core.grids import default_diameters, default_lengths
from aunr_sma.plotting.fig2 import plot_sample_spectrum, plot_size_distributions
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
    "plot_si_s1",
    "plot_si_s2",
    "plot_si_s3",
    "plot_si_s4",
    "plot_si_s5",
    "plot_si_s6",
    "plot_si_s7",
    "plot_si_s7_overlap",
    "plot_si_s7_tem_particles",
    "plot_si_s8",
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
#: SI S3 panel limits (nm) as published: the screenshot's length axis ends at 75 nm (so
#: its last tick is 60), while v0's committed code (``S3_LIMITS``) draws 10-80 nm.
_S3_PUBLISHED_LIMITS: dict[str, tuple[float, float]] = {"xlim": (10, 75), "ylim": (5, 20)}
#: SI S7 overlap panels (nm): one range for all three cases (the rods-only fit reaches
#: about 150 nm in length and 40 nm in diameter).
_S7_LIMITS: dict[str, tuple[float, float]] = {"xlim": (10, 150), "ylim": (5, 50)}
#: Height (in) of the results-table strip above an S3-style row.
_TABLE_IN = 0.7


#: Size (in) of one population panel in a multi-panel figure: room for the labels and
#: colour bar around an axes box of v0's size.
_CELL_IN: tuple[float, float] = (5.8, 3.7)
#: Axes box (left, bottom, width, height; in) inside a cell. Width and height are the
#: default subplot box of v0's 4 x 3 in figure (0.775 x 4, 0.77 x 3), so tick spacing
#: and the colour bar (taken from the axes, as ``plt.colorbar`` did) come out as in v0.
_AXES_IN: tuple[float, float, float, float] = (1.15, 0.8, 0.775 * 4.0, 0.77 * 3.0)


class _S1Panel(NamedTuple):
    """Published layout of one SI S1 panel, in page coordinates (pt, x right, y down)."""

    #: Axes box (x0, top, x1, bottom); for e-g without the colour bar.
    box: tuple[float, float, float, float]
    #: Panel letter: left x and baseline y.
    letter: tuple[float, float]
    #: Title text, centre x and baseline y.
    title: tuple[str, float, float]
    #: x label: centre x and baseline y.
    xlabel: tuple[float, float]
    #: y label: baseline x and centre y (None: no y label).
    ylabel: tuple[float, float] | None
    xticks: tuple[float, ...]
    yticks: tuple[float, ...]
    #: Published (Myriad Pro) sizes of the title, axis labels, tick and colour-bar labels.
    fonts: tuple[float, float, float, float]
    #: Gaps (pt) from the x, y and colour-bar ticks to their labels.
    pads: tuple[float, float, float]
    #: Spine and tick width, tick length (pt).
    spine: float
    tick: float


#: SI S1 is drawn at its printed size: the figure is the 468 x 380 pt region of the
#: published SI page (page 10) whose top-left corner is the page point (72, 120).
_S1_ORIGIN_PT: tuple[float, float] = (72.0, 120.0)
_S1_SIZE_PT: tuple[float, float] = (468.0, 380.0)
#: The published text is Myriad Pro (set in Illustrator); DejaVu Sans, matplotlib's
#: font, is wider, so its sizes are the published ones times this width ratio.
_S1_FONT_SCALE = 0.87
#: Published sizes (pt) of the panel letters, and of the title, axis labels, tick labels
#: and colour-bar labels of a-d (no colour bar) and f-g.
_S1_LETTER_SIZE = 15.3
_S1_TOP_FONTS = (11.9, 10.2, 9.35, 0.0)
_S1_SMALL_FONTS = (7.65, 7.65, 6.8, 6.37)
_S1_POPULATION_TICKS = {"xticks": (50, 100, 150, 200), "yticks": (5, 15, 25, 35)}
#: Layout of the seven panels, measured on the published PDF (S1 is vector art there).
#: The titles, ticks and y labels are the published ones, edited after v0's code ran.
_S1_PANELS: dict[str, _S1Panel] = {
    "a": _S1Panel(
        box=(91.58, 140.85, 183.15, 217.31),
        letter=(76.98, 138.66),
        title=("Sample Spectrum", 138.14, 138.03),
        xlabel=(133.32, 238.67),
        ylabel=(84.41, 181.26),
        xticks=(400, 800, 1200),
        yticks=(),
        fonts=_S1_TOP_FONTS,
        pads=(2.6, 0.0, 0.0),
        spine=0.46,
        tick=1.64,
    ),
    "b": _S1Panel(
        box=(263.23, 140.34, 344.49, 219.50),
        letter=(248.82, 138.66),
        title=("Lengths", 300.22, 138.96),
        xlabel=(303.11, 237.05),
        ylabel=(257.11, 179.43),
        xticks=(0, 100, 200),
        yticks=(),
        fonts=_S1_TOP_FONTS,
        pads=(0.93, 0.0, 0.0),
        spine=0.39,
        tick=1.70,
    ),
    "c": _S1Panel(
        box=(359.50, 140.60, 440.23, 219.25),
        letter=(346.41, 138.66),
        title=("Diameters", 398.36, 138.85),
        xlabel=(399.83, 237.05),
        ylabel=None,
        xticks=(0, 20, 40),
        yticks=(),
        fonts=_S1_TOP_FONTS,
        pads=(1.19, 0.0, 0.0),
        spine=0.37,
        tick=1.69,
    ),
    "d": _S1Panel(
        box=(454.48, 140.60, 535.21, 219.25),
        letter=(440.26, 138.66),
        title=("Aspect Ratios", 495.20, 138.81),
        xlabel=(495.33, 237.05),
        ylabel=None,
        xticks=(2.5, 5.0, 7.5, 10.0),
        yticks=(),
        fonts=_S1_TOP_FONTS,
        pads=(1.19, 0.0, 0.0),
        spine=0.37,
        tick=1.69,
    ),
    "e": _S1Panel(
        box=(301.40, 270.01, 378.43, 340.36),
        letter=(289.49, 268.20),
        title=("Overlap Matrix", 334.48, 267.42),
        xlabel=(339.27, 359.18),
        ylabel=(284.98, 306.41),
        **_S1_POPULATION_TICKS,
        fonts=(8.63, 10.2, 9.35, 8.5),
        pads=(1.23, 1.8, 1.5),
        spine=0.35,
        tick=1.51,
    ),
    "f": _S1Panel(
        box=(238.84, 427.14, 296.82, 480.09),
        letter=(230.44, 425.60),
        title=("True Population", 268.32, 425.19),
        xlabel=(267.27, 494.26),
        ylabel=(226.48, 454.63),
        **_S1_POPULATION_TICKS,
        fonts=_S1_SMALL_FONTS,
        pads=(1.09, 1.6, 1.14),
        spine=0.26,
        tick=1.14,
    ),
    "g": _S1Panel(
        box=(365.85, 425.77, 425.76, 480.50),
        letter=(351.35, 425.60),
        title=("Predicted Population", 399.03, 423.76),
        xlabel=(394.52, 495.14),
        ylabel=(353.08, 455.00),
        **_S1_POPULATION_TICKS,
        fonts=_S1_SMALL_FONTS,
        pads=(1.27, 1.9, 1.17),
        spine=0.27,
        tick=1.17,
    ),
}
#: S1a-d data lines as printed: widths (pt) and, for b-d, the colours of the published
#: PDF (its CMYK conversion of v0's red, blue, purple and grey).
_S1_LINE_WIDTHS: dict[str, float] = {"a": 1.74, "b": 1.46, "c": 1.39, "d": 1.37}
_S1_CURVE_COLORS: dict[str, str] = {"b": "#ED1F24", "c": "#3853A4", "d": "#7D287E"}
_S1_BAR_COLOR = "#949698"
#: S1e-g contour bands as printed (the same conversion of viridis), by number of bands:
#: 7 in e and g, 8 in f.
_S1_BAND_COLORS: dict[int, tuple[str, ...]] = {
    7: ("#48276C", "#3F488A", "#2D6E8F", "#1A928E", "#29B27D", "#7BC257", "#CEDC29"),
    8: ("#48266A", "#414187", "#31648F", "#25828F", "#16A089", "#41B872", "#89C64D", "#D7E027"),
}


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
        ``{'xlim': ..., 'ylim': ...}``: 10-200 x 5-40 nm for S1/S2; v0's S3 code used
        10-80 x 5-20 nm (:data:`~aunr_sma.analysis.figure_data.S3_LIMITS`), the
        published S3 10-75 x 5-20 nm.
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


def _s1_figure_xy(x: float, y: float) -> tuple[float, float]:
    """Convert a point of the published SI page (pt, y down) to S1 figure coordinates."""
    return (
        (x - _S1_ORIGIN_PT[0]) / _S1_SIZE_PT[0],
        1.0 - (y - _S1_ORIGIN_PT[1]) / _S1_SIZE_PT[1],
    )


def _restyle_s1_panel(ax: Axes, panel: _S1Panel, colorbar: Colorbar | None) -> None:
    """Give one S1 panel drawn by v0's code the published labels, ticks, fonts and strokes."""
    x0, top, x1, bottom = panel.box

    def axes_xy(x: float, y: float) -> tuple[float, float]:
        # Page point -> axes fraction of the published axes box.
        return (x - x0) / (x1 - x0), (bottom - y) / (bottom - top)

    title_size, label_size, tick_size, colorbar_size = (
        size * _S1_FONT_SCALE for size in panel.fonts
    )
    text, title_x, title_y = panel.title
    tx, ty = axes_xy(title_x, title_y)
    ax.set_title(text, fontsize=title_size, x=tx, y=ty, pad=0)
    ax.xaxis.set_label_coords(*axes_xy(*panel.xlabel))
    ax.xaxis.label.set(fontsize=label_size, verticalalignment="baseline")
    if panel.ylabel is None:
        ax.set_ylabel("")
    else:
        ax.yaxis.set_label_coords(*axes_xy(*panel.ylabel))
        ax.yaxis.label.set(fontsize=label_size, verticalalignment="baseline")
    ax.set_xticks(panel.xticks)
    ax.set_yticks(panel.yticks)
    ax.tick_params(labelsize=tick_size, width=panel.spine, length=panel.tick)
    ax.tick_params(axis="x", pad=panel.pads[0])
    ax.tick_params(axis="y", pad=panel.pads[1])
    for spine in ax.spines.values():
        spine.set_linewidth(panel.spine)
    if colorbar is not None:
        # The published colour bars label every other contour level.
        colorbar.set_ticks(colorbar.mappable.levels[::2])
        colorbar.ax.tick_params(
            labelsize=colorbar_size, width=panel.spine, length=panel.tick, pad=panel.pads[2]
        )
        # Centre the labels on their whole box: with the exponent this puts the digits level
        # with the tick, as in the published (retyped) labels.
        for label in colorbar.ax.get_yticklabels():
            label.set_verticalalignment("center")
        colorbar.outline.set_linewidth(panel.spine)


def plot_si_s1(
    spectrum: tuple[np.ndarray, np.ndarray],
    distributions: Mapping[str, Mapping[str, Any]],
    illustration: OverlapIllustration,
) -> Figure:
    """SI S1: how the overlap metric is computed (Long Rod), laid out as published.

    The panels are drawn by v0's code (S1a-d are the Fig 2a-d panels, S1e-g
    :func:`plot_population`), then placed and restyled like the published figure, which
    was edited after the code ran: titles "Lengths", "Diameters", "Aspect Ratios" and
    "True Population" (v0: "... Distribution", "Measured Population Projected"); no y ticks
    and only one y label in a-d; S1a over 350-1350 nm with ticks at 400/800/1200 nm; no
    12.5 tick in d; colour bars labelled at every other level; panel letters; the
    published panel sizes, font sizes and line widths; the printed colours of the curves,
    bars and contour bands (the published PDF's CMYK conversion of v0's colours). The
    figure is the printed size (6.5 x 5.3 in). The arrows, sums and equations drawn
    between the panels are not reproduced, nor is the published typeface (Myriad Pro).

    Parameters
    ----------
    spectrum : tuple of numpy.ndarray
        Wavelengths and normalised absorbance, from
        :func:`aunr_sma.analysis.si_extra.long_rod_sample_spectrum`.
    distributions : mapping
        Output of :func:`aunr_sma.analysis.figure_data.fig2_size_distributions`.
    illustration : OverlapIllustration
        Output of :func:`aunr_sma.analysis.figure_data.si_s1_overlap_illustration`.

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    .. code-block:: python

        fig = plot_si_s1(
            long_rod_sample_spectrum(),
            fig2_size_distributions(),
            si_s1_overlap_illustration(),
        )
    """
    fig = plt.figure(figsize=(_S1_SIZE_PT[0] / 72.0, _S1_SIZE_PT[1] / 72.0))
    matrices = {
        "e": illustration.overlap.overlap_matrix,
        "f": illustration.overlap.truth,
        "g": illustration.overlap.predicted,
    }
    axes: dict[str, Axes] = {}
    for key, panel in _S1_PANELS.items():
        x0, top, x1, bottom = panel.box
        left, low = _s1_figure_xy(x0, bottom)
        width = (x1 - x0) / _S1_SIZE_PT[0]
        if key in matrices:
            # plot_population's colour bar takes 20 % of the axes width (fraction 0.15 + pad
            # 0.05), as in the published panels.
            width /= 0.8
        axes[key] = fig.add_axes((left, low, width, (bottom - top) / _S1_SIZE_PT[1]))

    plot_sample_spectrum(*spectrum, ax=axes["a"])
    axes["a"].set_xlim(350, 1350)
    plot_size_distributions(distributions, axes=[axes[key] for key in "bcd"])
    for key, width in _S1_LINE_WIDTHS.items():
        axes[key].lines[0].set_linewidth(width)
    for key, color in _S1_CURVE_COLORS.items():
        axes[key].lines[0].set_color(color)
        for bar in axes[key].patches:
            bar.set_facecolor(_S1_BAR_COLOR)

    colorbars: dict[str, Colorbar] = {}
    for key, matrix in matrices.items():
        _, colorbars[key] = plot_population(
            illustration.lengths,
            illustration.diameters,
            matrix,
            _S1_PANELS[key].title[0],
            limits=illustration.limits,
            ax=axes[key],
        )
        mesh = colorbars[key].mappable
        bands = _S1_BAND_COLORS.get(len(mesh.levels) - 1)
        if bands is not None:  # other data than the published Long Rod keep viridis
            mesh.set_cmap(ListedColormap(bands))

    for key, panel in _S1_PANELS.items():
        _restyle_s1_panel(axes[key], panel, colorbars.get(key))
        fig.text(
            *_s1_figure_xy(*panel.letter),
            f"{key}.",
            fontsize=_S1_LETTER_SIZE * _S1_FONT_SCALE,
            verticalalignment="baseline",
        )
    return fig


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
    above the predicted, projected-truth and overlap panels. The panels span 10-75 x
    5-20 nm as published (no 80 nm tick); v0's committed code draws 10-80 nm.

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
    fig, axes = _panel_grid(len(rows), 3, extra_height=_TABLE_IN)
    row_h = _CELL_IN[1] + _TABLE_IN
    for r, (panel_axes, row) in enumerate(zip(axes, rows.values(), strict=True)):
        illustration: OverlapIllustration = row["illustration"]
        _overlap_row(
            panel_axes,
            (len(rows) - r) * row_h - _TABLE_IN,
            (row["fit_type"], row["prediction_summary"], row["truth_summary"]),
            illustration.overlap,
            illustration.lengths,
            illustration.diameters,
            _S3_PUBLISHED_LIMITS,
        )
    return fig


def _overlap_row(
    panel_axes: Sequence[Axes],
    table_bottom: float,
    summaries: tuple[str, str, str],
    overlap: OverlapResult,
    lengths: np.ndarray,
    diameters: np.ndarray,
    limits: Mapping[str, tuple[float, float]],
) -> None:
    """Draw one S3-style row: v0's results table above three population panels.

    ``table_bottom`` is the bottom of the table strip in inches from the figure bottom;
    ``summaries`` are the model type, the prediction and the truth ('L(sL) D(sD) AR(sAR)').
    """
    model_type, prediction, truth = summaries
    fig = panel_axes[0].figure
    fig_h = fig.get_figheight()
    # Table strip above the row's panels, centred over the three panels.
    table_ax = fig.add_axes((0.2, table_bottom / fig_h, 0.6, _TABLE_IN / fig_h))
    # The table as v0's tabulate printed it: overlap in "g" format (6 significant digits).
    table_ax.axis("off")
    table = table_ax.table(
        cellText=[[model_type, f"{overlap.overlap:g}", prediction]],
        colLabels=["Model Type", "Overlap", f"Predictions {truth}"],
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
        plot_population(
            lengths, diameters, getattr(overlap, attribute), title, limits=limits, ax=ax
        )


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
    """SI S5: fresh vs 7-day-old NaBH4 stock (v0 NaBH4_in_diglyme_experiments_2 cell 12).

    Drawn as v0 drew it, but v1 plots other samples than the published figure (KI-097).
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


def plot_si_s7(case: CompositeFit, *, ax: Axes | None = None) -> Axes:
    """SI S7 (rebuilt): sample vs rods + spheres + growth solution of one fitted case.

    The published panel has the styling of v0's ``fit_jakob_sphere_method`` plot
    (L3116-3139): 7 x 6 in, "Prediction" (C0) and "Sample" (red) 4 pt wide, the three
    components dashed 3 pt wide (dark orange, black, purple), legend 16 pt, title 28 pt,
    axis labels 22 pt, ticks 16 pt. Only the components the case has are drawn.

    Parameters
    ----------
    case : CompositeFit
        One case of :func:`aunr_sma.analysis.si_extra.si_s7_cases`; the SI panel is
        :func:`aunr_sma.analysis.si_extra.si_s7_recreation`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 7 x 6 in figure, as in v0).

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    .. code-block:: python

        ax = plot_si_s7(si_s7_recreation())
    """
    ax = new_axes(ax, (7.0, 6.0))
    wavelengths = case.wavelengths
    ax.plot(wavelengths, case.prediction, linewidth=4, label="Prediction", color="#1f77b4")
    ax.plot(wavelengths, case.sample, linewidth=4, label="Sample", color="red")
    # Components are drawn over the two solid curves, as in v0.
    for values, label, color in (
        (case.spheres, "Pure Spheres", "darkorange"),
        (case.rods, "Pure Rods", "black"),
        (case.growth_solution, "Growth Solution", "purple"),
    ):
        if values is not None:
            ax.plot(wavelengths, values, color=color, linestyle="--", label=label, linewidth=3)
    ax.legend(fontsize=16)
    ax.set_title("Predicted VS Sample", fontsize=28)
    ax.set_xlabel("Wavelength (nm)", fontsize=22)
    ax.set_ylabel("Absorbance", fontsize=22)
    set_tick_fontsize(ax, 16)
    return ax


def _size_summary(statistics: Sequence[float]) -> str:
    """'L(sL) D(sD) AR(sAR)' with NumPy rounding to 0.1, as v0's results table."""
    text = [str(np.round(np.float64(value), 1)) for value in statistics]
    return f"{text[0]}({text[1]}) {text[2]}({text[3]}) {text[4]}({text[5]})"


def plot_si_s7_overlap(case: CompositeFit) -> Figure:
    """One SI S7 case's overlap with the TEM rods, laid out as an SI S3 row.

    v0's results table (model type, overlap, predicted 'L(sL) D(sD) AR(sAR)' from the
    population-weighted moments; the TEM statistics in the header) above the predicted
    population, the TEM rods projected onto a normal and the overlap matrix
    (:func:`plot_population`). All three cases use one range, 10-150 x 5-50 nm.

    Parameters
    ----------
    case : CompositeFit
        One case of :func:`aunr_sma.analysis.si_extra.si_s7_cases`.

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    .. code-block:: python

        fig = plot_si_s7_overlap(si_s7_cases().rods_only)
    """
    fig, axes = _panel_grid(1, 3, extra_height=_TABLE_IN)
    _overlap_row(
        axes[0],
        _CELL_IN[1],
        (case.label, _size_summary(case.size_statistics), _size_summary(case.truth)),
        case.overlap,
        default_lengths(),
        default_diameters(),
        _S7_LIMITS,
    )
    return fig


def plot_si_s7_tem_particles(tem: TEMSpheres, *, ax: Axes | None = None) -> Axes:
    """Length and diameter of every particle measured by TEM in the SI S7 sample.

    Scatter of the rods, the elongated particles of the sphere class counted as rods
    (aspect ratio 1.45 or more), the spheres used for the TEM-informed case, and the
    spheres discarded (long axis below the 10 nm simulation grid, or on a simulated cell
    that is not usable). Spheres are drawn at their long and short axes. The legend gives
    each group's count and mean long axis, which shows that the discarded spheres are the
    smallest particles. Both axes share one scale, so a particle of aspect ratio 1 lies on
    the 45 degree diagonal. Not a published panel.

    Parameters
    ----------
    tem : TEMSpheres
        ``si_s7_cases().tem`` (:func:`aunr_sma.analysis.si_extra.tem_spheres`).
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 13 x 5 in figure).

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    .. code-block:: python

        ax = plot_si_s7_tem_particles(si_s7_cases().tem)
    """
    ax = new_axes(ax, (13.0, 5.0))
    short_axes = tem.lengths / tem.aspect_ratios
    discarded = ~tem.used & ~tem.as_rods
    groups = (
        (
            np.asarray(tem.rods.lengths, float),
            np.asarray(tem.rods.diameters, float),
            "Rods",
            "dimgray",
        ),
        (
            tem.lengths[tem.as_rods],
            short_axes[tem.as_rods],
            "Elongated, counted as rods",
            "steelblue",
        ),
        (tem.lengths[tem.used], short_axes[tem.used], "Spheres used", "darkorange"),
        (tem.lengths[discarded], short_axes[discarded], "Spheres discarded", "firebrick"),
    )
    # Rods first, so the spheres (the subject of the plot) are drawn on top.
    for lengths, diameters, label, color in groups:
        ax.scatter(
            lengths,
            diameters,
            s=9,
            alpha=0.5,
            color=color,
            linewidths=0,
            label=f"{label} ({len(lengths)}; long axis {lengths.mean():.1f} nm)",
        )
    # Same scale on both axes (equal aspect), so a sphere (aspect ratio 1) runs at 45 degrees.
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 40)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(0, 81, 10))
    ax.set_yticks(np.arange(0, 41, 10))
    ax.grid(color="lightgray", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title("TEM particles of the S7 sample", fontsize=18)
    ax.set_xlabel("Length (nm)", fontsize=18)
    ax.set_ylabel("Diameter (nm)", fontsize=18)
    set_tick_fontsize(ax, 14)
    # Outside the axes: inside, it would hide part of the rods.
    legend = ax.legend(fontsize=12, markerscale=3, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    return ax


def plot_si_s8(spectra: TipGeometrySpectra, *, ax: Axes | None = None) -> Axes:
    """SI S8 (rebuilt): spherical vs flat tips on rods of identical size.

    No v0 code drew S8. Figure size and font sizes were measured on the published panel, a
    raster at 114 px/in: its 609 x 509 px axes frame gives a 6.9 x 5.8 in figure with
    matplotlib's default margins, and its text matches title 18 pt, axis labels 16 pt,
    legend 14 pt and default (10 pt) ticks. The lines keep matplotlib's default width,
    "Spherical Tips" in C0 and "Flat Tips" in red, over 400-1000 nm. The y axis is the
    cross-section in m^2, labelled "Absorbance" with matplotlib's 1e-14 offset, as published.

    Parameters
    ----------
    spectra : TipGeometrySpectra
        Output of :func:`aunr_sma.analysis.si_extra.si_s8_tip_geometry`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on (default: a new 6.9 x 5.8 in figure).

    Returns
    -------
    matplotlib.axes.Axes

    Examples
    --------
    .. code-block:: python

        ax = plot_si_s8(si_s8_tip_geometry())
    """
    ax = new_axes(ax, (6.9, 5.8))
    ax.plot(spectra.wavelengths, spectra.spherical_tips, color="#1f77b4", label="Spherical Tips")
    ax.plot(spectra.wavelengths, spectra.flat_tips, color="red", label="Flat Tips")
    ax.set_xlim(400, 1000)
    ax.set_title("Tip Geometry Comparison", fontsize=18)
    ax.set_xlabel("Wavelength (nm)", fontsize=16)
    ax.set_ylabel("Absorbance", fontsize=16)
    ax.legend(fontsize=14)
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
