"""Shared styling for the paper figures: v0's colours, number formats and axes helpers."""

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.axes import Axes

#: Colours of the 1-D size distributions in Fig 2b-d and SI S1.
LENGTH_COLOR = "red"
DIAMETER_COLOR = "blue"
ASPECT_RATIO_COLOR = "purple"

#: Fig 2e-h groups and Fig 3e-h splits (matplotlib's default first two colours, as in v0).
HIGH_THROUGHPUT_COLOR = "C0"
LITERATURE_COLOR = "C1"
TRAIN_COLOR = "C0"
TEST_COLOR = "C1"


def _scientific(value: float, position: int) -> str:
    # v0's colour-bar labels: "a.bc x 10^n" (AuNR_Automated_Analysis.py, nested ``fmt``).
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"


def scientific_formatter() -> ticker.FuncFormatter:
    """Return the colour-bar tick formatter v0 used for population matrices.

    Returns
    -------
    matplotlib.ticker.FuncFormatter
        Formats ticks as ``a.bc x 10^n``.

    Examples
    --------
    .. code-block:: python

        import matplotlib.pyplot as plt
        from aunr_sma.plotting.style import scientific_formatter

        fig, ax = plt.subplots()
        mesh = ax.contourf(lengths, diameters, population)
        fig.colorbar(mesh, ax=ax, format=scientific_formatter())
    """
    return ticker.FuncFormatter(_scientific)


def new_axes(ax: Axes | None, figsize: tuple[float, float]) -> Axes:
    """Return ``ax``, or the axes of a new figure of the given size.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Axes supplied by the caller.
    figsize : tuple of float
        Size in inches of the figure to create when ``ax`` is None (v0's size for the panel).

    Returns
    -------
    matplotlib.axes.Axes
        ``ax`` itself, or the axes of a new figure.

    Examples
    --------
    .. code-block:: python

        ax = new_axes(None, (3.0, 3.0))
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def set_tick_fontsize(ax: Axes, size: float) -> None:
    """Resize the existing tick labels the way v0's ``plt.xticks(fontsize=...)`` did.

    Unlike ``ax.tick_params(labelsize=...)``, this leaves the automatic tick locator
    sized for the default 10 pt labels, which is why v0's panels carry more ticks
    (e.g. 50/100/150/200 rather than 100/200 on a 10-200 nm length axis).

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose x and y tick labels are resized.
    size : float
        Font size in points.

    Examples
    --------
    .. code-block:: python

        set_tick_fontsize(ax, 16)
    """
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontsize(size)
