"""Shared styling for the paper figures (colours and number formats used by v0)."""

import matplotlib.ticker as ticker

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
