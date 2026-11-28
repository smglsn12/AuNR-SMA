"""Data for Supporting Information items that no :mod:`figure_data` function covers.

- SI S1a: the Long Rod sample spectrum as Figure 1 notebook cells 10-11 normalised it.
- SI S4: the Long Rod spectrum next to a mixture spectrum simulated from its TEM-measured
  size distribution. **No v0 code made this figure**; it is rebuilt from the published
  panel (see :func:`si_s4_tem_recreation`) and needs the author's confirmation.
- Tables S1 and S2 in the SI layout (models as rows), with the published Table S2 values
  for the models that are too slow to recompute by default.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aunr_sma import legacy
from aunr_sma.analysis.figure_data import LONG_ROD_040424
from aunr_sma.analysis.overlap import tem_population_matrix
from aunr_sma.config import data_dir
from aunr_sma.core.grids import SIMULATION_WAVELENGTHS
from aunr_sma.core.kernels import calculate_spectrum
from aunr_sma.io.profiles import load_profiles
from aunr_sma.workflows.application2 import OUTPUT_COLUMNS, PARAM_GRID, TABLE_S1_MODELS

__all__ = [
    "LONG_ROD_CSV",
    "MODEL_LABELS",
    "OUTPUT_LABELS",
    "TABLE_S2_PUBLISHED_PERCENT",
    "SpectrumComparison",
    "long_rod_sample_spectrum",
    "published_table_s2",
    "si_s4_tem_recreation",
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
    and **needs the author's confirmation**:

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
