"""Application 1: predicted size statistics across the unlabeled high-throughput run.

Ports the Figure 3a-d path of the v0 notebook ``AuNR_SMA_Use_and_analysis.ipynb``:

- cells 81-84 (``visualize_predictions``): the predicted size statistics of every well
  are taken from the stored fits in ``Nimbus_033021_fits/`` and joined with the reagent
  table ``Nirvana_data_processed_033021_amts.csv`` (:func:`predicted_sizes_table`);
- cell 90: the same table as pickled by the authors,
  ``Spectra_amts_predicted_sizes.joblib`` (:func:`stored_predicted_sizes_table`);
- cells 102-106 (``twod_synthesis_visualization``): the (HQ / initial NaBH4, Ag, value)
  points and contour levels of panels a-d (:func:`fig3_contour_data`).

Provenance of the stored fits (checked against the dataset):

- They were fitted on the 450-1300 nm processed spectra: every fit's
  ``inputted_spectrum`` equals its row of ``Nirvana_data_processed_033021.csv`` bit for
  bit, and that file equals :func:`aunr_sma.workflows.plates.unlabeled_ht_run` (1300 nm
  window) rounded to 9 decimals (the CSVs were re-saved by a spreadsheet program).
- All 44 store ``smoothing_parameters == [13, 3]`` (the v0 class default), not the
  ``[5, 3]`` of v0 cell 10 nor the SI's value (KNOWN_ISSUES KI-049/KI-064).

v0 behaviour kept on purpose (all logged in the audit):

- A5-06: well A4 ("conditions so far from all the others") is removed by hand.
- A3-05: neither the 795 nm peak gate nor the completeness filter is applied; every
  stored fit with a numeric result is used. All 44 stored fits pass both gates (lowest
  longitudinal peak 800 nm), so this does not change Figure 3a-d (KI-002).
- A5-07: the points are returned in v0's row order, because ``tricontourf``'s Delaunay
  triangulation (qhull) keeps only one of several points at the same site, and which
  one depends on the order.
- v0 marked wells without a prediction with the string ``'NA'``; v1 uses NaN. Both are
  excluded identically downstream.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aunr_sma import legacy
from aunr_sma.config import data_dir

logger = logging.getLogger(__name__)

__all__ = [
    "FIG3_PARAMETERS",
    "PREDICTION_COLUMNS",
    "ContourPanel",
    "fig3_contour_data",
    "fit_predictions",
    "load_fit_predictions",
    "predicted_sizes_table",
    "stored_predicted_sizes_table",
]

#: Size statistics in the order of ``true_distributions`` (fit output element 4).
PREDICTION_COLUMNS: tuple[str, ...] = (
    "Predicted Length Mean",
    "Predicted Length Std",
    "Predicted Diameter Mean",
    "Predicted Diameter Std",
    "Predicted AR Mean",
    "Predicted AR Std",
)

#: Figure 3a-d panels: parameter -> (contour levels, colour-bar ticks), v0 cell 104.
FIG3_PARAMETERS: dict[str, tuple[np.ndarray, list[float]]] = {
    "Length Mean": (
        np.linspace(20, 105, 20, endpoint=True),
        [float(round(v, 1)) for v in np.linspace(30, 90, 3, endpoint=True)],
    ),
    "Length Std": (
        np.linspace(0, 20, 20, endpoint=True),
        [float(round(v, 1)) for v in np.linspace(2.5, 17.5, 3, endpoint=True)],
    ),
    "AR Mean": (
        np.linspace(3.28, 6.5, 12, endpoint=True),
        [float(round(v, 2)) for v in np.linspace(3.5, 6.5, 4, endpoint=True)],
    ),
    "AR Std": (
        np.linspace(0.5, 1.8, 12, endpoint=True),
        [float(round(v, 2)) for v in np.linspace(0.6, 1.8, 4, endpoint=True)],
    ),
}

#: Dataset files of Application 1.
FITS_DIR = "Nimbus_033021_fits"
AMOUNTS_CSV = "Nirvana_data_processed_033021_amts.csv"
STORED_TABLE = "Spectra_amts_predicted_sizes.joblib"


def _fit_key(file_name: str) -> str:
    """Return the ``fit_results`` key v0 read for a stored fit file (cell 81)."""
    # v0 tested 'rel_std' on the full path; only the file name is tested here so that a
    # data root containing 'rel_std' cannot change the result.
    return "len_dia_correlation_rel_std" if "rel_std" in file_name else "len_dia_correlation"


def fit_predictions(results: Iterable[tuple[str, Any]]) -> dict[str, list[float]]:
    """Extract the predicted size statistics from stored fit results.

    v0 rule (cell 81): a fit counts when the stored object is not a list (``'Better
    Spectrum Please'`` results are lists) and its best-fit entry
    ``fit_results[key][0][0][4]`` is not a string (a failed fit stores the message
    ``'Failed Fit, all fits hit bounds'`` there, so index 4 yields ``'e'``).

    Parameters
    ----------
    results : iterable of (str, object)
        ``(file name, loaded object)`` pairs, e.g. from :func:`aunr_sma.legacy.load`.

    Returns
    -------
    dict of str to list of float
        Sample name -> ``[L mean, L std, D mean, D std, AR mean, AR std]``.

    Raises
    ------
    ValueError
        If two files hold a prediction for the same sample. v0 appended both and
        silently shifted every later row of the table (A3-05).

    Examples
    --------
    .. code-block:: python

        from aunr_sma import legacy

        predictions = fit_predictions((p.name, legacy.load(p)) for p in paths)
    """
    predictions: dict[str, list[float]] = {}
    for file_name, result in results:
        if isinstance(result, list):
            continue
        statistics = result.fit_results[_fit_key(file_name)][0][0][4]
        if isinstance(statistics, str):
            continue
        if result.name in predictions:
            raise ValueError(f"more than one stored prediction for sample {result.name!r}")
        predictions[result.name] = [statistics[i] for i in range(len(PREDICTION_COLUMNS))]
    return predictions


def load_fit_predictions(fits_dir: str | os.PathLike[str]) -> dict[str, list[float]]:
    """Load every ``*.joblib`` fit in ``fits_dir`` and extract its predictions.

    Parameters
    ----------
    fits_dir : str or os.PathLike
        Folder of stored fits, e.g. ``<data>/Nimbus_033021_fits``.

    Returns
    -------
    dict of str to list of float
        See :func:`fit_predictions`.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir

        predictions = load_fit_predictions(data_dir() / "Nimbus_033021_fits")
        print(len(predictions))  # 43 (F2 failed)
    """
    paths = sorted(Path(fits_dir).glob("*.joblib"))
    return fit_predictions((path.name, legacy.load(path)) for path in paths)


def _add_predictions(
    table: pd.DataFrame, predictions: Mapping[str, Sequence[float]]
) -> pd.DataFrame:
    """Append the six ``Predicted ...`` columns (NaN where a well has no prediction)."""
    table = table.copy()
    for i, column in enumerate(PREDICTION_COLUMNS):
        table[column] = [
            float(predictions[name][i]) if name in predictions else np.nan for name in table["Name"]
        ]
    return table


def predicted_sizes_table(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Rebuild the Application 1 table: reagent volumes, spectra and predicted sizes.

    Recompute route of v0 cells 83-84: the reagent/spectra table
    ``Nirvana_data_processed_033021_amts.csv`` joined with the predictions of the stored
    fits in ``Nimbus_033021_fits/``. Equal to :func:`stored_predicted_sizes_table` in
    every value (A5-09). The CSV is read, not regenerated: it was re-saved by a
    spreadsheet program (values rounded to 9 decimals, e.g. ``rNaBH4 = 0.266666667``),
    and v0 used those rounded values.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        95 wells in file order: ``Name``, the seven reagent volumes, the spectra (string
        wavelength labels), ``tNaBH4``, ``rNaBH4`` and the six ``Predicted ...`` columns.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.application1 import predicted_sizes_table

        table = predicted_sizes_table()
        print(table["Predicted Length Mean"].notna().sum())  # 43
    """
    folder = data_dir(root)
    amounts = pd.read_csv(folder / AMOUNTS_CSV)
    return _add_predictions(amounts, load_fit_predictions(folder / FITS_DIR))


def stored_predicted_sizes_table(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Load the Application 1 table as pickled by the authors (v0 cell 90).

    ``Spectra_amts_predicted_sizes.joblib`` holds a pandas 1.3 DataFrame whose
    prediction columns mix floats and the string ``'NA'``; the strings become NaN and the
    columns float64.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        Same layout as :func:`predicted_sizes_table`.

    Examples
    --------
    .. code-block:: python

        table = stored_predicted_sizes_table()
    """
    table = legacy.load(data_dir(root) / STORED_TABLE)
    for column in PREDICTION_COLUMNS:
        table[column] = pd.to_numeric(table[column].replace("NA", np.nan)).astype(float)
    return table


@dataclass(frozen=True)
class ContourPanel:
    """Data of one Figure 3a-d panel (v0 ``twod_synthesis_visualization``).

    The plot draws ``tricontourf(hq_ratio, silver, values, levels)`` with the points as
    black dots. Points are in v0 row order (A5-07: at the 11 sites holding several
    replicates, Delaunay triangulation keeps one replicate, chosen by order).

    Attributes
    ----------
    parameter : str
        ``'Length Mean'``, ``'Length Std'``, ``'AR Mean'`` or ``'AR Std'``.
    names : list of str
        Well of each point.
    hq_ratio : numpy.ndarray
        Plot x: HQ / initial NaBH4 (``HQ / (rNaBH4 * tNaBH4)``, volume ratio).
    silver : numpy.ndarray
        Plot y: AgNO3 volume (uL).
    values : numpy.ndarray
        Predicted statistic at each point.
    levels : numpy.ndarray
        Filled-contour levels.
    ticks : list of float
        Colour-bar ticks.
    silver_limits : tuple of float
        y-axis limits, ``(0.8 * min, 1.05 * max)`` of Ag over *all* wells of the table.

    Examples
    --------
    .. code-block:: python

        panel = fig3_contour_data(stored_predicted_sizes_table())[0]
        print(panel.parameter, len(panel.values))  # Length Mean 42
    """

    parameter: str
    names: list[str]
    hq_ratio: np.ndarray
    silver: np.ndarray
    values: np.ndarray
    levels: np.ndarray
    ticks: list[float]
    silver_limits: tuple[float, float]


def fig3_contour_data(
    table: pd.DataFrame,
    *,
    exclude: Sequence[str] = ("A4",),
    parameters: Sequence[str] = tuple(FIG3_PARAMETERS),
) -> list[ContourPanel]:
    """Return the points and contour levels of Figure 3a-d.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`stored_predicted_sizes_table` or :func:`predicted_sizes_table`.
    exclude : sequence of str, default ``("A4",)``
        Wells removed before plotting. v0 cell 102 dropped row 6, which is A4 (A5-06).
    parameters : sequence of str, default all four panels
        Keys of :data:`FIG3_PARAMETERS`.

    Returns
    -------
    list of ContourPanel
        One panel per parameter, in order.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.application1 import fig3_contour_data, stored_predicted_sizes_table

        panels = fig3_contour_data(stored_predicted_sizes_table())
        print([(p.parameter, len(p.values)) for p in panels])
    """
    kept = table[~table["Name"].isin(exclude)]
    silver_all = kept["Ag"]
    silver_limits = (
        min(silver_all) - min(silver_all) * 0.2,
        max(silver_all) + max(silver_all) * 0.05,
    )
    panels = []
    for parameter in parameters:
        levels, ticks = FIG3_PARAMETERS[parameter]
        predicted = kept["Predicted " + parameter]
        # v0: np.nonzero(column.replace('NA', 0)) drops wells without a prediction (NaN
        # here, 'NA' in v0) and would also drop an exact zero.
        rows = np.flatnonzero(predicted.fillna(0.0).to_numpy() != 0)
        selected = kept.iloc[rows]
        panels.append(
            ContourPanel(
                parameter=parameter,
                names=list(selected["Name"]),
                hq_ratio=np.asarray(
                    selected["HQ"] / (selected["rNaBH4"] * selected["tNaBH4"]), dtype=float
                ),
                silver=np.asarray(selected["Ag"], dtype=float),
                values=np.array(selected["Predicted " + parameter], dtype=float),
                levels=levels.copy(),
                ticks=list(ticks),
                silver_limits=(float(silver_limits[0]), float(silver_limits[1])),
            )
        )
    return panels
