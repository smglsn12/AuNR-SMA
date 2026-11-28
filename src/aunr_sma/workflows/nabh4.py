"""NaBH4-in-diglyme experiments: data of SI Figures S5 and S6.

- SI Figure S6 ("Impact of NaBH4 Stock Solution"): v0 notebook
  ``NaBH4_in_diglyme_experiments.ipynb`` cells 2, 8, 10, 11 and 14. The plate of
  05/12/2021 is processed with the chain of :mod:`aunr_sma.workflows.plates` over
  450-1149 nm, and wells A1, C1, E1 and G1 are drawn with offsets of 0.2.
- SI Figure S5 ("Aged NaBH4 in Diglyme Comparison"): v0 notebook
  ``NaBH4_in_diglyme_experiments_2.ipynb`` cells 8-12. Well D12 of 06/24/2021 (fresh
  stock) and well F5 of 06/25/2021 (one-day-old stock), each min-max normalised.

v0 never defined the detector-step variable ``diff`` in the S6 notebook (A7-18). The
step formula of the unlabeled HT notebook (cell 19, :func:`~aunr_sma.workflows.plates.
detector_step`) reproduces the authors' stored ``Nirvana_data_processed.csv`` of that
folder bit for bit, so it is the formula they used.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aunr_sma.config import data_dir
from aunr_sma.workflows.plates import process_ht_plate, read_nirvana, read_plate

__all__ = [
    "NABH4_DIR",
    "NABH4_STOCK_AGE_DIR",
    "Trace",
    "si_s5_data",
    "si_s6_data",
    "stock_solution_run",
]

#: Dataset folder of the 05/12/2021 stock-solution plate (SI Figure S6).
NABH4_DIR: str = "NaBH4_in_diglyme_experiments"
#: Dataset folder of the 06/2021 stock-age plates (SI Figure S5).
NABH4_STOCK_AGE_DIR: str = "NaBH4_in_diglyme_experiments_2"


@dataclass(frozen=True)
class Trace:
    """One plotted spectrum.

    Attributes
    ----------
    label : str
        Legend label used by v0.
    wavelengths : numpy.ndarray
        x values (nm).
    values : numpy.ndarray
        y values, exactly as v0 plotted them.

    Examples
    --------
    .. code-block:: python

        trace = si_s5_data()[0]
        print(trace.label, trace.values.max())  # Fresh NaBH4 In Diglyme 1.0
    """

    label: str
    wavelengths: np.ndarray
    values: np.ndarray


def stock_solution_run(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Process the 05/12/2021 NaBH4 stock-solution plate (450-1149 nm window).

    Reproduces ``NaBH4_in_diglyme_experiments/Nirvana_data_processed.csv`` exactly.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        95 wells (Nimbus sheet order) with amounts, spectra, ``tNaBH4`` and ``rNaBH4``.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.nabh4 import stock_solution_run

        table = stock_solution_run()
        print(table.loc["A1", 450.0])
    """
    folder = data_dir(root) / NABH4_DIR
    plate = read_plate(folder / "05122021_AuNR_nd (0001).txt")
    # v0 cell 2 reads only the eight leading columns (the sheet has empty extra columns)
    amounts = pd.read_csv(folder / "Nimbus Input 05122021.csv", index_col=0, usecols=range(8))
    nirvana = read_nirvana(folder / "05122021_AuNR_nd.txt")
    return process_ht_plate(nirvana, plate, amounts, last_wavelength_nm=1149.0)


def si_s6_data(table: pd.DataFrame) -> list[Trace]:
    """Return the four stacked spectra of SI Figure S6 (v0 NaBH4 notebook cell 14).

    Parameters
    ----------
    table : pandas.DataFrame
        Output of :func:`stock_solution_run`.

    Returns
    -------
    list of Trace
        Wells A1, C1, E1, G1 over 450-1149 nm, offset by 0, 0.2, 0.4 and 0.6 (the offset
        is accumulated as ``num += 0.2``, as in v0).

    Examples
    --------
    .. code-block:: python

        traces = si_s6_data(stock_solution_run())
    """
    wavelengths = np.arange(450.0, 1150.0, 1.0)
    traces = []
    offset = 0
    for row in "ACEG":
        well = f"{row}1"
        values = table.loc[well, wavelengths] + offset
        traces.append(Trace(well, wavelengths, values.to_numpy(dtype=float)))
        offset += 0.2
    return traces


def _normalised_well(path: os.PathLike[str], well: str, columns: list[str]) -> np.ndarray:
    """Min-max normalise one well of a processed NIRVANA table (v0 NaBH4_2 cell 11)."""
    table = pd.read_csv(path).rename(columns={"Unnamed: 0": "Name"})
    spectrum = np.asarray(table.loc[table["Name"] == well][columns])[0]
    spectrum = spectrum - spectrum.min()
    return spectrum / spectrum.max()


def si_s5_data(root: str | os.PathLike[str] | None = None) -> list[Trace]:
    """Return the two normalised spectra of SI Figure S5 (v0 NaBH4_2 cells 11-12).

    The inputs are the authors' processed tables ``06242021_AuNR_Nirvana.csv`` and
    ``06252021_AuNR_Nirvana.csv``; no code in v0 produces them (A7-26). The caption's
    claim that both wells had the same conditions is not checked by v0 (A7-27).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    list of Trace
        Fresh stock (06/24/2021, well D12) and one-day-old stock (06/25/2021, well F5),
        450-1149 nm.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.nabh4 import si_s5_data

        fresh, aged = si_s5_data()
    """
    folder = data_dir(root) / NABH4_STOCK_AGE_DIR
    wavelengths = np.arange(450, 1150, 1)
    columns = [str(w) for w in wavelengths]
    return [
        Trace(
            "Fresh NaBH4 In Diglyme",
            wavelengths,
            _normalised_well(folder / "06242021_AuNR_Nirvana.csv", "D12", columns),
        ),
        Trace(
            "1 Day Old NaBH4 In Diglyme",
            wavelengths,
            _normalised_well(folder / "06252021_AuNR_Nirvana.csv", "F5", columns),
        ),
    ]
