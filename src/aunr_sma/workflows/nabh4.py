"""NaBH4-in-diglyme experiments: data of SI Figures S5 and S6.

- SI Figure S6 ("Impact of NaBH4 Stock Solution"): v0 notebook
  ``NaBH4_in_diglyme_experiments.ipynb`` cells 2, 8, 10, 11 and 14. The plate of
  05/12/2021 is processed with the chain of :mod:`aunr_sma.workflows.plates` over
  450-1149 nm, and wells A1, C1, E1 and G1 are drawn with offsets of 0.2.
- SI Figure S5 ("Aged NaBH4 in Diglyme Comparison"): not the published pair. v0
  (``NaBH4_in_diglyme_experiments_2.ipynb`` cells 8-12) drew two robot wells whose
  records give different synthesis conditions (KI-097); by the author's decision v1
  draws two manual syntheses of one recipe instead, made with a fresh and with a
  7-day-old NaBH4 stock in diglyme, each min-max normalised.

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
    "LAB_EXPERIMENTS_DIR",
    "NABH4_DIR",
    "SI_S5_SAMPLES",
    "Trace",
    "si_s5_data",
    "si_s6_data",
    "stock_solution_run",
]

#: Dataset folder of the 05/12/2021 stock-solution plate (SI Figure S6).
NABH4_DIR: str = "NaBH4_in_diglyme_experiments"
#: Dataset folder of the manual lab syntheses and their tables (SI Figure S5).
LAB_EXPERIMENTS_DIR: str = "Lab_Experiments_And_Visualization"


@dataclass(frozen=True)
class Trace:
    """One plotted spectrum.

    Attributes
    ----------
    label : str
        Legend label.
    wavelengths : numpy.ndarray
        x values (nm).
    values : numpy.ndarray
        y values as plotted (for S6, exactly as v0 plotted them).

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


#: SI Figure S5 samples of ``all_data_071621.csv``: (legend label, sample name).
SI_S5_SAMPLES: tuple[tuple[str, str], ...] = (
    ("Fresh NaBH4 In Diglyme", "020420b"),
    ("7 Day Old NaBH4 Stock In Diglyme", "021120c"),
)


def si_s5_data(root: str | os.PathLike[str] | None = None) -> list[Trace]:
    """Return the two normalised spectra of SI Figure S5 (manual syntheses, KI-097).

    Not the published pair: the robot wells v0 drew (D12 of 06/24/2021, F5 of 06/25/2021)
    record different synthesis conditions, so by the author's decision v1 draws two manual
    syntheses of one recipe (ascorbic-acid route, 100 uL of 1.67 mM NaBH4 in diglyme)
    from the authors' lab table ``all_data_071621.csv``: ``020420b`` (02/04/2020, fresh
    stock) and ``021120c`` (02/11/2020, a fresh dilution of a 7-day-old stock).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    list of Trace
        Fresh stock, then 7-day-old stock, each min-max normalised over 450-1050 nm
        (the recorded spectra end at 1050 nm).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.nabh4 import si_s5_data

        fresh, aged = si_s5_data()
    """
    table = pd.read_csv(data_dir(root) / LAB_EXPERIMENTS_DIR / "all_data_071621.csv")
    table = table.set_index("Name")
    wavelengths = np.arange(450, 1051, 1)
    columns = [f"a{w}" for w in wavelengths]
    traces = []
    for label, sample in SI_S5_SAMPLES:
        spectrum = table.loc[sample, columns].to_numpy(dtype=float)
        spectrum = spectrum - spectrum.min()
        traces.append(Trace(label, wavelengths, spectrum / spectrum.max()))
    return traces
