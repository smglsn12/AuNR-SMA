"""High-throughput plate processing: plate-reader files, NIRVANA spectra, Nimbus amounts.

This module ports the processing chain of the v0 notebook
``raw_data_analysis_unlabeled_HT_run.ipynb`` (cells 0, 2, 15, 19, 21 and 23) that
turned the raw spectra of the unlabeled high-throughput run of 03/31/2021 into the
Application 1 input table (``Nirvana_data_processed_033021_amts.csv``). The same
chain, with a shorter wavelength window, produced the NaBH4-in-diglyme table behind
SI Figure S6 (see :mod:`aunr_sma.workflows.nabh4`).

The chain is:

1. :func:`read_plate` reads the BioTek Synergy plate-reader export (v0 ``get_plate``).
2. :func:`read_nirvana` reads the NIRVANA (NIR spectrometer) export.
3. :func:`detector_step` measures the detector-change step between 1000 and 1001 nm
   for every well (v0 cell 19, variable ``diff``).
4. :func:`stitch_and_baseline` cuts the 450 nm .. ``last_wavelength_nm`` window, adds
   the step to the part from 1001 nm on and subtracts the window minimum (v0 cell 21).
5. :func:`merge_amounts` joins the spectra with the Nimbus reagent volumes and adds the
   total (``tNaBH4``) and first-addition fraction (``rNaBH4``) of NaBH4 (v0 cell 23).

Rows are matched by position, not by well name (v0 quirk A7-22): NIRVANA row ``i`` and
plate-reader row ``i`` are assumed to be the same well, and the processed row takes the
plate-reader well name. This holds for the paper's files (both are row-major A1..H12).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from aunr_sma.config import data_dir

logger = logging.getLogger(__name__)

__all__ = [
    "UNLABELED_HT_DIR",
    "detector_step",
    "merge_amounts",
    "process_ht_plate",
    "read_nirvana",
    "read_plate",
    "stitch_and_baseline",
    "unlabeled_ht_run",
]

#: Dataset folder with the raw files of the unlabeled high-throughput run (03/31/2021).
UNLABELED_HT_DIR: str = "Unlabeled_HT_Run_Raw_data"

# Plate-reader rows and the value written for detector overflow (v0 get_plate).
_ROW_LETTERS = "ABCDEFGH"
_OVERFLOW_TOKEN = "OVRFLW"
_OVERFLOW_VALUE = 4

# Fixed column positions used by v0 (cells 19 and 21). NIRVANA spectra start at
# 350 nm and plate-reader spectra at 300 nm, both with a 1 nm step, so:
_NIRVANA_FIRST_NM = 350.0
_PLATE_FIRST_NM = 300.0
_NIRVANA_WINDOW_START = 100  # 450 nm
_NIRVANA_STEP_COLUMN = 651  # 1001 nm: first column of the second detector
_NIRVANA_OFFSET_STOP = 650  # 999 nm is the last column of the plate-reader overlap
_PLATE_WINDOW_START = 150  # 450 nm


def read_plate(
    path: str | os.PathLike[str],
    search: str = "Spectrum Read",
    *,
    n_rows: int = 8,
    n_columns: int = 12,
    separator: str = "\t",
    encoding: str = "cp1252",
) -> pd.DataFrame:
    """Read an absorbance spectrum plate from a BioTek Synergy text export.

    Port of the v0 helper ``get_plate`` for absorbance reads (the only use on a paper
    path). The wavelengths come from the ``Read`` line of the procedure summary
    (``(A) Spectrum [300nm to 999nm by 1]``); every data line that contains ``search``
    holds one wavelength for one plate row. ``OVRFLW`` (detector overflow) is stored
    as 4.0, as in v0.

    Parameters
    ----------
    path : str or os.PathLike
        Plate-reader text export, e.g. ``03312021_AuNR_nd (0001).txt``.
    search : str, default ``"Spectrum Read"``
        Text that marks the data lines (the last field reads ``Spectrum Read#1``).
    n_rows, n_columns : int, default 8 and 12
        Plate geometry.
    separator : str, default tab
        Field separator.
    encoding : str, default ``"cp1252"``
        Text encoding. The instrument PC ran Windows; the paper's files are plain
        ASCII, so any ASCII-compatible encoding reads them identically.

    Returns
    -------
    pandas.DataFrame
        One row per well, named ``A1`` .. ``H12`` in row-major order; one float64
        column per wavelength (float labels in nm).

    Raises
    ------
    ValueError
        If the file has no absorbance ``Read`` line or a data line is malformed. v0
        silently fell back to a 250-700 nm axis or misaligned the wells instead.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir
        from aunr_sma.workflows.plates import read_plate

        plate = read_plate(data_dir() / "Unlabeled_HT_Run_Raw_data" / "03312021_AuNR_nd (0001).txt")
        print(plate.shape)  # (96, 700)
    """
    with open(path, encoding=encoding) as handle:
        lines = handle.read().split("\n")

    wavelengths: np.ndarray | None = None
    plate_data: list[list[list[float]]] = [[[] for _ in range(n_columns)] for _ in range(n_rows)]
    for line in lines:
        fields = line.split(separator)
        if "Read" in fields:
            # "Read:  (A) Spectrum [300nm to 999nm by 1]" -> np.arange(300.0, 1000.0, 1.0)
            words = fields[1].split(" ")
            if "(A)" in words:
                limits = [float(word.strip("[").strip("nm")) for word in words if "nm" in word]
                steps = [
                    float(words[i + 1].strip("]")) for i in range(len(words)) if words[i] == "by"
                ]
                wavelengths = np.arange(limits[0], limits[1] + 1, steps[0])
        if search in line and separator in line:
            if "#" not in fields[-1]:
                raise ValueError(f"{path}: malformed data line {line!r}")
            row = _ROW_LETTERS.index(fields[0])
            tokens = [field for field in fields if field != ""]
            # tokens = [row letter, n_columns readings, "Spectrum Read#1"]
            if len(tokens) != n_columns + 2:
                raise ValueError(f"{path}: expected {n_columns} readings in line {line!r}")
            for column, token in enumerate(tokens[1:-1]):
                plate_data[row][column].append(
                    _OVERFLOW_VALUE if token == _OVERFLOW_TOKEN else float(token)
                )
    if wavelengths is None:
        raise ValueError(f"{path}: no absorbance 'Read' line found")

    index = [
        f"{letter}{column + 1}" for letter in _ROW_LETTERS[:n_rows] for column in range(n_columns)
    ]
    values = np.array([column for row in plate_data for column in row])
    logger.debug("read_plate %s: %s", path, values.shape)
    return pd.DataFrame(values, index, wavelengths)


def read_nirvana(path: str | os.PathLike[str]) -> pd.DataFrame:
    r"""Read a NIRVANA spectrometer export (tab separated, one column per well).

    Same call as v0 (``read_csv(header=0, index_col=0, delimiter='\\t').transpose()``).
    The file's trailing tab produces an all-NaN last row (``'Unnamed: 97'``), which is
    kept so that row positions match v0.

    Parameters
    ----------
    path : str or os.PathLike
        NIRVANA export, e.g. ``04012021_AuNR_nd.txt``.

    Returns
    -------
    pandas.DataFrame
        One row per well (``A01`` .. ``H12`` plus the NaN row), one column per
        wavelength (float labels from 350 nm in 1 nm steps).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir
        from aunr_sma.workflows.plates import read_nirvana

        nirvana = read_nirvana(data_dir() / "Unlabeled_HT_Run_Raw_data" / "04012021_AuNR_nd.txt")
    """
    return pd.read_csv(path, header=0, index_col=0, delimiter="\t").transpose()


def _check_axis(columns: pd.Index, first_nm: float, what: str) -> None:
    """Check that ``columns`` start at ``first_nm`` with 1 nm steps (v0 slices by position)."""
    expected = first_nm + np.arange(len(columns))
    if not np.array_equal(np.asarray(columns, dtype=float), expected):
        raise ValueError(f"{what} wavelengths must start at {first_nm} nm in 1 nm steps")


def detector_step(nirvana: pd.DataFrame, n_wells: int = 95) -> list[float]:
    """Measure the detector-change step between 1000 and 1001 nm for each well.

    v0 (unlabeled HT notebook cell 19)::

        step = (A[1000] - A[1001]) - mean(A[999] - A[1000], A[1001] - A[1002])

    i.e. the jump across the detector boundary minus the local slope. Four single
    points enter, so the estimate is noise sensitive (A7-23).

    Parameters
    ----------
    nirvana : pandas.DataFrame
        Output of :func:`read_nirvana`.
    n_wells : int, default 95
        Number of leading rows to process (v0: all wells except H12, the blank).

    Returns
    -------
    list of float
        One step per well, to be *added* to the absorbance from 1001 nm on.

    Examples
    --------
    .. code-block:: python

        step = detector_step(nirvana)
        print(step[0])  # -0.005955000000000016 for well A1 of the 03/31/2021 run
    """
    _check_axis(nirvana.columns, _NIRVANA_FIRST_NM, "NIRVANA")
    steps = []
    for nx in range(n_wells):
        # columns 649..652 = 999..1002 nm; v0 operation order kept
        diff1, diff2, diff3 = (
            nirvana.iloc[nx, 649] - nirvana.iloc[nx, 650],
            nirvana.iloc[nx, 650] - nirvana.iloc[nx, 651],
            nirvana.iloc[nx, 651] - nirvana.iloc[nx, 652],
        )
        steps.append(diff2 - np.average([diff1, diff3]))
    return steps


def stitch_and_baseline(
    nirvana: pd.DataFrame,
    plate: pd.DataFrame,
    step: Sequence[float],
    *,
    last_wavelength_nm: float = 1300.0,
    n_wells: int = 95,
) -> pd.DataFrame:
    """Cut the 450 nm .. ``last_wavelength_nm`` window, correct the step, zero the minimum.

    v0 (unlabeled HT notebook cell 21, NaBH4 notebook cell 10), for each well::

        offset = mean(plate[450..999] - plate_blank[450..999] - nirvana[450..999])
        data = concat(nirvana[450..1000], nirvana[1001..last] + step)
        data = data - offset
        data = data - data.min()

    The plate-reader offset cancels algebraically (A7-20) but is applied anyway so the
    floating-point result is identical to v0. Because the minimum is taken over the
    window, the result depends on ``last_wavelength_nm`` (A7-21): the Application 1
    inputs use 1300 nm, SI Figure S6 uses 1149 nm.

    Parameters
    ----------
    nirvana : pandas.DataFrame
        Output of :func:`read_nirvana` (350 nm first column, 1 nm steps).
    plate : pandas.DataFrame
        Output of :func:`read_plate` (300 nm first column, 1 nm steps); its last row
        is the blank well.
    step : sequence of float
        Output of :func:`detector_step`.
    last_wavelength_nm : float, default 1300.0
        Last wavelength of the window (inclusive).
    n_wells : int, default 95
        Number of leading rows to process.

    Returns
    -------
    pandas.DataFrame
        One float64 row per well, named after the plate-reader well (A7-22: rows are
        matched by position), one column per wavelength.

    Examples
    --------
    .. code-block:: python

        spectra = stitch_and_baseline(nirvana, plate, detector_step(nirvana))
        print(spectra.loc["A2", 450.0])  # 0.430382 (03/31/2021 run, 1300 nm window)
    """
    _check_axis(nirvana.columns, _NIRVANA_FIRST_NM, "NIRVANA")
    _check_axis(plate.columns, _PLATE_FIRST_NM, "plate-reader")
    stop = nirvana.columns.get_loc(last_wavelength_nm) + 1
    columns = nirvana.columns[_NIRVANA_WINDOW_START:stop]
    rows = []
    for nx in range(n_wells):
        overlap = (
            plate.iloc[nx, _PLATE_WINDOW_START:]
            - plate.iloc[-1, _PLATE_WINDOW_START:]
            - nirvana.iloc[nx, _NIRVANA_WINDOW_START:_NIRVANA_OFFSET_STOP]
        )
        # v0 quirk A7-20: this offset cancels out below; kept for bit-identical floats
        offset = np.average(overlap)
        data = pd.Series(
            np.concatenate(
                (
                    nirvana.iloc[nx, _NIRVANA_WINDOW_START:_NIRVANA_STEP_COLUMN],
                    nirvana.iloc[nx, _NIRVANA_STEP_COLUMN:stop] + step[nx],
                )
            ),
            index=columns,
            name=plate.index[nx],
        )
        data = data - offset
        data = data - data.min()
        rows.append(data)
    # Replaces v0's row-by-row DataFrame.append (removed in pandas 2); values unchanged.
    return pd.DataFrame(rows, columns=columns, dtype=float)


def merge_amounts(amounts: pd.DataFrame, spectra: pd.DataFrame) -> pd.DataFrame:
    """Join the Nimbus reagent volumes with the processed spectra.

    v0 (unlabeled HT notebook cell 23)::

        merged = pd.merge(amounts.iloc[:-1], spectra, left_index=True, right_index=True)
        merged["tNaBH4"] = merged["NaBH4"] + merged["NaBH4_2nd"]
        merged["rNaBH4"] = merged["NaBH4"] / merged["tNaBH4"]

    ``amounts.iloc[:-1]`` was meant to drop H12 but drops whatever the last row is
    (A7-38); the inner join drops H12 anyway. Row order follows pandas 1.3: when the
    amounts index has duplicates (the Nimbus sheet of 03/31/2021 ends in blank rows,
    whose index is NaN) the joined rows come out sorted by well name (``A1, A10, A11,
    A12, A2, ...``); otherwise they keep the amounts order. pandas >= 2 never sorts here,
    so the sort is applied explicitly.

    Parameters
    ----------
    amounts : pandas.DataFrame
        Nimbus input sheet read with ``index_col=0`` (columns ``H2O, CTAB, Au, Ag, HQ,
        NaBH4, NaBH4_2nd``; volumes in uL).
    spectra : pandas.DataFrame
        Output of :func:`stitch_and_baseline`.

    Returns
    -------
    pandas.DataFrame
        Amount columns, wavelength columns, ``tNaBH4`` and ``rNaBH4``.

    Examples
    --------
    .. code-block:: python

        table = merge_amounts(amounts, spectra)
        print(table.loc["A12", ["tNaBH4", "rNaBH4"]])
    """
    left = amounts.iloc[:-1, :]
    merged = pd.merge(left, spectra, left_index=True, right_index=True)
    if not left.index.is_unique:
        # pandas 1.3 joined a non-unique left index via a sorted factorisation
        merged = merged.sort_index(kind="stable")
    merged["tNaBH4"] = merged["NaBH4"] + merged["NaBH4_2nd"]
    merged["rNaBH4"] = merged["NaBH4"] / merged["tNaBH4"]
    return merged


def process_ht_plate(
    nirvana: pd.DataFrame,
    plate: pd.DataFrame,
    amounts: pd.DataFrame,
    *,
    last_wavelength_nm: float = 1300.0,
    n_wells: int = 95,
) -> pd.DataFrame:
    """Run the full v0 processing chain on one plate (step, stitch, baseline, merge).

    Parameters
    ----------
    nirvana, plate, amounts : pandas.DataFrame
        Outputs of :func:`read_nirvana`, :func:`read_plate` and the Nimbus input sheet.
    last_wavelength_nm : float, default 1300.0
        Last wavelength of the processing window (see :func:`stitch_and_baseline`).
    n_wells : int, default 95
        Number of leading wells to process (all but the blank H12).

    Returns
    -------
    pandas.DataFrame
        The processed table, as v0's ``Nirvana2_scmerge``.

    Examples
    --------
    .. code-block:: python

        table = process_ht_plate(nirvana, plate, amounts, last_wavelength_nm=1149.0)
    """
    step = detector_step(nirvana, n_wells)
    spectra = stitch_and_baseline(
        nirvana, plate, step, last_wavelength_nm=last_wavelength_nm, n_wells=n_wells
    )
    return merge_amounts(amounts, spectra)


def unlabeled_ht_run(
    root: str | os.PathLike[str] | None = None, *, last_wavelength_nm: float = 1300.0
) -> pd.DataFrame:
    """Process the unlabeled high-throughput run of 03/31/2021 from its raw files.

    With the default 1300 nm window this reproduces the Application 1 input table
    (``Nirvana_data_processed_033021_amts.csv``, before it was re-saved by a spreadsheet
    program, see the workflows report); 1149 nm gives the second version the v0 notebook
    displayed (A7-21).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).
    last_wavelength_nm : float, default 1300.0
        Last wavelength of the processing window.

    Returns
    -------
    pandas.DataFrame
        95 wells (sorted by name) with amounts, spectra, ``tNaBH4`` and ``rNaBH4``.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.plates import unlabeled_ht_run

        table = unlabeled_ht_run()
        print(table.loc["A2", 450.0])  # 0.430382
    """
    folder = data_dir(root) / UNLABELED_HT_DIR
    plate = read_plate(folder / "03312021_AuNR_nd (0001).txt")
    nirvana = read_nirvana(folder / "04012021_AuNR_nd.txt")
    amounts = pd.read_csv(folder / "Nimbus input 03312021.csv", index_col=0)
    return process_ht_plate(nirvana, plate, amounts, last_wavelength_nm=last_wavelength_nm)
