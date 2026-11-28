"""High-throughput validation run (07/07/2021): data of SI Figure S9.

Port of ``high_throughput_validation_data_processing.ipynb`` cell 8: mean +- standard
deviation of the spectra grouped by CTAB volume (left panel) and by HQ volume (right
panel), each minus the blank well H12.

The averaged spectra come from ``Fact_no_blanks.csv`` (columns ``'450'`` ...), the blank
from ``Fact.csv`` (columns ``'a450'`` ...). No v0 code produces ``Fact_no_blanks.csv``
(A7-31), so whether it is already blank-corrected cannot be checked; v0 subtracts H12
regardless and so does this port. ``Fact.csv`` is what v0 cells 2-4 write (Nimbus sheet
merged with ``Nimbus_070721_pre_clean.csv``); the dataset copy has identical content.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from aunr_sma.config import data_dir

__all__ = ["S9_REAGENTS", "VALIDATION_HT_DIR", "ReagentSlices", "si_s9_data", "si_s9_inputs"]

#: Dataset folder of the validation run.
VALIDATION_HT_DIR: str = "Validation_HT_Run_data"

#: SI Figure S9 panels: reagent -> factor converting uL of stock to mM in the well
#: (v0 ``concs``: CTAB 100/500, HQ 60/500).
S9_REAGENTS: dict[str, float] = {"CTAB": 100 / 500, "HQ": 60 / 500}


@dataclass(frozen=True)
class ReagentSlices:
    """Mean and standard deviation of the spectra at each volume of one reagent.

    Attributes
    ----------
    reagent : str
        ``'CTAB'`` or ``'HQ'``.
    volumes : numpy.ndarray
        Sorted distinct volumes (uL) of the reagent.
    labels : list of str
        Legend labels, ``'<reagent> : <mM>'`` with the concentration rounded to 3
        decimals as in v0 (e.g. ``'CTAB : 10.0'``).
    wavelengths : numpy.ndarray
        450-1300 nm.
    mean : numpy.ndarray
        ``(n_volumes, n_wavelengths)`` mean spectrum minus the H12 blank.
    std : numpy.ndarray
        ``(n_volumes, n_wavelengths)`` sample standard deviation (ddof = 1; NaN for a
        single spectrum), drawn as the band ``mean +- std``.

    Examples
    --------
    .. code-block:: python

        ctab, hq = si_s9_data(*si_s9_inputs())
        print(ctab.labels)
    """

    reagent: str
    volumes: np.ndarray
    labels: list[str]
    wavelengths: np.ndarray
    mean: np.ndarray
    std: np.ndarray


def si_s9_inputs(root: str | os.PathLike[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ``Fact.csv`` and ``Fact_no_blanks.csv`` of the validation run.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    tuple of pandas.DataFrame
        ``(fact, fact_no_blanks)`` as v0 cells 5 and 6 read them.

    Examples
    --------
    .. code-block:: python

        fact, fact_no_blanks = si_s9_inputs()
    """
    folder = data_dir(root) / VALIDATION_HT_DIR
    return pd.read_csv(folder / "Fact.csv"), pd.read_csv(folder / "Fact_no_blanks.csv")


def si_s9_data(
    fact: pd.DataFrame,
    fact_no_blanks: pd.DataFrame,
    reagents: Sequence[str] = tuple(S9_REAGENTS),
) -> list[ReagentSlices]:
    """Group the validation spectra by reagent volume (v0 HT-validation cell 8).

    Parameters
    ----------
    fact : pandas.DataFrame
        ``Fact.csv``; only the blank row (``'Unnamed: 0' == 'H12'``) is used.
    fact_no_blanks : pandas.DataFrame
        ``Fact_no_blanks.csv``: reagent volumes and spectra of the sample wells.
    reagents : sequence of str, default ``("CTAB", "HQ")``
        Keys of :data:`S9_REAGENTS`, one panel each.

    Returns
    -------
    list of ReagentSlices
        One entry per reagent.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.ht_validation import si_s9_data, si_s9_inputs

        panels = si_s9_data(*si_s9_inputs())
    """
    wavelengths = np.arange(450, 1301, 1)
    blank_columns = ["a" + str(int(w)) for w in wavelengths]
    columns = [str(int(w)) for w in wavelengths]
    blank = np.asarray(fact.loc[fact["Unnamed: 0"] == "H12"][blank_columns])[0]
    panels = []
    for reagent in reagents:
        volumes = fact_no_blanks[reagent].unique()
        volumes.sort()
        means, stds, labels = [], [], []
        for volume in volumes:
            selected = fact_no_blanks[fact_no_blanks[reagent] == volume]
            means.append((selected[columns].mean() - blank).to_numpy(dtype=float))
            stds.append(selected[columns].std().to_numpy(dtype=float))
            labels.append(f"{reagent} : {round(volume * S9_REAGENTS[reagent], 3)}")
        panels.append(
            ReagentSlices(reagent, volumes, labels, wavelengths, np.array(means), np.array(stds))
        )
    return panels
