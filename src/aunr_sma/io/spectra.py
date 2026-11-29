"""Read absorption spectra from CSV files and derive sample names.

Both functions reproduce v0 behaviour that shapes published results:

* :func:`read_spectrum_csv` lets pandas infer a header, so the first data row
  of a header-less file is consumed as column names (v0 quirk A1-02).
* :func:`sample_name` derives the sample name from the first ``.`` in the
  path below the input root, as v0's ``Absorption_decon.__init__`` did
  (v0 quirk A1-03 / KI-007).

Known issue (WP-CORE-01): the paper's stored results were parsed with the
pre-1.3 pandas ("legacy") float parser. pandas 3 only offers the default
parser, so a re-parsed CSV can differ from the stored input by 1 ulp. To
reproduce a stored fit exactly, re-fit from the arrays stored in the result
(``inputted_spectrum`` and ``wavelengths``) instead of the CSV.
"""

import logging
import os
from collections.abc import Iterable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

#: Characters v0 treats as path separators when it walks back from the first ``.``.
_SEPARATORS = "\\/"


def read_spectrum_csv(path: str | os.PathLike[str]) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column (wavelength, absorbance) spectrum CSV like v0.

    v0: ``Absorption_decon.__init__`` L188-192.

    Parameters
    ----------
    path : str or os.PathLike
        CSV file. Column 0 holds wavelengths (nm), column 1 absorbance.

    Returns
    -------
    wavelengths : numpy.ndarray
        Column 0 as a writable float array (a copy; v0 rounded the DataFrame's
        own buffer in place, which pandas copy-on-write no longer allows).
    absorbance : numpy.ndarray
        Column 1 minus its minimum (v0's first baseline subtraction).

    Notes
    -----
    The header is inferred by pandas (v0 quirk A1-02): for the 212 of 216
    header-less paper CSVs the first data row becomes the header and is
    dropped. The default pandas float parser is used (WP-CORE-01).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.spectra import read_spectrum_csv

        wavelengths, absorbance = read_spectrum_csv("Long Rod.csv")
    """
    # v0 quirk A1-02: header inferred, so the first row of a header-less file is lost; preserved.
    data = pd.read_csv(path)
    wavelengths = data.iloc[:, 0].to_numpy(copy=True)
    column = data.iloc[:, 1].to_numpy()
    # Builtin min, as in v0 (same value as np.min for NaN-free data).
    absorbance = column - min(column)
    logger.debug("read %s: %d points, header %r", path, len(wavelengths), list(data.columns))
    return wavelengths, absorbance


def sample_name(path: str | os.PathLike[str], root: str | os.PathLike[str] | None = None) -> str:
    r"""Derive the sample name from a spectrum path with v0's rule.

    v0: ``Absorption_decon.__init__`` L194-201. v0 took the text between the
    first ``.`` anywhere in the path and the closest ``/`` or ``\`` before it.
    Here the same rule is applied to the path *relative to* ``root``, which
    gives v0's names for every input v0 saw (its data root had no dots) while
    a dot in a user's own parent directories cannot change the names.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the spectrum file.
    root : str or os.PathLike, optional
        Input root the caller iterates over (e.g. the folder passed to a
        batch run). Defaults to the file's own directory, i.e. the rule is
        applied to the file name only.

    Returns
    -------
    str
        The sample name; it is the key used to join true sizes and TEM files
        and part of the saved result file names.

    Raises
    ------
    ValueError
        If the part of the path below ``root`` contains no ``.``.

    Notes
    -----
    v0 quirk A1-03 / KI-007 is preserved below ``root``: a ``.`` in a
    sub-directory name ends the name early, and so does a second ``.`` in the
    file name. In the paper's unlabeled-literature tree 501 inputs map to 304
    names (e.g. every file under ``"Li et al. Seedless .../"`` is named
    ``"Li et al"``), so their results overwrite each other on save; this
    shapes the published Fig 3i-l. :func:`find_name_collisions` reports such
    clashes. A name never wraps around the start of the relative path (v0
    wrapped around the string end there, giving a garbled name or an
    IndexError; WP-CORE-03).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.spectra import sample_name

        sample_name("data/All Spectra Corrected 11_23/Long Rod.csv")  # 'Long Rod'
        sample_name(
            "lit/Li et al. Seedless synthesis/No Size Information/Fig2_red.csv", root="lit"
        )  # 'Li et al'
    """
    text = os.fspath(path)
    if root is None:
        # Default root: the file's directory (split on both separators, as v0 did).
        relative = text[max(text.rfind("/"), text.rfind("\\")) + 1 :]
    else:
        relative = os.path.relpath(text, os.fspath(root))
    # v0 quirk A1-03 / KI-007: the name ends at the FIRST '.' of the (relative) path; preserved.
    period_index = relative.index(".")
    start = period_index
    # Walk back from the first '.' to the closest separator (v0 L196-200).
    while start > 0 and relative[start - 1] not in _SEPARATORS:
        start -= 1
    return relative[start:period_index]


def find_name_collisions(
    paths: Iterable[str | os.PathLike[str]], root: str | os.PathLike[str] | None = None
) -> dict[str, list[str]]:
    """Find inputs that map to the same sample name and log a warning.

    Results are saved under file names built from the sample name, so inputs
    sharing a name overwrite each other (v0 behaviour, KI-007). This function
    only reports the clashes; it changes nothing.

    Parameters
    ----------
    paths : iterable of str or os.PathLike
        Spectrum files of one batch.
    root : str or os.PathLike, optional
        Input root, as passed to :func:`sample_name`.

    Returns
    -------
    dict
        ``{name: [paths...]}`` for every name shared by two or more inputs.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.spectra import find_name_collisions

        clashes = find_name_collisions(csv_paths, root="unlabeled_spec_from_lit")
    """
    by_name: dict[str, list[str]] = {}
    for path in paths:
        by_name.setdefault(sample_name(path, root), []).append(os.fspath(path))
    collisions = {name: group for name, group in by_name.items() if len(group) > 1}
    for name, group in collisions.items():
        logger.warning(
            "%d inputs share the sample name %r; their saved results overwrite each other "
            "(v0 behaviour, KI-007): %s",
            len(group),
            name,
            group,
        )
    return collisions
