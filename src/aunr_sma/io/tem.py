"""Measured (TEM) particle sizes: loading, particle selection and truth statistics.

This module ports the paper path of v0's ``Deconvolution_Output.add_tems`` and
``process_tems`` and the notebook code that attached measured sizes to fit
results:

* :func:`read_tem_file` / :func:`particles_from_mat` / :func:`particles_from_table`
  load the per-particle lengths, diameters and aspect ratios of one TEM
  analysis exactly as ``process_tems`` selected them (class-2 particles with a
  fall-back to class 1, every particle for ``majlen``/``minlen`` files, and
  **no** size filter).
* :func:`truth_statistics` reproduces the "true" size statistics v0 used for
  high-throughput samples, including the round-to-0.1 string round trip (A4-11).
* :func:`match_tem_file` reproduces the notebook's substring matching between a
  sample name and the TEM files (A4-34).
* :func:`read_size_table` / :func:`size_table_truth` read the literature size
  table (``Size DF Corrections 11_23.csv``) the way the notebooks did.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat

logger = logging.getLogger(__name__)

#: Particle class kept by v0 for ``lengths`` tables (column 3); 1 is the fall-back.
ROD_CLASS: int = 2
#: v0 switches to class-1 particles when the class-2 mean aspect ratio is below this.
CLASS_SWITCH_AR: float = 1.5


@dataclass(frozen=True)
class TEMSizes:
    """Per-particle sizes measured by TEM for one sample.

    The arrays keep the dtype of the source file (``float64`` for ``lengths``
    tables, ``float32`` for ``majlen``/``minlen`` files): v0 averaged them in
    that dtype, which shapes the published truth values (A4-11).

    Parameters
    ----------
    lengths, diameters, aspect_ratios : numpy.ndarray
        One entry per particle (nm, nm, dimensionless).

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.io.tem import TEMSizes, truth_statistics

        sizes = TEMSizes(np.array([40.0, 42.0]), np.array([10.0, 11.0]), np.array([4.0, 3.8]))
        print(truth_statistics(sizes))
    """

    lengths: np.ndarray
    diameters: np.ndarray
    aspect_ratios: np.ndarray

    def __len__(self) -> int:
        return len(self.lengths)

    @classmethod
    def from_lists(
        cls,
        lengths: Sequence[Any],
        diameters: Sequence[Any],
        aspect_ratios: Sequence[Any],
    ) -> TEMSizes:
        """Build from the ``*_to_hist`` lists stored on v0 result objects.

        Parameters
        ----------
        lengths, diameters, aspect_ratios : sequence
            v0's ``lengths_to_hist``, ``diameters_to_hist`` and ``ars_to_hist``
            (lists of NumPy scalars).

        Returns
        -------
        TEMSizes
            Arrays with the dtype NumPy infers from the scalars, as ``np.mean``
            did in v0.

        Examples
        --------
        .. code-block:: python

            sizes = TEMSizes.from_lists(result.lengths_to_hist, result.diameters_to_hist,
                                        result.ars_to_hist)
        """
        return cls(_as_array(lengths), _as_array(diameters), _as_array(aspect_ratios))


def _as_array(values: Sequence[Any]) -> np.ndarray:
    # An empty v0 list has no dtype; use float64 like np.mean([]) does.
    return np.asarray(values) if len(values) else np.empty(0)


def read_tem_file(path: str | os.PathLike[str]) -> TEMSizes:
    """Read one TEM size file (``.mat`` or ``.csv``) and select its particles.

    Parameters
    ----------
    path : str or os.PathLike
        A file from the dataset's ``TEM_Results`` folder.

    Returns
    -------
    TEMSizes
        The particles v0's ``process_tems`` would have used.

    Raises
    ------
    ValueError
        If the suffix is neither ``.mat`` nor ``.csv``.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir
        from aunr_sma.io.tem import read_tem_file

        sizes = read_tem_file(data_dir() / "TEM_Results" / "A11_Post_Clean.mat")
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".mat":
        return particles_from_mat(loadmat(path))
    if suffix == ".csv":
        return particles_from_table(pd.read_csv(path))
    raise ValueError(f"unsupported TEM file type: {path.name}")


def particles_from_mat(tem_results: Mapping[str, Any]) -> TEMSizes:
    """Select particles from a loaded ``.mat`` TEM result (v0 ``process_tems('mat')``).

    Two layouts exist in the dataset:

    * ``lengths``: an N x >=4 table (length, diameter, aspect ratio, class). The
      class-2 particles are kept; if their mean aspect ratio is below 1.5 the
      class-1 particles are used instead.
    * ``majlen`` / ``minlen``: 1 x N rows of lengths and diameters; every particle
      is kept and the aspect ratio is computed as length / diameter.

    Parameters
    ----------
    tem_results : Mapping
        The dictionary returned by :func:`scipy.io.loadmat`.

    Returns
    -------
    TEMSizes
        Selected particles in file order. No size filter is applied (A4-10a).

    Raises
    ------
    ValueError
        If the file holds both layouts (see Notes).

    Notes
    -----
    v0 quirks preserved: no size filter (A4-10a); ``majlen`` files include every
    particle, spheres too (A4-10b); class 1 is kept after the switch even when its
    mean aspect ratio is lower, with only a warning (A4-10c); a file with neither
    layout gives empty arrays (A4-10e). v0 concatenated the two layouts when both
    were present and then recomputed aspect ratios for *all* particles (A4-10d);
    no dataset file has both keys, so v1 raises instead (WP-ANALYSIS-01).

    Examples
    --------
    .. code-block:: python

        from scipy.io import loadmat
        from aunr_sma.io.tem import particles_from_mat

        sizes = particles_from_mat(loadmat("TEM_Results/Long Rod.mat"))
    """
    has_table = "lengths" in tem_results
    has_rows = "majlen" in tem_results
    if has_table and has_rows:
        raise ValueError(
            "TEM file has both 'lengths' and 'majlen' keys; v0 mixed them (A4-10d) and v1 "
            "does not reproduce that."
        )
    if has_table:
        table = np.asarray(tem_results["lengths"])
        selected = table[table[:, 3] == ROD_CLASS]
        class2_mean_ar = np.mean(selected[:, 2]) if len(selected) else np.nan
        # v0 quirk A4-10c: comparison is False for an empty class 2 (mean is NaN).
        if class2_mean_ar < CLASS_SWITCH_AR:
            selected = table[table[:, 3] == 1]
            if class2_mean_ar > np.mean(selected[:, 2]):
                logger.warning("Really short rods: class-1 particles have an even lower mean AR")
        return TEMSizes(selected[:, 0].copy(), selected[:, 1].copy(), selected[:, 2].copy())
    if has_rows:
        lengths = np.asarray(tem_results["majlen"])[0].copy()
        diameters = np.asarray(tem_results["minlen"])[0].copy()
        # Element-wise division in the file's dtype, as v0's scalar loop did.
        return TEMSizes(lengths, diameters, lengths / diameters[: len(lengths)])
    return TEMSizes(np.empty(0), np.empty(0), np.empty(0))


def particles_from_table(frame: pd.DataFrame) -> TEMSizes:
    """Select particles from a TEM size table (v0 ``process_tems('csv')``).

    Parameters
    ----------
    frame : pandas.DataFrame
        Table read with :func:`pandas.read_csv`. v0 used the columns by
        **position** (0 = length, 1 = diameter, 2 = aspect ratio) and ignored the
        rest (A4-35).

    Returns
    -------
    TEMSizes
        One entry per row.

    Examples
    --------
    .. code-block:: python

        import pandas as pd
        from aunr_sma.io.tem import particles_from_table

        sizes = particles_from_table(pd.read_csv("TEM_Results/Murphy_Run_10_sizes.csv"))
    """
    columns = [frame.iloc[:, i].to_numpy() for i in range(3)]
    return TEMSizes(*columns)


def round_like_table_header(value: Any) -> float:
    """Round a statistic exactly as v0's results-table round trip did (A4-11).

    v0 wrote ``str(round(np.mean(x), 1))`` into a table header and the notebooks
    parsed it back with ``float()``. That is NumPy rounding in the statistic's own
    dtype (``round(np.float64(0.35), 1) == 0.4``; Python's ``round`` gives 0.3),
    followed by a conversion of the shortest decimal representation to float64.
    For ``float32`` statistics (``majlen`` files) the second step matters: the
    result is the float64 closest to the printed decimal, not the float32 value.
    This function reproduces both steps without strings.

    Parameters
    ----------
    value : numpy.floating
        A ``np.mean`` or ``np.std`` result.

    Returns
    -------
    float
        Equal to ``float(str(round(value, 1)))`` (NaN stays NaN).

    Examples
    --------
    .. code-block:: python

        import numpy as np
        from aunr_sma.io.tem import round_like_table_header

        assert round_like_table_header(np.float64(37.45)) == 37.4   # NumPy, not Python, rounding
        assert round_like_table_header(np.float32(115.8)) == 115.8  # not 115.80000305...
    """
    rounded = np.round(value, 1)
    # Rounding the float64 image of the rounded value again lands on the float64
    # nearest to the printed decimal k/10; for float64 input it is a no-op.
    return float(np.round(np.float64(rounded), 1))


def _mean_std(values: np.ndarray) -> tuple[Any, Any]:
    if len(values) == 0:
        return np.float64(np.nan), np.float64(np.nan)
    return np.mean(values), np.std(values)


def truth_statistics(sizes: TEMSizes) -> list[float]:
    """Measured size statistics as v0 used them for high-throughput samples.

    Parameters
    ----------
    sizes : TEMSizes
        Particles from :func:`read_tem_file` (or from a stored result).

    Returns
    -------
    list of float
        ``[length mean, length SD, diameter mean, diameter SD, AR mean, AR SD]``.
        Means use ``np.mean`` and SDs ``np.std`` (ddof = 0) in the data's dtype,
        then :func:`round_like_table_header` (A4-11). Empty input gives NaNs, as
        v0's ``'nan(nan) ...'`` header did.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.tem import read_tem_file, truth_statistics

        truth = truth_statistics(read_tem_file("TEM_Results/A11_Post_Clean.mat"))
        # [37.5, 12.2, 10.2, 2.8, 3.8, 1.2]
    """
    values: list[float] = []
    for data in (sizes.lengths, sizes.diameters, sizes.aspect_ratios):
        mean, std = _mean_std(data)
        values.extend([round_like_table_header(mean), round_like_table_header(std)])
    return values


def v0_file_order(paths: Sequence[str | os.PathLike[str]]) -> list[Path]:
    """Sort paths in the order v0's ``glob`` returned them on Windows (NTFS).

    NTFS lists a directory by upper-cased file name, so for example
    ``C4_nimbus_052621`` comes before ``C4_Post_Clean``. Every selection by
    position and every "last match wins" rule in v0 depends on this order.

    Parameters
    ----------
    paths : sequence of str or os.PathLike
        Files from one directory.

    Returns
    -------
    list of pathlib.Path
        The paths in v0 order.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.tem import v0_file_order

        files = v0_file_order(folder.glob("*.joblib"))
    """
    return sorted((Path(p) for p in paths), key=lambda p: p.name.upper())


def match_tem_file(name: str, tem_paths: Sequence[str | os.PathLike[str]]) -> Path | None:
    """Find the TEM file v0 attached to a sample (substring match, last wins).

    v0's notebooks looped over ``glob('TEM_Results/*.mat')`` and called
    ``add_tems``/``process_tems`` for every path containing the sample name, so
    the last match in glob order determined the TEM data (A4-34, A5-15). For
    example ``B3_Post_Clean`` gets ``B3_Post_Clean_Sonic_0720.mat``.

    Parameters
    ----------
    name : str
        Sample name (``DeconvolutionOutput.name``).
    tem_paths : sequence of str or os.PathLike
        Candidate files, in v0 order (see :func:`v0_file_order`).

    Returns
    -------
    pathlib.Path or None
        The last file whose name contains ``name``; ``None`` if there is none.

    Notes
    -----
    v0 tested the full Windows path; v1 tests the file name only. The two agree
    for every sample in the dataset because no sample name occurs in the
    directory part of the path.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir
        from aunr_sma.io.tem import match_tem_file, v0_file_order

        mats = v0_file_order((data_dir() / "TEM_Results").glob("*.mat"))
        path = match_tem_file("B3_Post_Clean", mats)
    """
    matches = [Path(p) for p in tem_paths if name in Path(p).name]
    if len(matches) > 1:
        logger.warning(
            "%s matches %d TEM files; v0 used the last one (%s)",
            name,
            len(matches),
            matches[-1].name,
        )
    return matches[-1] if matches else None


def read_size_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the literature size table (``Size DF Corrections 11_23.csv``).

    Parameters
    ----------
    path : str or os.PathLike
        CSV with a ``Name`` column followed by the six size statistics.

    Returns
    -------
    pandas.DataFrame
        The table as :func:`pandas.read_csv` returns it. v0 used pandas < 1.3,
        whose legacy float parser can differ from today's by one ulp; this is a
        known, negligible difference (see the build brief).

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir
        from aunr_sma.io.tem import read_size_table

        table = read_size_table(data_dir() / "Size DF Corrections 11_23.csv")
    """
    return pd.read_csv(path)


def size_table_truth(table: pd.DataFrame, name: str) -> list[np.float64] | None:
    """Look up a sample's reported sizes the way v0's notebooks did.

    Parameters
    ----------
    table : pandas.DataFrame
        From :func:`read_size_table`.
    name : str
        Sample name; compared for equality with the ``Name`` column.

    Returns
    -------
    list of numpy.float64 or None
        The six values after the ``Name`` column, from the first matching row
        (missing values are NaN); ``None`` if the name is absent.

    Examples
    --------
    .. code-block:: python

        truth = size_table_truth(table, "Xingchen_Figure3_black")
    """
    rows = table.loc[table["Name"] == name]
    if rows.empty:
        return None
    return [np.asarray(rows[column])[0] for column in table.columns[1:]]
