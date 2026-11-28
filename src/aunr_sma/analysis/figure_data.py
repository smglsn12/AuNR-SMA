"""Numbers behind the paper panels that are computed from stored results.

One function per panel (or group of panels sharing one computation). Each
returns exactly what v0 plotted, with no plotting. The data sets are the
stored v0 results shipped with the dataset; paths are relative to
:func:`aunr_sma.config.data_dir`.

Panel map (paper numbering; v0 file names used draft numbers, A6-29):

==============  =====================================  =============================
Panel           Function                               v0 source
==============  =====================================  =============================
Fig 2b-d, S1b-d :func:`fig2_size_distributions`        Figure 1 nb cell 6
Fig 2e-h        :func:`fig2_parity`                    AuNR_SMA cells 55/58/60-63
Fig 2i          :func:`fig2i_overlaps`                 AuNR_SMA cell 64; flowchart c10
Fig 3i-l        :func:`fig3_unlabeled_histograms`      AuNR_SMA cells 37-50
Fig 4b, 4d, 4e  :func:`fig4_example_spectra`           AuNR_SMA cells 74-76
Fig 4j          :func:`fig4j_edge_cutoff`              Edge cells 17-22
Fig 4k          :func:`fig4k_cutoff_type`              flowchart cells 10-23
Fig 4l          :func:`fig4l_fit_uncertainty`          flowchart cells 6-24
SI S1e-g        :func:`si_s1_overlap_illustration`     Figure 1 nb cell 13
SI S2           :func:`si_s2_projection_examples`      Figure 1 nb cell 13 (row 3)
SI S3           :func:`si_s3_examples`                 Edge cells 14-15
==============  =====================================  =============================

Fig 4a and 4c show raw literature spectra read through the fitting front end
and are not computed from stored results; Fig 1, 3a-h and 4g-i are produced by
other parts of the package.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from aunr_sma import legacy
from aunr_sma.analysis.overlap import OverlapResult, overlap_with_projected_normal
from aunr_sma.analysis.validation import (
    EDGE_CUTOFFS,
    FIG2_FILTERS,
    RED_CUTOFF_FILTERS,
    STRICT_FILTERS,
    UNLABELED_FILTERS,
    OverlapSummary,
    Selection,
    TruthSource,
    edge_cutoff_aggregate_path,
    edge_cutoff_summary,
    load_samples,
    overlap_histogram,
    overlap_summary,
    parity_points,
    samples_from_aggregate,
    select_samples,
    table_header_truth,
    uncertain_fit_samples,
    v0_literature_ar_mean_statistics,
    v0_parity_statistics,
    validation_table,
)
from aunr_sma.config import data_dir
from aunr_sma.io.tem import read_size_table, v0_file_order
from aunr_sma.results import DeconvolutionOutput

# Dataset locations, relative to the data root.
PAPER_SET_DIR = Path("PAPER FILES 790 nm on processed") / "790 nm on with true vals"
PAPER_UNCERTAIN_DIR = (
    Path("PAPER FILES 790 nm on processed") / "790 nm on not used" / "Fit Uncertian"
)
RED_CUTOFF_DIR = Path("790 nm on red cutoff processed") / "790 nm on red cutoff with true vals"
AGGREGATE_790 = Path("790_nm_on.joblib")
LONG_ROD_040424 = (
    Path("040424_validation")
    / "790 nm on with true vals"
    / "len_dia_rel_stdLong Rod650_nm_on.joblib"
)
UNLABELED_FITS_DIR = Path("unlabeled_spectra_fits")
SIZE_TABLE = Path("Size DF Corrections 11_23.csv")
EDGE_CUTOFF_ZIP = Path("Edge_cutoff_data") / "edge_cutoff_data.zip"
#: Standard location of the extracted Fig 4j aggregates (``scripts/download_data.py``).
EDGE_CUTOFF_DIR = Path("Edge_cutoff_data") / "edge_cutoff_data"

#: Plot limits (nm) of the overlap panels: S1/S2 were drawn by an older library
#: state than S3 (A4-06, A6-02).
S1_S2_LIMITS: dict[str, tuple[float, float]] = {"xlim": (10, 200), "ylim": (5, 40)}
S3_LIMITS: dict[str, tuple[float, float]] = {"xlim": (10, 80), "ylim": (5, 20)}

#: Samples shown in Fig 4 (selected by name in v0).
FIG4_EXAMPLES: dict[str, dict[str, Any]] = {
    "4b": {"name": "D1_nimbus_051221", "title": "Complete Spectrum", "vline": None},
    "4d": {"name": "D1_nimbus_051221", "title": "Peak Redder Than 795 nm", "vline": 795},
    # The paper replaced this vertical line by a hand-drawn baseline (A5-19).
    "4e": {"name": "Long Rod", "title": "Baseline Unknown", "vline": 790},
}

#: Fig 3i-l bins (AuNR_SMA cells 45, 46, 49, 50).
FIG3_BINS: dict[str, np.ndarray] = {
    "3i": np.linspace(30, 165, 28),
    "3j": np.linspace(2.5, 30, 12),
    "3k": np.linspace(3, 8, 11),
    "3l": np.linspace(0.4, 1.4, 11),
}
#: Prediction column shown in each Fig 3 panel.
FIG3_PARAMETERS: dict[str, str] = {
    "3i": "length_mean",
    "3j": "length_std",
    "3k": "ar_mean",
    "3l": "ar_std",
}
#: Fig 2e-h panels and their v0 ``r_squared`` codes.
FIG2_PARITY_PANELS: dict[str, str] = {
    "2e": "len_mean",
    "2f": "len_std",
    "2g": "ar_mean",
    "2h": "ar_std",
}


@dataclass(frozen=True)
class HistogramData:
    """A histogram as plotted, with the values it was built from.

    Parameters
    ----------
    values : numpy.ndarray
        Input values.
    counts : numpy.ndarray
        Counts (or densities) per bin.
    edges : numpy.ndarray
        Bin edges.

    Examples
    --------
    .. code-block:: python

        data = fig3_unlabeled_histograms()["3i"]
        plt.stairs(data.counts, data.edges)
    """

    values: np.ndarray
    counts: np.ndarray
    edges: np.ndarray


def _root(data_root: str | os.PathLike[str] | None) -> Path:
    return data_dir(data_root)


def load_aggregate_790(data_root: str | os.PathLike[str] | None = None) -> Any:
    """Load ``790_nm_on.joblib``, the 47-sample validation aggregate.

    It feeds Fig 2i (published histogram), the Fig 4k blue bar, the Fig 4l
    "One Fit" bar and SI S3. No v0 notebook cell creates it (A6-06).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root (see :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    aunr_sma.legacy.LegacyTestSpectraFit
        The stored aggregate.

    Examples
    --------
    .. code-block:: python

        aggregate = load_aggregate_790()
        print(len(aggregate.output_objects))  # 47
    """
    return legacy.load(_root(data_root) / AGGREGATE_790)


# ------------------------------------------------------------------------- Fig 2


def fig2_selection(data_root: str | os.PathLike[str] | None = None) -> Selection:
    """Select the 41-spectrum validation set of Fig 2 (AuNR_SMA cell 55).

    The 67 stored results in ``PAPER FILES .../790 nm on with true vals`` are read
    in v0 (NTFS) order, the truth is re-parsed from the results-table header for
    every sample, and :data:`~aunr_sma.analysis.validation.FIG2_FILTERS` keep the
    complete spectra with a peak at or above 795 nm and a true diameter above
    6 nm (12 incomplete, 4 too close to the threshold, 10 too thin).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    Selection
        41 kept samples. The set contains one spectrum twice under two names
        (A5-05); this is what the paper used.

    Examples
    --------
    .. code-block:: python

        selection = fig2_selection()
        print(selection.counts())
    """
    files = v0_file_order((_root(data_root) / PAPER_SET_DIR).glob("*.joblib"))
    return select_samples(load_samples(files, TruthSource.TABLE_HEADER), FIG2_FILTERS)


def fig2_validation_table(data_root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Tabulate the 41 Fig 2 samples (see :func:`fig2_selection`).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    pandas.DataFrame
        :func:`~aunr_sma.analysis.validation.validation_table` of the set.

    Examples
    --------
    .. code-block:: python

        table = fig2_validation_table()
    """
    return validation_table(fig2_selection(data_root).kept)


def fig2_size_distributions(
    data_root: str | os.PathLike[str] | None = None,
    num_bins: int = 20,
    num_points: int = 5000,
) -> dict[str, dict[str, Any]]:
    """Fig 2b-d (and SI S1b-d): Long Rod TEM histograms with the fitted normals.

    Port of v0 ``plot_all_distributions`` on the Long Rod result of the
    ``040424_validation`` run (Figure 1 notebook cell 6). Each panel shows the
    TEM sizes as a density histogram and a normal pdf with the **fitted**
    population mean and SD (not the population marginal, A4-20).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.
    num_bins : int
        Histogram bins (v0 default 20).
    num_points : int
        Points of the pdf curve over mean +/- 5 SD.

    Returns
    -------
    dict
        ``{'Length' | 'Diameter' | 'Aspect Ratio': {'histogram': HistogramData,
        'x': ndarray, 'pdf': ndarray, 'mean': float, 'std': float}}``. Histogram
        densities come from :func:`numpy.histogram` on the TEM values in their
        stored dtype (float32 for Long Rod), as ``plt.hist`` received them.

    Notes
    -----
    v0 used the **last** key of ``fit_results`` (A4-20); the Long Rod result has
    only the relative-SD fit.

    Examples
    --------
    .. code-block:: python

        panels = fig2_size_distributions()
        length = panels["Length"]
    """
    result = legacy.load(_root(data_root) / LONG_ROD_040424)
    last_key = list(result.fit_results)[-1]
    sizes = result.predicted_sizes(last_key)
    tem = result.tem_sizes()
    data = {}
    panels = (
        ("Length", tem.lengths, 0),
        ("Diameter", tem.diameters, 2),
        ("Aspect Ratio", tem.aspect_ratios, 4),
    )
    for label, values, index in panels:
        mean, std = sizes[index], sizes[index + 1]
        counts, edges = np.histogram(values, bins=num_bins, density=True)
        x = np.linspace(mean - 5 * std, mean + 5 * std, num_points)
        data[label] = {
            "histogram": HistogramData(values, counts, edges),
            "x": x,
            "pdf": stats.norm.pdf(x, mean, std),
            "mean": float(mean),
            "std": float(std),
        }
    return data


def fig2_parity(
    table: pd.DataFrame | None = None, data_root: str | os.PathLike[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Fig 2e-h: predicted versus true size statistics with v0's printed statistics.

    Parameters
    ----------
    table : pandas.DataFrame, optional
        Validation table; defaults to :func:`fig2_validation_table`.
    data_root : str or os.PathLike, optional
        Dataset root (used only when ``table`` is omitted).

    Returns
    -------
    dict
        ``{'2e' | '2f' | '2g' | '2h': {'parameter': str, 'points': {'HT': (true,
        predicted), 'literature': (true, predicted)}, 'statistics':
        ParityStatistics}}``. Panel 2g also has ``'literature_statistics'`` (the
        literature-only line v0 printed). 20 HT and 21 literature samples.

    Examples
    --------
    .. code-block:: python

        panels = fig2_parity()
        print(panels["2e"]["statistics"].r2)  # 0.5509
    """
    table = fig2_validation_table(data_root) if table is None else table
    panels: dict[str, dict[str, Any]] = {}
    for panel, code in FIG2_PARITY_PANELS.items():
        entry: dict[str, Any] = {
            "parameter": code,
            "points": parity_points(table, code),
            "statistics": v0_parity_statistics(table, code),
        }
        if code == "ar_mean":
            entry["literature_statistics"] = v0_literature_ar_mean_statistics(table)
        panels[panel] = entry
    return panels


@dataclass(frozen=True)
class OverlapHistogram:
    """Overlap distribution of one sample set (Fig 2i).

    Parameters
    ----------
    summary : OverlapSummary
        Overlaps, subsets and statistics.
    counts, edges : numpy.ndarray
        ``np.histogram(overlaps, bins=15)``.

    Examples
    --------
    .. code-block:: python

        published = fig2i_overlaps()["published"]
        print(published.counts.tolist(), published.summary.mean)
    """

    summary: OverlapSummary
    counts: np.ndarray
    edges: np.ndarray


def _overlap_histogram(table: pd.DataFrame) -> OverlapHistogram:
    summary = overlap_summary(table)
    counts, edges = overlap_histogram(summary.overlaps)
    return OverlapHistogram(summary, counts, edges)


#: Fig 2i variants (A6-05, KNOWN_ISSUES KI-027).
FIG2I_VARIANTS: tuple[str, ...] = ("published", "validation_set")


def fig2i_overlaps(
    variant: str = "published",
    data_root: str | os.PathLike[str] | None = None,
    table: pd.DataFrame | None = None,
    aggregate: Any = None,
) -> OverlapHistogram:
    """Fig 2i: histogram of the paper's overlap over the validation set.

    Two versions exist (A6-05, KNOWN_ISSUES KI-027):

    * ``'published'`` (default): the 42 scored members of ``790_nm_on.joblib``
      (flowchart cells 9/10; n = 42, mean 0.30387). The **published** bar heights
      (5,3,5,2,4,5,4,3,3,3,1,1,2,0,1) come from this set. It holds one sample that
      is not in the 41-sample set, ``C2_nimbus_062521_rnd_1``.
    * ``'validation_set'``: the 41 samples of :func:`fig2_selection`, as AuNR_SMA
      cell 64 computed them (n = 41, mean 0.3022821951603981; bin 7 holds 3
      instead of 4). This is the set the paper text describes ("41 spectra").

    Parameters
    ----------
    variant : {'published', 'validation_set'}
        Which histogram to return.
    data_root : str or os.PathLike, optional
        Dataset root.
    table : pandas.DataFrame, optional
        Precomputed :func:`fig2_validation_table` (``'validation_set'`` only).
    aggregate : optional
        Preloaded :func:`load_aggregate_790` (``'published'`` only).

    Returns
    -------
    OverlapHistogram
        Overlaps, statistics and the 15-bin histogram.

    Raises
    ------
    ValueError
        For an unknown ``variant``.

    Examples
    --------
    .. code-block:: python

        published = fig2i_overlaps()
        text_set = fig2i_overlaps("validation_set")
        print(published.counts.tolist(), text_set.summary.mean)
    """
    if variant == "published":
        aggregate = load_aggregate_790(data_root) if aggregate is None else aggregate
        return _overlap_histogram(validation_table(samples_from_aggregate(aggregate)))
    if variant == "validation_set":
        table = fig2_validation_table(data_root) if table is None else table
        return _overlap_histogram(table)
    raise ValueError(f"variant must be one of {FIG2I_VARIANTS}, not {variant!r}")


# ------------------------------------------------------------------------- Fig 3


def parse_prediction_summary(text: str, truncate_std: bool = True) -> list[float]:
    """Parse a v0 prediction string ``'L(sdL) D(sdD) AR(sdAR)'``.

    Parameters
    ----------
    text : str
        E.g. ``'107.0(24.3) 19.1(4.3) 5.7(0.9)'``.
    truncate_std : bool
        Reproduce v0 quirk A5-01: the SDs were read as ``float(s[0:3])``, so any
        SD >= 10 loses its decimal (``'30.3)'`` -> 30.0). AuNR_SMA cell 42 did this
        for Fig 3i-l.

    Returns
    -------
    list of float
        Six values.

    Examples
    --------
    .. code-block:: python

        parse_prediction_summary("107.0(24.3) 19.1(4.3) 5.7(0.9)")
        # [107.0, 24.0, 19.1, 4.3, 5.7, 0.9]
    """
    values = []
    for item in text.split():
        mean, std = item.split("(")[0], item.split("(")[1]
        values.append(float(mean))
        values.append(float(std[0:3]) if truncate_std else float(std.rstrip(")")))
    return values


def fig3_unlabeled_selection(data_root: str | os.PathLike[str] | None = None) -> Selection:
    """Select the unlabeled literature fits analysed in Fig 3i-l (AuNR_SMA cell 39).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    Selection
        Results in ``unlabeled_spectra_fits`` (top level, v0 order) that are
        complete, not from ``Zhang_2021`` and have a peak above 795 nm (97 of 113).

    Examples
    --------
    .. code-block:: python

        selection = fig3_unlabeled_selection()
    """
    files = v0_file_order((_root(data_root) / UNLABELED_FITS_DIR).glob("*.joblib"))
    samples = load_samples(files, TruthSource.TABLE_HEADER_IF_MARKED)
    return select_samples(samples, UNLABELED_FILTERS)


def fig3_unlabeled_histograms(
    data_root: str | os.PathLike[str] | None = None,
    truncate_std: bool = True,
) -> dict[str, Any]:
    """Fig 3i-l: distributions of sizes predicted for unlabeled literature spectra.

    The values come from the 0.1-rounded prediction strings of the results
    table (A5-12), parsed with v0's SD truncation (A5-01) by default; failed fits
    are skipped. 64 spectra.

    The stored fits already embody KNOWN_ISSUES KI-007: v0 derived sample names
    by cutting the whole input path at its first ``'.'``, so the 501 literature
    inputs mapped to 304 names and same-named results overwrote each other on
    disk. Nine of the 64 values come from such collided names; the other
    colliding spectra are absent from the figure. This function reproduces the
    stored set exactly.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.
    truncate_std : bool
        Keep v0's ``[0:3]`` SD truncation (needed to reproduce the published
        Fig 3j: two SDs of 30.3 and 30.5 nm land in the last bin).

    Returns
    -------
    dict
        ``'names'`` (list of the 64 samples), ``'values'`` (64 x 6 array in
        :data:`~aunr_sma.analysis.validation.SIZE_PARAMETERS` order) and one
        :class:`HistogramData` per panel ``'3i'``, ``'3j'``, ``'3k'``, ``'3l'``.

    Examples
    --------
    .. code-block:: python

        data = fig3_unlabeled_histograms()
        print(data["3j"].counts)
    """
    names, rows = [], []
    for sample in fig3_unlabeled_selection(data_root).kept:
        text = sample.result.prediction_summary()
        if text[0:6] == "Failed":
            continue
        names.append(sample.name)
        rows.append(parse_prediction_summary(text, truncate_std))
    values = np.asarray(rows, dtype=float)
    data: dict[str, Any] = {"names": names, "values": values}
    columns = {"length_mean": 0, "length_std": 1, "ar_mean": 4, "ar_std": 5}
    for panel, parameter in FIG3_PARAMETERS.items():
        column = values[:, columns[parameter]]
        counts, edges = np.histogram(column, bins=FIG3_BINS[panel])
        data[panel] = HistogramData(column, counts, edges)
    return data


# ------------------------------------------------------------------------- Fig 4


def fig4_example_spectra(
    selection: Selection | None = None,
    data_root: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Fig 4b, 4d and 4e: example spectra normalised to their maximum.

    v0 picked these samples by name from the Fig 2 validation set (AuNR_SMA
    cells 74-76) and plotted ``inputted_spectrum / max(inputted_spectrum)``.

    Parameters
    ----------
    selection : Selection, optional
        :func:`fig2_selection` result (loaded when omitted).
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    dict
        ``{'4b' | '4d' | '4e': {'name', 'title', 'vline', 'wavelengths',
        'absorbance'}}``; ``vline`` is the dashed line v0 drew (nm) or ``None``.

    Examples
    --------
    .. code-block:: python

        panels = fig4_example_spectra()
        plt.plot(panels["4d"]["wavelengths"], panels["4d"]["absorbance"])
    """
    selection = fig2_selection(data_root) if selection is None else selection
    by_name = {sample.name: sample.result for sample in selection.kept}
    panels = {}
    for panel, spec in FIG4_EXAMPLES.items():
        result = by_name[spec["name"]]
        spectrum = np.asarray(result.inputted_spectrum)
        panels[panel] = {
            **spec,
            "wavelengths": np.asarray(result.wavelengths),
            "absorbance": spectrum / max(spectrum),
        }
    return panels


def fig4j_edge_cutoff(
    aggregate_dir: str | os.PathLike[str] | None = None, cutoffs: Sequence[int] = EDGE_CUTOFFS
) -> pd.DataFrame:
    """Fig 4j: mean overlap and number of fits versus the tested cutoff.

    Parameters
    ----------
    aggregate_dir : str or os.PathLike, optional
        Folder holding ``705_nm_on.joblib`` ... ``855_nm_on.joblib``, extracted
        from ``Edge_cutoff_data/edge_cutoff_data.zip`` (~6 GB). Defaults to
        ``data_dir() / "Edge_cutoff_data" / "edge_cutoff_data"``, where
        ``scripts/download_data.py`` extracts the archive.
    cutoffs : sequence of int
        Tested cutoffs.

    Returns
    -------
    pandas.DataFrame
        See :func:`~aunr_sma.analysis.validation.edge_cutoff_summary`. Bar height
        = ``mean_variable``, bar colour = ``n_variable`` (variable-branch fits
        only, A6-12).

    Raises
    ------
    FileNotFoundError
        If an aggregate for one of ``cutoffs`` is missing; the message gives the
        command that extracts the archive.

    Examples
    --------
    .. code-block:: python

        frame = fig4j_edge_cutoff()  # aggregates in the standard location
        frame = fig4j_edge_cutoff("/scratch/edge_cutoff_data")  # or anywhere else
    """
    if aggregate_dir is None:
        directory = data_dir() / EDGE_CUTOFF_DIR
        archive = directory.parent / EDGE_CUTOFF_ZIP.name
    else:
        directory = Path(aggregate_dir)
        archive = Path("<data>") / EDGE_CUTOFF_ZIP
    # The archive is Deflate64, which Python's zipfile cannot read, so it is never opened
    # here: the error points to the system tools instead (WP-ANALYSIS-03).
    missing = [
        path.name
        for path in (edge_cutoff_aggregate_path(directory, cutoff) for cutoff in cutoffs)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Fig 4j edge-cutoff aggregates missing from {directory}: {', '.join(missing)}. "
            "Extract Edge_cutoff_data/edge_cutoff_data.zip (Deflate64, ~6 GB) with "
            "`uv run scripts/download_data.py`, which extracts it after downloading, or "
            f'directly: unzip -o "{archive}" -d "{directory}"'
        )
    return edge_cutoff_summary(directory, cutoffs)


def red_cutoff_selection(data_root: str | os.PathLike[str] | None = None) -> Selection:
    """Spectra fitted from 790 nm although the baseline is unknown (Fig 4k red bar).

    Flowchart cell 18: results in ``790 nm on red cutoff processed/.../with true
    vals``, truth re-parsed for marked file names, completeness, ``Zhang_2021``
    exclusion, peak **> 790** nm (A6-09) and diameter > 6 nm.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    Selection
        The red-cutoff set. The folder lost three failed fits after the notebook
        ran (A6-10: 29 then, 26 now); they had no overlap, so the bar is unchanged.

    Examples
    --------
    .. code-block:: python

        selection = red_cutoff_selection()
    """
    files = v0_file_order((_root(data_root) / RED_CUTOFF_DIR).glob("*.joblib"))
    samples = load_samples(files, TruthSource.TABLE_HEADER_IF_MARKED)
    return select_samples(samples, RED_CUTOFF_FILTERS)


def fig4k_cutoff_type(
    data_root: str | os.PathLike[str] | None = None, aggregate: Any = None
) -> dict[str, Any]:
    """Fig 4k: mean overlap of the blue (650 nm) versus red (790 nm) cutoff.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.
    aggregate : optional
        Preloaded :func:`load_aggregate_790`.

    Returns
    -------
    dict
        ``'blue'``: mean of the 650 nm-procedure overlaps of ``790_nm_on.joblib``
        (flowchart cell 11); ``'red'``: mean overlap of :func:`red_cutoff_selection`
        (cell 20); plus the two :class:`OverlapSummary` objects. Not a paired
        comparison (A6-11).

    Examples
    --------
    .. code-block:: python

        bars = fig4k_cutoff_type()
        print(bars["blue"], bars["red"])
    """
    aggregate = load_aggregate_790(data_root) if aggregate is None else aggregate
    blue = overlap_summary(validation_table(samples_from_aggregate(aggregate)))
    red = overlap_summary(validation_table(red_cutoff_selection(data_root).kept))
    return {
        "blue": float(np.mean(blue.overlaps_650)),
        "red": red.mean,
        "blue_summary": blue,
        "red_summary": red,
    }


def uncertain_fit_selection(
    model: str, data_root: str | os.PathLike[str] | None = None
) -> Selection:
    """Spectra with several stable fits (flowchart cells 6/8, Fig 4l).

    Parameters
    ----------
    model : {'rel_std', 'normal'}
        Which of the two stored fits to score (relative-SD or 5-parameter model).
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    Selection
        After the strict filters (complete, not ``Zhang_2021``, peak > 795 nm,
        diameter > 6 nm); truths from the literature size table (see
        :func:`~aunr_sma.analysis.validation.uncertain_fit_samples`).

    Examples
    --------
    .. code-block:: python

        selection = uncertain_fit_selection("rel_std")
    """
    root = _root(data_root)
    files = v0_file_order((root / PAPER_UNCERTAIN_DIR).glob("*.joblib"))
    samples = uncertain_fit_samples(files, model, read_size_table(root / SIZE_TABLE))
    return select_samples(samples, STRICT_FILTERS)


def fig4l_fit_uncertainty(
    data_root: str | os.PathLike[str] | None = None, aggregate: Any = None
) -> dict[str, Any]:
    """Fig 4l: mean overlap when the relative-SD model finds one versus several fits.

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.
    aggregate : optional
        Preloaded :func:`load_aggregate_790`.

    Returns
    -------
    dict
        ``'one_fit'``: mean over the 650 nm relative-SD members of
        ``790_nm_on.joblib`` (flowchart cell 12); ``'multiple_fits'``: mean over
        the relative-SD results of the uncertain spectra (cells 9/22); plus the
        two :class:`OverlapSummary` objects.

    Examples
    --------
    .. code-block:: python

        bars = fig4l_fit_uncertainty()
    """
    aggregate = load_aggregate_790(data_root) if aggregate is None else aggregate
    one = overlap_summary(validation_table(samples_from_aggregate(aggregate)))
    several = overlap_summary(validation_table(uncertain_fit_selection("rel_std", data_root).kept))
    return {
        "one_fit": float(np.mean(one.overlaps_650_rel_std)),
        "multiple_fits": several.mean,
        "one_fit_summary": one,
        "multiple_fits_summary": several,
    }


# ------------------------------------------------------------------------ SI S1-S3


@dataclass(frozen=True)
class OverlapIllustration:
    """Matrices of one overlap illustration (SI S1-S3).

    All matrices are diameter x length on the 10-500 nm x 5-50 nm grid.

    Parameters
    ----------
    name : str
        Sample name.
    overlap : OverlapResult
        ``predicted`` ("Predicted Population"), ``truth`` ("Measured Population
        Projected" / "True Population") and ``overlap_matrix`` ("Overlap Matrix").
    measured : numpy.ndarray or None
        TEM density histogram ("Measured Population"; v0 ``true_pop_matrix.T``),
        ``None`` without TEM data.
    truth : tuple of float
        Statistics the projection was built from.
    lengths, diameters : numpy.ndarray
        Axis values.
    limits : dict
        Axis limits v0 used for this figure.

    Examples
    --------
    .. code-block:: python

        s1 = si_s1_overlap_illustration()
        plt.contourf(s1.lengths, s1.diameters, s1.overlap.overlap_matrix)
    """

    name: str
    overlap: OverlapResult
    measured: np.ndarray | None
    truth: tuple[float, ...]
    lengths: np.ndarray
    diameters: np.ndarray
    limits: dict[str, tuple[float, float]]


def overlap_illustration(
    result: DeconvolutionOutput,
    truth: Sequence[float],
    limits: dict[str, tuple[float, float]],
) -> OverlapIllustration:
    """Overlap matrices of one result, as ``calc_overlap_from_lit(show_plot=True)`` drew them.

    Parameters
    ----------
    result : DeconvolutionOutput
        Stored result (primary fit is used).
    truth : sequence of float
        Truth statistics.
    limits : dict
        :data:`S1_S2_LIMITS` or :data:`S3_LIMITS`.

    Returns
    -------
    OverlapIllustration
        The measured panel is the stored ``true_pop_matrix`` transposed.

    Examples
    --------
    .. code-block:: python

        panel = overlap_illustration(result, result.true_values, S3_LIMITS)
    """
    overlap = overlap_with_projected_normal(result.best_fit()[0], truth)
    measured = None if result.true_pop_matrix is None else np.asarray(result.true_pop_matrix).T
    return OverlapIllustration(
        result.name,
        overlap,
        measured,
        tuple(float(v) for v in truth),
        np.asarray(result.lengths),
        np.asarray(result.diameters),
        dict(limits),
    )


def si_s1_overlap_illustration(
    data_root: str | os.PathLike[str] | None = None,
) -> OverlapIllustration:
    """SI S1e-g (and the S2 bottom row): the Long Rod overlap illustration.

    Figure 1 notebook cell 13 on the ``040424_validation`` Long Rod result, with
    its stored truth (rounded TEM statistics). Overlap 0.6009883460041656 (the
    PAPER FILES copy of the same spectrum gives 0.6009887949, A6-24).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    OverlapIllustration
        S1g = ``overlap.predicted``, S1f = ``overlap.truth``, S1e =
        ``overlap.overlap_matrix``; limits 10-200 x 5-40 nm.

    Examples
    --------
    .. code-block:: python

        s1 = si_s1_overlap_illustration()
        print(s1.overlap.overlap)
    """
    result = legacy.load(_root(data_root) / LONG_ROD_040424)
    return overlap_illustration(result, result.true_values, S1_S2_LIMITS)


def si_s3_examples(
    data_root: str | os.PathLike[str] | None = None, aggregate: Any = None
) -> dict[str, dict[str, Any]]:
    """SI S3: two example overlaps with their results tables (Edge cells 14-15).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.
    aggregate : optional
        Preloaded :func:`load_aggregate_790`.

    Returns
    -------
    dict
        ``{'C2_nimbus_051221' (row 1) | 'B8_Post_Clean' (row 2): {'illustration':
        OverlapIllustration, 'fit_type': str, 'truth_summary': str,
        'prediction_summary': str}}``. The summaries are the table strings, e.g.
        ``'37.1(13.6) 10.6(3.5) 3.5(1.1)'`` and ``'36.5(5.5) 7.6(1.1) 5.0(1.0)'``.

    Examples
    --------
    .. code-block:: python

        rows = si_s3_examples()
        print(rows["B8_Post_Clean"]["illustration"].overlap.overlap)  # 0.266226
    """
    aggregate = load_aggregate_790(data_root) if aggregate is None else aggregate
    members = {obj.name: obj for obj in aggregate.output_objects if not isinstance(obj, list)}
    rows = {}
    for name in ("C2_nimbus_051221", "B8_Post_Clean"):
        result = members[name]
        # The table header shows the TEM statistics (v0 tabulate_results, A4-11).
        header = [str(value) for value in table_header_truth(result)]
        rows[name] = {
            "illustration": overlap_illustration(result, result.true_values, S3_LIMITS),
            "fit_type": result.primary_fit_type,
            "truth_summary": (
                f"{header[0]}({header[1]}) {header[2]}({header[3]}) {header[4]}({header[5]})"
            ),
            "prediction_summary": result.prediction_summary(),
        }
    return rows


#: SI S2 rows (top to bottom) and the stored ``040424_validation`` results used for them.
#: Row 3 is documented (Figure 1 nb cell 13); rows 1-2 were identified by WP-ANALYSIS
#: from the colour-bar levels and blob extents on the published page (see
#: :func:`si_s2_projection_examples`).
S2_ROWS: tuple[tuple[str, Path], ...] = (
    (
        "B3_Post_Clean",
        Path("040424_validation")
        / "790 nm on with true vals"
        / "len_dia_correlationB3_Post_Clean790_nm_on.joblib",
    ),
    (
        "A12_Post_Clean",
        Path("040424_validation")
        / "790 nm on with true vals"
        / "len_dia_rel_stdA12_Post_Clean650_nm_on.joblib",
    ),
    ("Long Rod", LONG_ROD_040424),
)


def si_s2_projection_examples(
    data_root: str | os.PathLike[str] | None = None,
) -> list[OverlapIllustration]:
    """SI S2: measured TEM populations and their projection onto a normal distribution.

    Each row shows the measured TEM population (left, v0 ``true_pop_matrix.T``)
    and the normal built from its rounded statistics (right, the "projected"
    truth of the overlap metric), drawn with the S1/S2 limits (10-200 x 5-40 nm).

    Row identification (only row 3 is recorded in a notebook; rows 1 and 2 were
    identified as below and confirmed by the author):

    * Row 1 = **B3_Post_Clean** (TEM file ``B3_Post_Clean_Sonic_0720.mat``; truth
      48.3(17.7) x 12.6(5.1) nm). Among all 64 TEM files only
      B3_Post_Clean, B4_Pre_Clean_sonic_0720 and B4_2_sonic_070721 give both
      published colour-bar scales (measured 0-9.0e-3 in steps of 1.5e-3,
      projected 0-2.0e-3 in steps of 2.5e-4), and only B3 matches the blob
      extents measured on the page (projected L 13.6-82.4, D 5.7-23.1 nm on the
      page; B3 13-83 / 5-22; the B4 files reach L 94-95 nm).
    * Row 2 = **A12_Post_Clean** (``A12_Post_Clean.mat``; 44.6(13.8) x 12.0(3.9)
      nm). The only TEM data whose automatic contour levels
      match both colour bars (0-2.0e-2 step 2.5e-3; 0-3.2e-3 step 4e-4); measured
      extent L 15-62, D 8-17 nm on the page versus 18-63 / 9-16 at the first level.
      ``A12_070721.mat`` holds the same particles.
    * Row 3 = **Long Rod**, certain (Figure 1 notebook cell 13 outputs 3 and 5).

    Parameters
    ----------
    data_root : str or os.PathLike, optional
        Dataset root.

    Returns
    -------
    list of OverlapIllustration
        Rows 1-3. ``measured`` is the left panel and ``overlap.truth`` the right
        one; the predicted and overlap matrices are included for completeness.

    Examples
    --------
    .. code-block:: python

        for row in si_s2_projection_examples():
            plt.contourf(row.lengths, row.diameters, row.measured)
    """
    root = _root(data_root)
    rows = []
    for _, path in S2_ROWS:
        result = legacy.load(root / path)
        rows.append(overlap_illustration(result, result.true_values, S1_S2_LIMITS))
    return rows
