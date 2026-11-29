"""Validation bookkeeping: truths, post-hoc filters, parity and overlap statistics.

This replaces v0's ``Input_Object_Creation.test_spectra_fit`` and the
selection loops that the analysis notebooks repeated before every figure.
The pieces, in the order the notebooks used them:

1. **Samples.** A :class:`ValidationSample` pairs a stored or fresh
   :class:`~aunr_sma.results.DeconvolutionOutput` with the "true" size
   statistics used to score it. :func:`resolve_truth` reproduces where the
   notebooks took that truth from (:class:`TruthSource`).
2. **Post-hoc filters.** :func:`select_samples` applies v0's analysis filters
   with every threshold explicit (:class:`SelectionFilters`): red-edge
   completeness, the 795 nm peak gate (``>=`` for Fig 2, ``>`` for Fig 3i-l and
   4j-l, ``> 790`` for the Fig 4k red bar; A3-02/A4-31), the diameter > 6 nm
   filter and the name exclusions.
3. **Table.** :func:`validation_table` returns one tidy row per sample: group,
   procedure, fit type, truth x 6, prediction x 6 and the paper's overlap.
4. **Statistics.** :func:`v0_parity_statistics` (R^2 and MAE exactly as v0
   printed them), :func:`overlap_summary` (v0 ``visualize_overlaps``) and
   :func:`edge_cutoff_summary` (Fig 4j).

Nothing here plots or writes files.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.metrics import r2_score

from aunr_sma import legacy
from aunr_sma.analysis.overlap import overlap_with_projected_normal
from aunr_sma.config import PEAK_THRESHOLD_NM, TRUNCATION_NM
from aunr_sma.io.tem import size_table_truth, truth_statistics
from aunr_sma.results import DeconvolutionOutput

logger = logging.getLogger(__name__)

#: Size statistics, in v0's order (``true_values`` and ``fit[0][0][4]``).
SIZE_PARAMETERS: tuple[str, ...] = (
    "length_mean",
    "length_std",
    "diameter_mean",
    "diameter_std",
    "ar_mean",
    "ar_std",
)
#: v0 ``r_squared`` parameter codes, mapped onto :data:`SIZE_PARAMETERS`.
V0_PARAMETER_CODES: dict[str, str] = {
    "len_mean": "length_mean",
    "len_std": "length_std",
    "dia_mean": "diameter_mean",
    "dia_std": "diameter_std",
    "ar_mean": "ar_mean",
    "ar_std": "ar_std",
}
#: Name substrings that mark a high-throughput sample in ``test_spectra_fit`` (A4-25).
HT_NAME_MARKERS: tuple[str, ...] = ("Clean", "nimbus")
#: File-name substrings that made the notebooks re-parse the truth (A5-13).
TRUTH_PARSE_MARKERS: tuple[str, ...] = ("Clean", "Rod", "nimbus")
#: Fit types of the two paper models.
REL_STD_FIT: str = "len_dia_correlation_rel_std"
CORRELATION_FIT: str = "len_dia_correlation"
#: Cutoffs tested in the edge-cutoff study (Fig 4j x axis).
EDGE_CUTOFFS: tuple[int, ...] = tuple(range(700, 860, 10))


class TruthSource(StrEnum):
    """Where the "true" size statistics of a sample come from.

    Attributes
    ----------
    STORED
        ``result.true_values`` as stored (aggregates such as ``790_nm_on.joblib``
        hold already-resolved truths).
    TABLE_HEADER
        v0's results-table header round trip for every sample (AuNR_SMA cell 55,
        Fig 2): rounded TEM statistics when TEM data are attached, otherwise
        the stored values (A5-18).
    TABLE_HEADER_IF_MARKED
        The header round trip only when the source file name contains
        ``'Clean'``, ``'Rod'`` or ``'nimbus'``; otherwise the stored values
        (AuNR_SMA cell 39, Edge cells 8/16, flowchart cells 3/6/18).
    """

    STORED = "stored"
    TABLE_HEADER = "table_header"
    TABLE_HEADER_IF_MARKED = "table_header_if_marked"


@dataclass(frozen=True)
class ValidationSample:
    """A fit result together with the truth it is scored against.

    Parameters
    ----------
    result : DeconvolutionOutput
        Stored or fresh fit result.
    truth : tuple of float or None
        ``(length mean, length SD, diameter mean, diameter SD, AR mean, AR SD)``;
        ``None`` when no truth is known.
    source : str
        File name the result was loaded from (empty for aggregate members).
        v0's name exclusions and truth re-parsing tested the file path.
    fit_description : str, optional
        Overrides ``result.fit_description``; flowchart cell 6 relabelled the
        uncertain fits this way.

    Examples
    --------
    .. code-block:: python

        sample = ValidationSample(result, tuple(result.true_values), "A11_Post_Clean.joblib")
    """

    result: DeconvolutionOutput
    truth: tuple[float, ...] | None
    source: str = ""
    fit_description: str | None = None

    @property
    def name(self) -> str:
        """Sample name (``result.name``)."""
        return self.result.name

    @property
    def description(self) -> str | None:
        """Effective fit description (override or the stored one)."""
        if self.fit_description is not None:
            return self.fit_description
        return self.result.fit_description


@dataclass(frozen=True)
class SelectionFilters:
    """Post-hoc filters v0 applied before analysing a set of fits.

    Parameters
    ----------
    peak_threshold : float
        The longitudinal peak (see :func:`peak_wavelength`) must lie redder than
        this (nm). Paper design: :data:`aunr_sma.config.PEAK_THRESHOLD_NM`.
    inclusive : bool
        ``True`` accepts a peak exactly at the threshold (``>=``, AuNR_SMA cell 55
        / Fig 2); ``False`` uses ``>`` (Fig 3i-l, Fig 4j-l). A3-02, A4-31.
    completeness_threshold : float
        The spectrum is complete when the last point of ``smoothed_spectrum`` is
        below this value (A3-04).
    min_diameter : float or None
        The true diameter mean must exceed this (strict ``>``); ``None`` disables
        the filter (Fig 3i-l, which has no truth).
    excluded_substrings : tuple of str
        Samples whose source file name contains one of these are dropped (A5-13).

    Examples
    --------
    .. code-block:: python

        filters = SelectionFilters(inclusive=True, excluded_substrings=())
    """

    peak_threshold: float = PEAK_THRESHOLD_NM
    inclusive: bool = False
    completeness_threshold: float = 0.5
    min_diameter: float | None = 6.0
    excluded_substrings: tuple[str, ...] = ("Zhang_2021",)


#: AuNR_SMA cell 55 (Fig 2, Fig 4b/d/e): peak >= 795, no name exclusion.
FIG2_FILTERS = SelectionFilters(inclusive=True, excluded_substrings=())
#: Edge cells 8/16 and flowchart cells 3/6 (Fig 4j-l): peak > 795.
STRICT_FILTERS = SelectionFilters()
#: Flowchart cell 18 (Fig 4k "Red Cutoff" bar): peak > 790 (A6-09).
RED_CUTOFF_FILTERS = SelectionFilters(peak_threshold=TRUNCATION_NM)
#: AuNR_SMA cell 39 (Fig 3i-l): peak > 795, no diameter filter.
UNLABELED_FILTERS = SelectionFilters(min_diameter=None)


@dataclass(frozen=True)
class Selection:
    """Outcome of :func:`select_samples`.

    Parameters
    ----------
    kept : list of ValidationSample
        Samples that passed every filter, in input order.
    log : pandas.DataFrame
        One row per input sample: ``name``, ``source``, ``complete``,
        ``peak_wavelength`` and ``reason`` (``'passed'``, ``'incomplete'``,
        ``'excluded'``, ``'peak'``, ``'diameter'`` or ``'no_truth'``).

    Examples
    --------
    .. code-block:: python

        selection = select_samples(samples, FIG2_FILTERS)
        print(len(selection.kept), selection.log["reason"].value_counts())
    """

    kept: list[ValidationSample]
    log: pd.DataFrame

    def counts(self) -> dict[str, int]:
        """Count samples per outcome (v0 printed these for Fig 2: 12/4/10)."""
        return {str(k): int(v) for k, v in self.log["reason"].value_counts().items()}


@dataclass(frozen=True)
class ParityStatistics:
    """R^2 and mean absolute error of predictions against truths.

    Parameters
    ----------
    parameter : str
        Size parameter (one of :data:`SIZE_PARAMETERS`).
    r2 : float
        :func:`sklearn.metrics.r2_score` (truth first).
    mae : float
        Mean absolute error, summed sequentially like v0.
    n : int
        Number of pairs.

    Examples
    --------
    .. code-block:: python

        stats = v0_parity_statistics(table, "len_mean")
        print(stats.r2, stats.mae)
    """

    parameter: str
    r2: float
    mae: float
    n: int


@dataclass(frozen=True)
class OverlapSummary:
    """Overlap statistics of a validation set (v0 ``visualize_overlaps``).

    Parameters
    ----------
    mean, std, median : float
        ``np.mean``, ``np.std`` (ddof 0) and ``np.median`` of ``overlaps``.
    overlaps, names : list
        Every scored sample, in table order.
    overlaps_650, names_650 : list
        Samples fitted with the constrained 650 nm procedure.
    overlaps_variable, names_variable : list
        Samples fitted from the truncation edge (``'650'`` not in the description).
    overlaps_650_rel_std, names_650_rel_std : list
        650 nm samples whose primary fit is the relative-SD model ("one stable fit").
    overlaps_650_normal, names_650_normal : list
        650 nm samples whose primary fit is the 5-parameter model.

    Examples
    --------
    .. code-block:: python

        summary = overlap_summary(table)
        print(summary.mean, np.mean(summary.overlaps_650))
    """

    mean: float
    std: float
    median: float
    overlaps: list[float]
    names: list[str]
    overlaps_650: list[float] = field(default_factory=list)
    names_650: list[str] = field(default_factory=list)
    overlaps_variable: list[float] = field(default_factory=list)
    names_variable: list[str] = field(default_factory=list)
    overlaps_650_rel_std: list[float] = field(default_factory=list)
    overlaps_650_normal: list[float] = field(default_factory=list)
    names_650_rel_std: list[str] = field(default_factory=list)
    names_650_normal: list[str] = field(default_factory=list)

    def as_v0_list(self) -> list[Any]:
        """Return the 13-element list v0's ``visualize_overlaps`` returned.

        Index 5 (650 nm overlaps) is the Fig 4k blue bar, 7 (variable) the Fig 4j
        bars and 9 (650 nm, relative-SD model) the Fig 4l "One Fit" bar.

        Returns
        -------
        list
            ``[mean, std, median, overlaps, names, overlaps_650, names_650,
            overlaps_variable, names_variable, overlaps_650_rel_std,
            overlaps_650_normal, names_650_rel_std, names_650_normal]``.

        Examples
        --------
        .. code-block:: python

            blue_bar = np.mean(summary.as_v0_list()[5])
        """
        return [
            self.mean,
            self.std,
            self.median,
            self.overlaps,
            self.names,
            self.overlaps_650,
            self.names_650,
            self.overlaps_variable,
            self.names_variable,
            self.overlaps_650_rel_std,
            self.overlaps_650_normal,
            self.names_650_rel_std,
            self.names_650_normal,
        ]


# --------------------------------------------------------------------------- truths


def table_header_truth(result: DeconvolutionOutput) -> list[float]:
    """Truth recovered from v0's results-table header (AuNR_SMA cell 55 and copies).

    v0's ``tabulate_results`` wrote the truth into the header of its results
    table and the notebooks parsed it back. The value therefore depends on
    whether TEM data were attached (A4-11, A5-18, A6-21):

    * TEM lists present: ``round(np.mean / np.std, 1)`` of the stored particles,
      with NumPy rounding (:func:`aunr_sma.io.tem.truth_statistics`). This
      overrides the literature size table for high-throughput samples.
    * no TEM, truth stored: the stored values (``str``/``float`` round trip is
      exact for float64).
    * neither: six NaNs (the ``'nan(nan) ...'`` header).

    Parameters
    ----------
    result : DeconvolutionOutput
        A stored or fresh result.

    Returns
    -------
    list of float
        Six values in :data:`SIZE_PARAMETERS` order.

    Raises
    ------
    ValueError
        If ``true_values`` is an empty list without TEM data (v0 raised IndexError).

    Examples
    --------
    .. code-block:: python

        truth = table_header_truth(result)
    """
    # v0 tested `[] in [lengths_to_hist, ars_to_hist, diameters_to_hist]`.
    if result.lengths_to_hist and result.diameters_to_hist and result.ars_to_hist:
        return truth_statistics(result.tem_sizes())
    if result.true_values is None:
        return [float("nan")] * 6
    if len(result.true_values) < 6:
        raise ValueError(f"{result.name}: true_values has {len(result.true_values)} entries")
    return [float(value) for value in result.true_values[:6]]


def _stored_truth(result: DeconvolutionOutput) -> tuple[float, ...] | None:
    if result.true_values is None:
        return None
    return tuple(float(value) for value in result.true_values)


def resolve_truth(
    result: DeconvolutionOutput, source: str, policy: TruthSource
) -> tuple[float, ...] | None:
    """Truth of one sample under one of v0's notebook conventions.

    Parameters
    ----------
    result : DeconvolutionOutput
        The fit result.
    source : str
        File name it was loaded from (used by ``TABLE_HEADER_IF_MARKED``).
    policy : TruthSource
        Which convention to reproduce.

    Returns
    -------
    tuple of float or None
        ``None`` only for ``STORED`` / ``TABLE_HEADER_IF_MARKED`` when nothing is
        stored.

    Examples
    --------
    .. code-block:: python

        truth = resolve_truth(result, "A11_Post_Clean.joblib", TruthSource.TABLE_HEADER)
    """
    if policy is TruthSource.TABLE_HEADER or (
        policy is TruthSource.TABLE_HEADER_IF_MARKED
        and any(marker in source for marker in TRUTH_PARSE_MARKERS)
    ):
        return tuple(table_header_truth(result))
    return _stored_truth(result)


# ------------------------------------------------------------------------ loading


def load_samples(
    paths: Iterable[str | os.PathLike[str]],
    truth: TruthSource = TruthSource.TABLE_HEADER,
) -> list[ValidationSample]:
    """Load stored per-spectrum results as validation samples.

    Parameters
    ----------
    paths : iterable of str or os.PathLike
        Result files, in the order to keep (use
        :func:`aunr_sma.io.tem.v0_file_order` to reproduce v0's order).
    truth : TruthSource
        Truth convention (see :class:`TruthSource`).

    Returns
    -------
    list of ValidationSample
        Files holding a list (v0's "fit uncertain" outputs) are skipped, as the
        notebooks did.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.tem import v0_file_order

        samples = load_samples(v0_file_order(folder.glob("*.joblib")))
    """
    samples = []
    for path in paths:
        path = Path(path)
        result = legacy.load(path)
        if isinstance(result, list):
            continue
        samples.append(ValidationSample(result, resolve_truth(result, path.name, truth), path.name))
    return samples


def samples_from_aggregate(aggregate: Any) -> list[ValidationSample]:
    """Members of a stored v0 ``test_spectra_fit`` aggregate, with their stored truths.

    Parameters
    ----------
    aggregate : aunr_sma.legacy.LegacyTestSpectraFit
        E.g. ``legacy.load(data_dir() / "790_nm_on.joblib")``.

    Returns
    -------
    list of ValidationSample
        In stored order (list members skipped).

    Examples
    --------
    .. code-block:: python

        samples = samples_from_aggregate(legacy.load(data_dir() / "790_nm_on.joblib"))
    """
    return [
        ValidationSample(obj, _stored_truth(obj))
        for obj in aggregate.output_objects
        if not isinstance(obj, list)
    ]


def uncertain_fit_samples(
    paths: Iterable[str | os.PathLike[str]],
    model: str,
    size_table: pd.DataFrame,
) -> list[ValidationSample]:
    """Build samples from v0's "fit uncertain" outputs (flowchart cell 6, Fig 4l).

    Each such file holds ``['Better Spectrum Please', rel_std_result,
    correlation_result]``. Flowchart cell 6 took one of the two results,
    relabelled its description as a 650 nm fit, re-parsed the header truth for
    marked file names and then **overrode** it with the literature size table
    when the name is listed there.

    Parameters
    ----------
    paths : iterable of str or os.PathLike
        Files from ``.../790 nm on not used/Fit Uncertian``. Files that hold a
        single result instead of a list are skipped, as in v0.
    model : {'rel_std', 'normal'}
        ``'rel_std'`` takes element 1, ``'normal'`` element 2.
    size_table : pandas.DataFrame
        From :func:`aunr_sma.io.tem.read_size_table`.

    Returns
    -------
    list of ValidationSample
        With ``fit_description`` set to ``'650 nm on len dia correlation rel std'``
        or ``'650 nm on len dia correlation'``.

    Examples
    --------
    .. code-block:: python

        samples = uncertain_fit_samples(files, "rel_std", read_size_table(table_path))
    """
    if model == "rel_std":
        index, description = 1, "650 nm on len dia correlation rel std"
    elif model == "normal":
        index, description = 2, "650 nm on len dia correlation"
    else:
        raise ValueError(f"model must be 'rel_std' or 'normal', not {model!r}")
    samples = []
    for path in paths:
        path = Path(path)
        content = legacy.load(path)
        if not isinstance(content, list):
            continue
        result = content[index]
        truth = resolve_truth(result, path.name, TruthSource.TABLE_HEADER_IF_MARKED)
        listed = size_table_truth(size_table, result.name)
        if listed is not None:
            truth = tuple(float(value) for value in listed)
        samples.append(ValidationSample(result, truth, path.name, description))
    return samples


# ------------------------------------------------------------------------ filters


def peak_wavelength(result: DeconvolutionOutput) -> float:
    """Peak position used by v0's post-hoc 795 nm gate.

    The argmax of the Savitzky-Golay-smoothed **raw** ``inputted_spectrum`` over
    the full measured range (A3-03, A5-04, A6-08), with the result's own
    smoothing parameters. This is not the fit-time peak estimator.

    Parameters
    ----------
    result : DeconvolutionOutput
        A stored or fresh result.

    Returns
    -------
    float
        Wavelength (nm) of the first maximum.

    Examples
    --------
    .. code-block:: python

        if peak_wavelength(result) > 795: ...
    """
    return smoothed_peak_wavelength(
        result.wavelengths, result.inputted_spectrum, result.smoothing_parameters
    )


def smoothed_peak_wavelength(
    wavelengths: np.ndarray, absorbance: np.ndarray, smoothing_parameters: Sequence[int]
) -> float:
    """Peak of the 795 nm gate computed from the input arrays (see :func:`peak_wavelength`).

    :func:`aunr_sma.pipeline.analyze_spectrum` uses it to apply the gate before
    fitting, on the same arrays the fit stores as ``wavelengths`` and
    ``inputted_spectrum``.

    Parameters
    ----------
    wavelengths : numpy.ndarray
        Wavelengths (nm) of the input spectrum.
    absorbance : numpy.ndarray
        Input absorbance, as read from file.
    smoothing_parameters : sequence of int
        Savitzky-Golay window and order.

    Returns
    -------
    float
        Wavelength (nm) of the first maximum of the smoothed absorbance.

    Examples
    --------
    .. code-block:: python

        peak = smoothed_peak_wavelength(wavelengths, absorbance, (51, 3))
    """
    window, order = smoothing_parameters[0], smoothing_parameters[1]
    smoothed = savgol_filter(absorbance, window, order)
    return wavelengths[int(np.argmax(smoothed))]


def is_complete(result: DeconvolutionOutput, threshold: float = 0.5) -> bool:
    """Red-edge completeness test of v0 (Fig 4a/b).

    Parameters
    ----------
    result : DeconvolutionOutput
        A stored or fresh result.
    threshold : float
        The last point of ``smoothed_spectrum`` (the fitted window after
        rebaselining) must be below this.

    Returns
    -------
    bool
        ``True`` when the spectrum reaches the baseline on the red edge.

    Examples
    --------
    .. code-block:: python

        complete = is_complete(result)
    """
    return bool(result.smoothed_spectrum[-1] < threshold)


def screen_sample(sample: ValidationSample, filters: SelectionFilters) -> tuple[str, float | None]:
    """Apply the post-hoc filters to one sample in v0's order.

    The order is completeness, name exclusion, peak gate, diameter. The first
    failing test names the outcome.

    Parameters
    ----------
    sample : ValidationSample
        Sample with its resolved truth.
    filters : SelectionFilters
        Thresholds.

    Returns
    -------
    reason : str
        ``'passed'``, ``'incomplete'``, ``'excluded'``, ``'peak'``,
        ``'diameter'`` or ``'no_truth'`` (v0 skipped samples without truth
        silently via ``except TypeError``).
    peak : float or None
        The peak wavelength, when it was computed.

    Examples
    --------
    .. code-block:: python

        reason, peak = screen_sample(sample, STRICT_FILTERS)
    """
    if not is_complete(sample.result, filters.completeness_threshold):
        return "incomplete", None
    if any(text in sample.source for text in filters.excluded_substrings):
        return "excluded", None
    peak = peak_wavelength(sample.result)
    threshold = filters.peak_threshold
    passes_peak = peak >= threshold if filters.inclusive else peak > threshold
    if not passes_peak:
        return "peak", peak
    if filters.min_diameter is not None:
        if sample.truth is None:
            return "no_truth", peak
        # NaN diameters fail the strict comparison, as in v0.
        if not float(sample.truth[2]) > filters.min_diameter:
            return "diameter", peak
    return "passed", peak


def select_samples(samples: Iterable[ValidationSample], filters: SelectionFilters) -> Selection:
    """Apply v0's post-hoc filters to a set of samples.

    Parameters
    ----------
    samples : iterable of ValidationSample
        Candidates, in order.
    filters : SelectionFilters
        E.g. :data:`FIG2_FILTERS` or :data:`STRICT_FILTERS`.

    Returns
    -------
    Selection
        Kept samples plus a per-sample log.

    Examples
    --------
    .. code-block:: python

        selection = select_samples(load_samples(files), FIG2_FILTERS)
        assert len(selection.kept) == 41
    """
    kept, rows = [], []
    for sample in samples:
        reason, peak = screen_sample(sample, filters)
        rows.append(
            {
                "name": sample.name,
                "source": sample.source,
                "complete": reason != "incomplete",
                "peak_wavelength": peak,
                "reason": reason,
            }
        )
        if reason == "passed":
            kept.append(sample)
    return Selection(kept, pd.DataFrame(rows, columns=list(_LOG_COLUMNS)))


_LOG_COLUMNS = ("name", "source", "complete", "peak_wavelength", "reason")


# -------------------------------------------------------------------------- table


def _group(name: str) -> str:
    return "HT" if any(marker in name for marker in HT_NAME_MARKERS) else "literature"


def _parity_fit_type(result: DeconvolutionOutput) -> str:
    # test_spectra_fit used 'len_dia_correlation' when present (even if it failed),
    # falling back to the relative-SD model only on a KeyError (A4-25).
    return CORRELATION_FIT if CORRELATION_FIT in result.fit_results else REL_STD_FIT


def sample_overlap(sample: ValidationSample) -> float | None:
    """Score one sample with the paper's overlap, as v0's ``visualize_overlaps`` did.

    Parameters
    ----------
    sample : ValidationSample
        Sample with its truth.

    Returns
    -------
    float or None
        Overlap of the primary fit with the projected normal; ``None`` when the
        truth length SD is NaN (v0 skipped the sample) or the fit failed
        (v0's ``'NA'``).

    Raises
    ------
    ValueError
        If the sample has no truth (v0 raised TypeError).

    Examples
    --------
    .. code-block:: python

        value = sample_overlap(sample)
    """
    if sample.truth is None:
        raise ValueError(f"{sample.name}: no truth to compute an overlap against")
    if np.isnan(sample.truth[1]):
        return None
    fit = sample.result.best_fit()
    if isinstance(fit, str):
        return None
    return overlap_with_projected_normal(fit[0], sample.truth).overlap


def validation_table(samples: Iterable[ValidationSample]) -> pd.DataFrame:
    """One tidy row per sample: the data behind Fig 2e-i, 4j-l and the parity statistics.

    Parameters
    ----------
    samples : iterable of ValidationSample
        Typically :attr:`Selection.kept`.

    Returns
    -------
    pandas.DataFrame
        Columns:

        * ``name``, ``source``
        * ``group``: ``'HT'`` if ``'Clean'`` or ``'nimbus'`` is in the name, else
          ``'literature'`` (A4-25: Long Rod and Dopamine count as literature).
        * ``procedure``: ``'650'`` if ``'650'`` is in the fit description, else
          ``'variable'`` (A4-30).
        * ``fit_type``: primary fit type (``fit_results`` first key).
        * ``parity_fit_type``: the fit ``test_spectra_fit`` read.
        * ``true_<parameter>`` and ``pred_<parameter>`` for the six
          :data:`SIZE_PARAMETERS` (predictions unrounded, NaN if the fit failed).
        * ``in_parity``: the sample enters the parity plots (fit succeeded and a
          truth exists).
        * ``overlap``: the paper's overlap (NaN when not scored).
        * ``in_overlap``: the sample enters the overlap statistics.

    Examples
    --------
    .. code-block:: python

        table = validation_table(selection.kept)
        table.loc[table["in_overlap"], "overlap"].mean()
    """
    rows = []
    for sample in samples:
        result = sample.result
        parity_type = _parity_fit_type(result)
        prediction = result.predicted_sizes(parity_type)
        overlap = sample_overlap(sample) if sample.truth is not None else None
        description = sample.description
        row: dict[str, Any] = {
            "name": sample.name,
            "source": sample.source,
            "group": _group(sample.name),
            "procedure": "650" if description is not None and "650" in description else "variable",
            "fit_type": result.primary_fit_type,
            "parity_fit_type": parity_type,
        }
        for i, parameter in enumerate(SIZE_PARAMETERS):
            row[f"true_{parameter}"] = np.nan if sample.truth is None else float(sample.truth[i])
        for i, parameter in enumerate(SIZE_PARAMETERS):
            row[f"pred_{parameter}"] = np.nan if prediction is None else float(prediction[i])
        row["in_parity"] = prediction is not None and sample.truth is not None
        row["overlap"] = np.nan if overlap is None else overlap
        row["in_overlap"] = overlap is not None
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- statistics


def _sequential_total(values: np.ndarray) -> float:
    # v0 used builtin sum() over NumPy arrays: left-to-right additions.
    return float(np.add.accumulate(values)[-1]) if len(values) else 0.0


def parity_statistics(
    parameter: str, true: Sequence[float], predicted: Sequence[float]
) -> ParityStatistics:
    """R^2 and MAE of a set of predictions (v0 formulas).

    Parameters
    ----------
    parameter : str
        Label stored on the result.
    true, predicted : sequence of float
        Paired values, in the order to sum.

    Returns
    -------
    ParityStatistics
        ``r2_score(true, predicted)`` and ``sum(|predicted - true|) / n`` with a
        sequential sum.

    Examples
    --------
    .. code-block:: python

        stats = parity_statistics("length_mean", [40.0, 50.0], [42.0, 47.0])
    """
    true_array = np.asarray(true, dtype=float)
    predicted_array = np.asarray(predicted, dtype=float)
    mae = _sequential_total(np.abs(predicted_array - true_array)) / len(true_array)
    return ParityStatistics(
        parameter, float(r2_score(true_array, predicted_array)), mae, len(true_array)
    )


def v0_parity_statistics(table: pd.DataFrame, parameter: str) -> ParityStatistics:
    """R^2 and MAE exactly as v0's ``test_spectra_fit.r_squared`` printed them.

    Parameters
    ----------
    table : pandas.DataFrame
        From :func:`validation_table`.
    parameter : str
        A v0 code (``'len_mean'``, ``'len_std'``, ``'ar_mean'``, ``'ar_std'``, ...)
        or a name from :data:`SIZE_PARAMETERS`.

    Returns
    -------
    ParityStatistics
        For every parameter except the AR SD: all ``in_parity`` samples in table
        order, with predictions **rounded to 0.1** (v0 read them from DataFrames
        built with ``round(x, 1)``; A4-26). For the AR SD: samples with a
        non-NaN truth, literature first then high-throughput, unrounded
        predictions.

    Examples
    --------
    .. code-block:: python

        stats = v0_parity_statistics(table, "len_mean")  # R^2 0.5509, MAE 9.0305 (Fig 2e)
    """
    name = V0_PARAMETER_CODES.get(parameter, parameter)
    rows = table[table["in_parity"]]
    true = rows[f"true_{name}"].to_numpy(dtype=float)
    predicted = rows[f"pred_{name}"].to_numpy(dtype=float)
    if name != "ar_std":
        # v0 quirk A4-26: printed statistics use the 0.1-rounded predictions.
        return parity_statistics(name, true, np.round(predicted, 1))
    order = [rows["group"] == "literature", rows["group"] == "HT"]
    keep = [mask & ~np.isnan(true) for mask in order]
    true_used = np.concatenate([true[mask] for mask in keep])
    predicted_used = np.concatenate([predicted[mask] for mask in keep])
    return parity_statistics(name, true_used, predicted_used)


def v0_literature_ar_mean_statistics(table: pd.DataFrame) -> ParityStatistics:
    """Compute the literature-only AR-mean statistics v0 printed in the Fig 2g plot.

    Parameters
    ----------
    table : pandas.DataFrame
        From :func:`validation_table`.

    Returns
    -------
    ParityStatistics
        Literature samples, unrounded predictions (R^2 0.8468, MAE 0.2917 for the
        paper set).

    Examples
    --------
    .. code-block:: python

        stats = v0_literature_ar_mean_statistics(table)
    """
    rows = table[table["in_parity"] & (table["group"] == "literature")]
    return parity_statistics(
        "ar_mean", rows["true_ar_mean"].to_numpy(float), rows["pred_ar_mean"].to_numpy(float)
    )


def parity_points(table: pd.DataFrame, parameter: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Points of one parity plot (Fig 2e-h), split as v0 coloured them.

    Parameters
    ----------
    table : pandas.DataFrame
        From :func:`validation_table`.
    parameter : str
        v0 code or :data:`SIZE_PARAMETERS` name.

    Returns
    -------
    dict
        ``{'HT': (true, predicted), 'literature': (true, predicted)}`` with
        unrounded predictions, in table order. For the AR SD v0 dropped
        literature points with a NaN truth; high-throughput NaNs (none in the
        paper set) would be left to matplotlib, which skips them.

    Examples
    --------
    .. code-block:: python

        points = parity_points(table, "len_mean")
        ht_true, ht_pred = points["HT"]
    """
    name = V0_PARAMETER_CODES.get(parameter, parameter)
    rows = table[table["in_parity"]]
    points = {}
    for group in ("HT", "literature"):
        subset = rows[rows["group"] == group]
        true = subset[f"true_{name}"].to_numpy(float)
        predicted = subset[f"pred_{name}"].to_numpy(float)
        if name == "ar_std" and group == "literature":
            keep = ~np.isnan(true)
            true, predicted = true[keep], predicted[keep]
        points[group] = (true, predicted)
    return points


def _stats(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values)), float(np.median(values))


def overlap_summary(table: pd.DataFrame) -> OverlapSummary:
    """Overlap statistics and subsets, as v0's ``visualize_overlaps`` computed them.

    Parameters
    ----------
    table : pandas.DataFrame
        From :func:`validation_table`.

    Returns
    -------
    OverlapSummary
        Scored samples in table order, split by procedure (``'650'`` in the
        description) and, within the 650 nm procedure, by primary fit type.

    Examples
    --------
    .. code-block:: python

        summary = overlap_summary(validation_table(selection.kept))
        print(summary.mean)  # Fig 2i mean line
    """
    rows = table[table["in_overlap"]]
    groups: dict[str, list[Any]] = {key: [] for key in _SUMMARY_LISTS}
    for row in rows.itertuples(index=False):
        groups["overlaps"].append(row.overlap)
        groups["names"].append(row.name)
        if row.procedure == "650":
            groups["overlaps_650"].append(row.overlap)
            groups["names_650"].append(row.name)
            # v0 grouped by `'rel_std' in list(obj.fit_results.keys())[0]` (A4-30).
            if "rel_std" in row.fit_type:
                groups["overlaps_650_rel_std"].append(row.overlap)
                groups["names_650_rel_std"].append(row.name)
            else:
                groups["overlaps_650_normal"].append(row.overlap)
                groups["names_650_normal"].append(row.name)
        else:
            groups["overlaps_variable"].append(row.overlap)
            groups["names_variable"].append(row.name)
    mean, std, median = _stats(groups["overlaps"])
    return OverlapSummary(mean, std, median, **groups)


_SUMMARY_LISTS = (
    "overlaps",
    "names",
    "overlaps_650",
    "names_650",
    "overlaps_variable",
    "names_variable",
    "overlaps_650_rel_std",
    "overlaps_650_normal",
    "names_650_rel_std",
    "names_650_normal",
)


def overlap_histogram(overlaps: Sequence[float], bins: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of overlaps as ``plt.hist(overlaps, bins=15)`` drew it (Fig 2i).

    Parameters
    ----------
    overlaps : sequence of float
        Scored overlaps.
    bins : int
        Number of equal-width bins between the minimum and maximum.

    Returns
    -------
    counts : numpy.ndarray
        Samples per bin.
    edges : numpy.ndarray
        ``bins + 1`` bin edges.

    Examples
    --------
    .. code-block:: python

        counts, edges = overlap_histogram(summary.overlaps)
    """
    return np.histogram(np.asarray(overlaps, dtype=float), bins=bins)


# ------------------------------------------------------------------- edge cutoffs


def edge_cutoff_aggregate_path(directory: str | os.PathLike[str], cutoff: int) -> Path:
    """File holding the validation aggregate of one tested cutoff.

    Edge-cutoff cell 16 saved the set fitted from ``cutoff`` nm (peak gate
    ``> cutoff + 5``) as ``<cutoff + 5>_nm_on.joblib``; the dataset ships them in
    ``Edge_cutoff_data/edge_cutoff_data.zip``.

    Parameters
    ----------
    directory : str or os.PathLike
        Folder with the extracted files.
    cutoff : int
        Tested cutoff (700, 710, ..., 850).

    Returns
    -------
    pathlib.Path
        ``directory / f"{cutoff + 5}_nm_on.joblib"``.

    Examples
    --------
    .. code-block:: python

        path = edge_cutoff_aggregate_path(extracted, 790)  # .../795_nm_on.joblib
    """
    return Path(directory) / f"{cutoff + 5}_nm_on.joblib"


def iter_edge_cutoff_tables(
    directory: str | os.PathLike[str], cutoffs: Sequence[int] = EDGE_CUTOFFS
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Yield validation tables of the stored per-cutoff aggregates, one at a time.

    Each aggregate is ~400 MB; they are loaded and released sequentially.

    Parameters
    ----------
    directory : str or os.PathLike
        Folder with ``705_nm_on.joblib`` ... ``855_nm_on.joblib``.
    cutoffs : sequence of int
        Cutoffs to read.

    Yields
    ------
    tuple of (int, pandas.DataFrame)
        Cutoff and :func:`validation_table` of its members (stored truths).

    Examples
    --------
    .. code-block:: python

        for cutoff, table in iter_edge_cutoff_tables(extracted):
            print(cutoff, len(table))
    """
    for cutoff in cutoffs:
        aggregate = legacy.load(edge_cutoff_aggregate_path(directory, cutoff))
        table = validation_table(samples_from_aggregate(aggregate))
        del aggregate
        yield cutoff, table


def edge_cutoff_summary(
    directory: str | os.PathLike[str], cutoffs: Sequence[int] = EDGE_CUTOFFS
) -> pd.DataFrame:
    """Fig 4j: overlap versus tested cutoff, from the stored per-cutoff aggregates.

    Parameters
    ----------
    directory : str or os.PathLike
        Folder with the extracted ``<cutoff + 5>_nm_on.joblib`` files.
    cutoffs : sequence of int
        Tested cutoffs (Fig 4j x axis; the bars sit at the cutoff, not cutoff + 5).

    Returns
    -------
    pandas.DataFrame
        One row per cutoff: ``cutoff``, ``peak_threshold`` (cutoff + 5),
        ``n_variable`` and ``mean_variable`` (bar colour and height: only samples
        fitted from the truncation edge, A4-32/A6-12), and ``n_all``,
        ``mean_all``, ``std_all``, ``median_all`` (every scored sample, as Edge
        cell 17 printed).

    Examples
    --------
    .. code-block:: python

        frame = edge_cutoff_summary(extracted)
        frame.plot.bar(x="cutoff", y="mean_variable")
    """
    rows = []
    for cutoff, table in iter_edge_cutoff_tables(directory, cutoffs):
        summary = overlap_summary(table)
        rows.append(
            {
                "cutoff": cutoff,
                "peak_threshold": cutoff + 5,
                "n_variable": len(summary.overlaps_variable),
                "mean_variable": _stats(summary.overlaps_variable)[0],
                "n_all": len(summary.overlaps),
                "mean_all": summary.mean,
                "std_all": summary.std,
                "median_all": summary.median,
            }
        )
    return pd.DataFrame(rows)
