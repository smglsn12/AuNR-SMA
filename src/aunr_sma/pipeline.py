"""The paper's automated procedure (Fig 4 decision tree) as library code.

v0 kept this procedure in notebook code: ``run_fit_on_all``
(``AuNR_SMA_Use_and_analysis.ipynb`` cell 4) and its variant
``run_fit_on_all_red_cutoff`` (``Edge_cutoff_threshold_selection.ipynb``
cell 3). For one spectrum it does:

1. **Classify** with a first-pass object (longitudinal extraction,
   threshold floor 0.001). Skip bad spectra and spectra whose longitudinal
   peak is bluer than ``red_edge_cutoff`` (790 nm). v0 applied the paper's
   795 nm peak gate only afterwards, in the analysis (A1-01); see
   :data:`aunr_sma.config.PEAK_THRESHOLD_NM` and the paper filters below.
2. If ``blue_threshold <= 0.02`` (the spectrum returns to baseline between the
   peaks): fit the window from 650 nm with the 4-parameter rel_std model
   (``simulation_baseline=True``). If its start points disagree by more than
   1 nm in mean length ("fit uncertain"), refit the same window with the
   5-parameter model; if that is uncertain too, the result is
   ``['Better Spectrum Please', first, second]``.
3. Otherwise fit the window from ``red_edge_cutoff`` with the 5-parameter
   model (``simulation_baseline=False``), with no stability test.

Results are saved with v0's file names (``len_dia_rel_std{name}650_nm_on.joblib``,
``len_dia_correlation{name}650_nm_on.joblib``, ``fit_uncertian{name}650_nm_on.joblib``,
``len_dia_correlation{name}{cutoff}_nm_on.joblib``).

v0's notebook also attached true sizes, TEM data and an overlap table to the
saved objects; pass an ``annotate`` callable to do that (see
:mod:`aunr_sma.analysis`).

**Paper filters.** For spectra without a measured size (the high-throughput
run of Fig 3i-l), the paper kept a fit only if the longitudinal peak lay above
795 nm and the red edge was complete (KI-001, KI-003); v0 applied these filters
after fitting, in the analysis notebooks. By default (``paper_filters=True``)
:func:`analyze_spectrum` applies them, together with the screening of step 1,
to every spectrum and drops a failing one: its result keeps its route, gives
the reason in ``rejected`` and has no output, and nothing is saved. The peak gate
uses the analysis definition
(:func:`aunr_sma.analysis.validation.peak_wavelength`) on the same input arrays,
so it is decided before fitting; completeness is tested on the fit. The
paper's third filter, a TEM mean diameter above 6 nm, needs a measured size and
applies only to the validation set. ``paper_filters=False`` reproduces v0's
``run_fit_on_all`` exactly.
"""

import logging
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np

from aunr_sma import config
from aunr_sma.analysis.validation import (
    UNLABELED_FILTERS,
    SelectionFilters,
    is_complete,
    smoothed_peak_wavelength,
)
from aunr_sma.core.deconvolution import AbsorptionDeconvolution
from aunr_sma.core.preprocessing import PreparedSpectrum, SpectrumSource, prepare_spectrum
from aunr_sma.io.spectra import find_name_collisions
from aunr_sma.results import DeconvolutionOutput

logger = logging.getLogger(__name__)

#: Fit window blue edge of the constrained procedure, as the integer v0 stored (650).
CONSTRAINED_BLUE_EDGE: int = int(config.CONSTRAINED_BLUE_EDGE_NM)

#: Default fit-time peak gate and window start ("790 nm on"), as the integer v0 used.
RED_EDGE_CUTOFF: int = int(config.TRUNCATION_NM)

#: ``blue_threshold`` at or below this selects the constrained 650 nm procedure.
BLUE_THRESHOLD_SPLIT: float = 0.02

#: Start points whose population length means differ by more than this (nm)
#: make a fit "uncertain".
STABILITY_TOLERANCE_NM: float = 1

#: Marker v0 put first in the list saved for spectra with no stable fit.
BETTER_SPECTRUM_PLEASE: str = "Better Spectrum Please"

#: v0's ``fit_description`` strings (typo "threhsold" preserved).
DESCRIPTION_TEMPLATE: str = "{} nm on, red edge threhsold = None. Fully automated procedure"

#: Thresholds of the paper filters (``paper_filters=True``), as the paper applied them to
#: spectra without a measured size (Fig 3i-l): peak above 795 nm (strict) and red edge below
#: 0.5 of the maximum. The 6 nm diameter filter needs a TEM size and is not applied.
PAPER_FILTERS: SelectionFilters = UNLABELED_FILTERS

Route = Literal["bad_spectrum", "peak_below_cutoff", "constrained_650", "variable_cutoff"]
Procedure = Literal["standard", "red_cutoff"]
#: What v0's ``run_fit_on_all`` returned: a result object, the uncertain list, or None.
PipelineOutput = DeconvolutionOutput | list[Any] | None


class StabilityCheckError(TypeError):
    """v0's stability test met a ``'runtime error'`` sentinel and aborted.

    In v0 the notebook's ``np.abs(fit_val - ...[4][0])`` then raised an
    uncaught ``TypeError`` (``'runtime error'[4][0]`` is ``'i'``) that stopped
    the whole batch (A3-08, WP-CORE-05). It is a ``TypeError`` subclass so the
    behaviour is unchanged; only the message is clearer.

    Examples
    --------
    .. code-block:: python

        try:
            uncertain = is_fit_uncertain(full_fit_output)
        except StabilityCheckError:
            uncertain = None  # v0 would have stopped the batch here
    """


@dataclass(frozen=True)
class Classification:
    """Route chosen by the first-pass classifier.

    Attributes
    ----------
    route : str
        ``'bad_spectrum'``, ``'peak_below_cutoff'``, ``'constrained_650'`` or
        ``'variable_cutoff'``.
    spectrum : PreparedSpectrum
        The classifier's preprocessing state (``blue_threshold``,
        ``longitudinal_peak_wavelength``, ...).

    Examples
    --------
    .. code-block:: python

        classification = classify_spectrum("Long Rod.csv", smoothing_params=[51, 3])
        print(classification.route, classification.spectrum.blue_threshold)
    """

    route: Route
    spectrum: PreparedSpectrum


@dataclass
class PipelineResult:
    """Outcome of :func:`analyze_spectrum` for one spectrum.

    Attributes
    ----------
    name : str
        Sample name.
    route : str
        Classifier route (see :class:`Classification`).
    output : DeconvolutionOutput, list or None
        Exactly what v0's ``run_fit_on_all`` returned; None for rejected spectra.
    uncertain : list of bool
        Stability verdicts of the 650 nm stages that ran (empty otherwise).
    saved_path : pathlib.Path or None
        File written, if ``output_dir`` was given and a result was produced.
    rejected : str or None
        Why the paper filters dropped the spectrum: the test, the measured value
        and the threshold, e.g. ``'longitudinal peak at 780 nm, not above 795
        nm'``. None for spectra that were not dropped.

    Examples
    --------
    .. code-block:: python

        result = analyze_spectrum("Long Rod.csv", smoothing_params=[51, 3])
        print(result.route, result.rejected, result.uncertain)
    """

    name: str
    route: Route
    output: PipelineOutput
    uncertain: list[bool]
    saved_path: Path | None = None
    rejected: str | None = None

    def summary(self) -> str:
        """Describe the outcome in one line, for printing batch results.

        Returns
        -------
        str
            ``'rejected: <reason>'``, the prediction summary of the result (the
            failure string for a failed fit), ``'no unique fit (Better Spectrum
            Please)'`` or ``'not fitted (<route>)'``.

        Examples
        --------
        .. code-block:: python

            for result in run_batch(csvs, smoothing_params=(51, 3)):
                print(result.name, result.summary())
        """
        if self.rejected is not None:
            return f"rejected: {self.rejected}"
        if isinstance(self.output, DeconvolutionOutput):
            return self.output.prediction_summary()
        if isinstance(self.output, list):
            return f"no unique fit ({BETTER_SPECTRUM_PLEASE})"
        return f"not fitted ({self.route})"


def classify_spectrum(
    spectrum: SpectrumSource,
    smoothing_params: Sequence[int] = (51, 3),
    red_edge_cutoff: int = RED_EDGE_CUTOFF,
    *,
    root: str | os.PathLike[str] | None = None,
) -> Classification:
    """Run the first-pass classifier and pick the route.

    v0: first ``Absorption_decon(..., pick_longitudinal=True,
    min_longitudinal_threshold=0.001)`` of ``run_fit_on_all`` and its
    ``if``/``elif`` chain.

    Parameters
    ----------
    spectrum : str, os.PathLike or sequence
        CSV path or ``(name, wavelengths, absorbance)``.
    smoothing_params : sequence of int, default (51, 3)
        Savitzky-Golay window and order.
    red_edge_cutoff : int, default 790
        Spectra with a longitudinal peak bluer than this are skipped.
    root : str or os.PathLike, optional
        Input root for the sample name.

    Returns
    -------
    Classification
        The route and the classifier state.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.pipeline import classify_spectrum

        route = classify_spectrum("Long Rod.csv", [51, 3]).route
    """
    prepared = prepare_spectrum(
        spectrum,
        smoothing_parameters=smoothing_params,
        pick_longitudinal=True,
        min_longitudinal_threshold=0.001,
        root=root,
    )
    if prepared.bad_spectrum:
        return Classification("bad_spectrum", prepared)
    # v0 quirk A1-01: the fit-time gate is "peak < 790 -> skip"; the 795 nm gate is post hoc.
    if prepared.longitudinal_peak_wavelength < red_edge_cutoff:
        return Classification("peak_below_cutoff", prepared)
    # v0 rule A1-13: round(np.float64, 2) threshold; <= 0.02 means baseline reached between peaks.
    if prepared.blue_threshold <= BLUE_THRESHOLD_SPLIT:
        return Classification("constrained_650", prepared)
    if prepared.blue_threshold >= BLUE_THRESHOLD_SPLIT:
        return Classification("variable_cutoff", prepared)
    raise ValueError(f"{prepared.name}: blue_threshold {prepared.blue_threshold!r} is not a number")


def is_fit_uncertain(
    full_fit_output: Sequence[Any], tolerance: float = STABILITY_TOLERANCE_NM
) -> bool:
    """Apply the notebook's "unique fit?" test (Fig 4g/h) with v0's exact semantics.

    v0: ``run_fit_on_all`` cell 4, lines 15-37 and 69-90.

    Parameters
    ----------
    full_fit_output : list
        One ``full_fit`` result (``fit_results[key][0]``).
    tolerance : float, default 1
        Allowed spread (nm) of the population length means.

    Returns
    -------
    bool
        True if the fit is uncertain.

    Raises
    ------
    StabilityCheckError
        Where v0 aborted with a TypeError (a ``'runtime error'`` entry).

    Notes
    -----
    The test reads ``full_fit_output[1]``. On success that is the list of
    accepted fits, but for the 3-element failure layout it is ``bad_fits``,
    so the rejected fits are tested; if they agree, the spectrum counts as
    stable and is saved with the string ``'Failed Fit, all fits hit bounds'``
    as its best fit (A3-08; this is how the paper's "bound failures" arose).
    Leading entries shorter than 4 (out-of-bounds start points) are skipped;
    a later one, or no usable entry, makes the fit uncertain (IndexError in
    v0). The reference value only moves when a start point differs from it.

    Examples
    --------
    .. code-block:: python

        uncertain = is_fit_uncertain(output.fit_results["len_dia_correlation_rel_std"][0])
    """
    candidates = full_fit_output[1]
    count = 0
    try:
        while len(candidates[count]) < 4:
            count += 1
        fit_val = candidates[count][4][0]
        uncertain = False
        for i in range(count, len(candidates)):
            if np.abs(fit_val - candidates[i][4][0]) > tolerance:
                fit_val = candidates[i][4][0]
                uncertain = True
    except IndexError:
        uncertain = True
    except TypeError as error:
        # v0 quirk A3-08: 'runtime error'[4][0] == 'i', and the subtraction raised; preserved.
        raise StabilityCheckError(
            "a 'runtime error' start point reached the stability test; v0 aborted here"
        ) from error
    return uncertain


def _save(obj: Any, output_dir: str | os.PathLike[str] | None, filename: str) -> Path | None:
    if output_dir is None:
        return None
    path = Path(output_dir) / filename
    joblib.dump(obj, path)
    logger.info("saved %s", path)
    return path


def _rejected(name: str, route: Route, reason: str) -> PipelineResult:
    logger.info("%s: rejected (%s)", name, reason)
    return PipelineResult(name, route, None, [], rejected=reason)


def _screening_rejection(classification: Classification) -> str | None:
    """Reason the screening or the 795 nm peak gate drops a spectrum (decided before fitting)."""
    if classification.route == "bad_spectrum":
        return "longitudinal peak is not the maximum of the spectrum (screening)"
    spectrum = classification.spectrum
    # The analysis gate's peak, from the same arrays the fit stores on its result.
    peak = smoothed_peak_wavelength(
        spectrum.input_wavelengths, spectrum.input_absorbance, spectrum.smoothing_parameters
    )
    threshold = PAPER_FILTERS.peak_threshold
    if peak <= threshold:
        return f"longitudinal peak at {peak:g} nm, not above {threshold:g} nm"
    return None


def _completeness_rejection(output: DeconvolutionOutput) -> str | None:
    """Reason the red-edge completeness test drops a fitted spectrum."""
    threshold = PAPER_FILTERS.completeness_threshold
    if is_complete(output, threshold):
        return None
    return (
        f"red edge at {output.smoothed_spectrum[-1]:.2f} of the maximum, "
        f"not below {threshold:g} (incomplete spectrum)"
    )


def _finish(
    output: DeconvolutionOutput,
    cutoff: int,
    annotate: Callable[[DeconvolutionOutput], None] | None,
) -> None:
    """Annotate a saved (stable) result and set its description, in v0's order."""
    if annotate is not None:
        annotate(output)
    output.fit_description = DESCRIPTION_TEMPLATE.format(cutoff)


def analyze_spectrum(
    spectrum: SpectrumSource,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    smoothing_params: Sequence[int] = (51, 3),
    red_edge_cutoff: int = RED_EDGE_CUTOFF,
    procedure: Procedure = "standard",
    profiles: np.ndarray | None = None,
    annotate: Callable[[DeconvolutionOutput], None] | None = None,
    root: str | os.PathLike[str] | None = None,
    paper_filters: bool = True,
) -> PipelineResult:
    """Run the paper's automated procedure on one spectrum.

    v0: notebook functions ``run_fit_on_all`` (``procedure='standard'``) and
    ``run_fit_on_all_red_cutoff`` (``procedure='red_cutoff'``).

    Parameters
    ----------
    spectrum : str, os.PathLike or sequence
        CSV path or ``(name, wavelengths, absorbance)``.
    output_dir : str or os.PathLike, optional
        Existing folder for the result file (v0 file names). Nothing is
        written when omitted.
    smoothing_params : sequence of int, default (51, 3)
        Savitzky-Golay window and order: (51, 3) for literature spectra,
        (101, 3) for the high-throughput validation set, [13, 3] reproduces
        the stored Application 1 fits. Stored on the result as given.
    red_edge_cutoff : int, default 790
        Fit-time peak gate and blue edge of the variable-cutoff window.
    procedure : {'standard', 'red_cutoff'}, default 'standard'
        ``'red_cutoff'`` is v0's ``run_fit_on_all_red_cutoff``: only
        constrained-route spectra are fitted, on the ``red_edge_cutoff`` window
        with ``rebaseline_spectrum=False`` (the "Red Cutoff" data of Fig 4k).
    profiles : numpy.ndarray, optional
        Single-particle profiles (loaded once per process when omitted).
    annotate : callable, optional
        Called on each stable result before it is described and saved (v0
        attached true sizes, TEM data and the overlap table at this point).
    root : str or os.PathLike, optional
        Input root for the sample name (:func:`aunr_sma.io.spectra.sample_name`).
    paper_filters : bool, default True
        Drop spectra that fail the screening, the 795 nm peak gate or the
        red-edge completeness test (:data:`PAPER_FILTERS`): the result gives the
        reason in ``rejected`` and has no output, and no file is written. False
        reproduces v0 (and v1.0.0) exactly.

    Returns
    -------
    PipelineResult
        Route, stability verdicts, v0-shaped output, saved path and rejection reason.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.pipeline import analyze_spectrum

        result = analyze_spectrum(
            "data/All Spectra Corrected 11_23/Long Rod.csv",
            smoothing_params=[51, 3],
            output_dir="results/790 nm on",
        )
        print(result.route, result.rejected, result.saved_path)
    """
    if procedure not in ("standard", "red_cutoff"):
        raise ValueError(f"procedure must be 'standard' or 'red_cutoff', got {procedure!r}")
    classification = classify_spectrum(spectrum, smoothing_params, red_edge_cutoff, root=root)
    name = classification.spectrum.name
    route = classification.route
    if paper_filters and (reason := _screening_rejection(classification)):
        return _rejected(name, route, reason)
    if route in ("bad_spectrum", "peak_below_cutoff"):
        logger.info("%s: skipped (%s)", name, route)
        return PipelineResult(name, route, None, [])
    if procedure == "red_cutoff" and route != "constrained_650":
        # v0's red-cutoff variant has no branch for measured-baseline spectra.
        return PipelineResult(name, route, None, [])

    common = {"smoothing_parameters": smoothing_params, "profiles": profiles, "root": root}
    if procedure == "red_cutoff" or route == "variable_cutoff":
        # The window from `red_edge_cutoff`, 5-parameter model, no stability test. The
        # red-cutoff variant (fitting constrained-route spectra here) skips the rebaseline.
        decon = AbsorptionDeconvolution(spectrum, blue_edge_location=red_edge_cutoff, **common)
        output = decon.fit_frontend(
            "len_dia_correlation",
            simulation_baseline=False,
            rebaseline_spectrum=procedure == "standard",
        )
        if paper_filters and (reason := _completeness_rejection(output)):
            return _rejected(name, route, reason)
        _finish(output, red_edge_cutoff, annotate)
        path = _save(
            output, output_dir, f"len_dia_correlation{decon.name}{red_edge_cutoff}_nm_on.joblib"
        )
        return PipelineResult(name, route, output, [], path)

    # Constrained procedure: both stages share one object, so stage 2 starts from the
    # target stage 1 rebaselined (exactly idempotent, A3-31).
    decon = AbsorptionDeconvolution(spectrum, blue_edge_location=CONSTRAINED_BLUE_EDGE, **common)
    first = decon.fit_frontend(
        "len_dia_correlation_rel_std", simulation_baseline=True, rebaseline_spectrum=True
    )
    first_uncertain = is_fit_uncertain(first.fit_results["len_dia_correlation_rel_std"][0])
    # Stage 2 refits the same rebaselined window, so completeness is decided here.
    if paper_filters and (reason := _completeness_rejection(first)):
        return _rejected(name, route, reason)
    if not first_uncertain:
        _finish(first, CONSTRAINED_BLUE_EDGE, annotate)
        path = _save(first, output_dir, f"len_dia_rel_std{decon.name}650_nm_on.joblib")
        return PipelineResult(name, route, first, [False], path)

    second = decon.fit_frontend(
        "len_dia_correlation", simulation_baseline=True, rebaseline_spectrum=True
    )
    second_uncertain = is_fit_uncertain(second.fit_results["len_dia_correlation"][0])
    if second_uncertain:
        # No description and no annotation on these objects, as in v0.
        output_list = [BETTER_SPECTRUM_PLEASE, first, second]
        path = _save(output_list, output_dir, f"fit_uncertian{decon.name}650_nm_on.joblib")
        return PipelineResult(name, route, output_list, [True, True], path)
    _finish(second, CONSTRAINED_BLUE_EDGE, annotate)
    path = _save(second, output_dir, f"len_dia_correlation{decon.name}650_nm_on.joblib")
    return PipelineResult(name, route, second, [True, False], path)


def run_fit_on_all(
    spectrum: SpectrumSource,
    output_dir: str | os.PathLike[str] | None = None,
    smoothing_params: Sequence[int] = (51, 3),
    red_edge_cutoff: int = RED_EDGE_CUTOFF,
    **kwargs: Any,
) -> PipelineOutput:
    """v0-compatible wrapper of :func:`analyze_spectrum` (standard procedure).

    v0: notebook function ``run_fit_on_all(spectrum, output_filepath,
    smoothing_params, red_edge_cuttoff)``. v0 crashed when no output folder
    was given; here nothing is saved instead. The paper filters are off, as in v0.

    Parameters
    ----------
    spectrum : str, os.PathLike or sequence
        CSV path or ``(name, wavelengths, absorbance)``.
    output_dir : str or os.PathLike, optional
        Folder for the result file.
    smoothing_params : sequence of int, default (51, 3)
        Savitzky-Golay window and order.
    red_edge_cutoff : int, default 790
        Peak gate and variable-cutoff window start.
    **kwargs
        ``profiles``, ``annotate`` or ``root`` (see :func:`analyze_spectrum`).

    Returns
    -------
    DeconvolutionOutput, list or None
        The stable result, ``['Better Spectrum Please', first, second]``, or
        None for skipped spectra.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.pipeline import run_fit_on_all

        output = run_fit_on_all("Long Rod.csv", "out/", smoothing_params=[51, 3])
    """
    return analyze_spectrum(
        spectrum,
        output_dir=output_dir,
        smoothing_params=smoothing_params,
        red_edge_cutoff=red_edge_cutoff,
        paper_filters=False,
        **kwargs,
    ).output


def run_fit_on_all_red_cutoff(
    spectrum: SpectrumSource,
    output_dir: str | os.PathLike[str] | None = None,
    smoothing_params: Sequence[int] = (51, 3),
    red_edge_cutoff: int = RED_EDGE_CUTOFF,
    **kwargs: Any,
) -> PipelineOutput:
    """v0-compatible wrapper of the "red cutoff" variant (argument set E, A2 Q3).

    v0: ``run_fit_on_all_red_cutoff`` in ``Edge_cutoff_threshold_selection.ipynb``
    cell 3 (defined but not called in the saved notebook; the data behind the
    Fig 4k "Red Cutoff" bar match its settings). The paper filters are off, as in v0.

    Parameters
    ----------
    spectrum : str, os.PathLike or sequence
        CSV path or ``(name, wavelengths, absorbance)``.
    output_dir : str or os.PathLike, optional
        Folder for the result file.
    smoothing_params : sequence of int, default (51, 3)
        Savitzky-Golay window and order.
    red_edge_cutoff : int, default 790
        Peak gate and window start.
    **kwargs
        ``profiles``, ``annotate`` or ``root`` (see :func:`analyze_spectrum`).

    Returns
    -------
    DeconvolutionOutput or None
        The fit of a constrained-route spectrum on the red-cutoff window, or
        None for every other spectrum.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.pipeline import run_fit_on_all_red_cutoff

        output = run_fit_on_all_red_cutoff("Long Rod.csv", smoothing_params=[51, 3])
    """
    return analyze_spectrum(
        spectrum,
        output_dir=output_dir,
        smoothing_params=smoothing_params,
        red_edge_cutoff=red_edge_cutoff,
        procedure="red_cutoff",
        paper_filters=False,
        **kwargs,
    ).output


def _analyze_worker(args: tuple[SpectrumSource, dict[str, Any]]) -> PipelineResult:
    spectrum, kwargs = args
    return analyze_spectrum(spectrum, **kwargs)


def run_batch(
    spectra: Iterable[SpectrumSource],
    *,
    output_dir: str | os.PathLike[str] | None = None,
    smoothing_params: Sequence[int] = (51, 3),
    red_edge_cutoff: int = RED_EDGE_CUTOFF,
    procedure: Procedure = "standard",
    annotate: Callable[[DeconvolutionOutput], None] | None = None,
    root: str | os.PathLike[str] | None = None,
    processes: int = 1,
    paper_filters: bool = True,
) -> list[PipelineResult]:
    """Run the automated procedure on many spectra (v0's notebook loops).

    Parameters
    ----------
    spectra : iterable
        CSV paths and/or ``(name, wavelengths, absorbance)`` sequences.
    output_dir : str or os.PathLike, optional
        Folder for result files.
    smoothing_params, red_edge_cutoff, procedure, annotate, root
        See :func:`analyze_spectrum`.
    processes : int, default 1
        Worker processes. One fit needs about 1.6 GB of memory; use at most 4.
        ``annotate`` must be picklable when ``processes > 1``.
    paper_filters : bool, default True
        Drop spectra that fail the paper filters (see :func:`analyze_spectrum`);
        False reproduces v0 exactly.

    Returns
    -------
    list of PipelineResult
        In input order; dropped spectra carry the reason in ``rejected``.

    Notes
    -----
    Inputs sharing a sample name overwrite each other's result files, as in
    v0 (KI-007); a warning lists them before the run.

    Examples
    --------
    .. code-block:: python

        from pathlib import Path
        from aunr_sma.config import data_dir
        from aunr_sma.pipeline import run_batch

        csvs = sorted((data_dir() / "All Spectra Corrected 11_23").glob("*.csv"))
        results = run_batch(csvs, output_dir="results/790 nm on", smoothing_params=[51, 3],
                            processes=4)
        rejected = [result for result in results if result.rejected]
    """
    spectra = list(spectra)
    # Same-name inputs overwrite each other's result files (v0 behaviour, KI-007): warn only.
    paths = [item for item in spectra if isinstance(item, str | os.PathLike)]
    find_name_collisions(paths, root)
    listed = [item[0] for item in spectra if not isinstance(item, str | os.PathLike)]
    duplicates = sorted({name for name in listed if listed.count(name) > 1})
    if duplicates:
        logger.warning("sample names given more than once (results overwrite): %s", duplicates)

    kwargs = {
        "output_dir": output_dir,
        "smoothing_params": smoothing_params,
        "red_edge_cutoff": red_edge_cutoff,
        "procedure": procedure,
        "annotate": annotate,
        "root": root,
        "paper_filters": paper_filters,
    }
    if processes <= 1:
        return [analyze_spectrum(spectrum, **kwargs) for spectrum in spectra]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(_analyze_worker, [(spectrum, kwargs) for spectrum in spectra]))
