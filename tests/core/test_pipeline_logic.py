"""Decision tree, stability test (A3-08), paper filters and output mapping, without fitting."""

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest

from aunr_sma.analysis.validation import peak_wavelength
from aunr_sma.core import AbsorptionDeconvolution
from aunr_sma.core.multistart import FAILED_FIT, X0_OUTSIDE_BOUNDS
from aunr_sma.pipeline import (
    StabilityCheckError,
    analyze_spectrum,
    classify_spectrum,
    is_fit_uncertain,
    run_batch,
    run_fit_on_all,
)
from aunr_sma.results import DeconvolutionOutput

from .conftest import synthetic


def fit(length_mean: float, chi: float = 1.0, diameter: float = 2.0) -> list:
    """A start-point result whose population length mean is ``length_mean``."""
    return [np.zeros((46, 491)), np.ones(4), None, chi, [length_mean, 1, diameter, 3, 4, 5], [0]]


OOB = [[50, 5.5, 0.05, 0.4], X0_OUTSIDE_BOUNDS]
BOUNDS = ([0], [1])


@pytest.mark.parametrize(
    ("output", "uncertain"),
    [
        ([None, [fit(80.0), fit(80.9), fit(80.5)], [], BOUNDS], False),
        ([None, [fit(80.0), fit(81.1)], [], BOUNDS], True),
        ([None, [OOB, OOB, fit(80.0), fit(80.4)], [], BOUNDS], False),  # leading OOB skipped
        ([None, [fit(80.0), OOB], [], BOUNDS], True),  # later OOB: IndexError in v0
        ([FAILED_FIT, [OOB, OOB], [fit(60.0)], BOUNDS], True),  # nothing usable
        # A3-08: 3-element failure -> the REJECTED fits are tested; agreement = stable.
        ([FAILED_FIT, [fit(60.0), fit(60.5)], BOUNDS], False),
        ([FAILED_FIT, [fit(60.0), fit(75.0)], BOUNDS], True),
        ([FAILED_FIT, [], BOUNDS], True),
    ],
)
def test_stability_test_semantics(output: list, uncertain: bool) -> None:
    assert is_fit_uncertain(output) is uncertain


def test_reference_only_moves_on_a_mismatch() -> None:
    # 80 -> 80.9 (ok) -> 81.8 is 1.8 from the reference 80 -> uncertain.
    assert is_fit_uncertain([None, [fit(80.0), fit(80.9), fit(81.8)], [], BOUNDS])


def test_runtime_error_in_rejected_fits_aborts_like_v0() -> None:
    with pytest.raises(StabilityCheckError) as info:
        is_fit_uncertain([FAILED_FIT, [fit(60.0), "runtime error"], BOUNDS])
    assert isinstance(info.value, TypeError)


def test_fit_frontend_fills_the_output_like_v0(monkeypatch: pytest.MonkeyPatch) -> None:
    canned = [FAILED_FIT, [], BOUNDS]
    monkeypatch.setattr(AbsorptionDeconvolution, "full_fit", lambda self, *a, **k: canned)
    smoothing = [51, 3]
    decon = AbsorptionDeconvolution(
        synthetic(), smoothing_parameters=smoothing, blue_edge_location=650
    )
    out = decon.fit_frontend(
        "len_dia_correlation", simulation_baseline=True, rebaseline_spectrum=True
    )
    prepared = decon.spectrum
    assert out.fit_results == {"len_dia_correlation": [canned]}
    assert out.inputted_spectrum is prepared.input_absorbance
    assert out.wavelengths is prepared.input_wavelengths
    assert out.smoothed_spectrum is prepared.smoothed
    # v0 quirk A3-18: positional shift into the v0 constructor.
    assert out.extracted_longitudinal is prepared.wavelengths
    assert out.longitudinal_wavelengths is None and out.longitudinal_threshold is None
    assert out.lengths is decon.long_dims and out.diameters is decon.short_dims
    assert out.ars is decon.ars and out.ar_len_matrix_ars is decon.profile_ars
    assert len(out.ars) == 851 and len(out.ar_len_matrix_ars) == 86
    assert out.smoothing_parameters is smoothing and out.blue_edge_location == 650
    assert (out.simulation_baseline, out.rebaseline_spectrum, out.fit_h12) == (True, True, False)
    assert out.fit_description is None and out.true_values is None and out.TEM_results is None


def test_bad_spectrum_cannot_be_fitted() -> None:
    decon = AbsorptionDeconvolution(synthetic(transverse=1.5), smoothing_parameters=[51, 3])
    assert decon.full_fit("len_dia_correlation") == "Fit not attempted, longitudinal too small"
    with pytest.raises(ValueError, match="bad"):
        decon.fit_frontend("len_dia_correlation")


class _CannedFits:
    """Replace fit_frontend with canned outputs, recording the calls.

    ``red_edge`` is the last value of the fitted window (completeness test).
    """

    def __init__(self, outputs: dict[str, list], red_edge: float | None = None) -> None:
        self.outputs = outputs
        self.smoothed = None if red_edge is None else np.array([0.0, 1.0, red_edge])
        self.calls: list[tuple[str, Any, dict]] = []

    def method(self) -> Any:
        """A plain function, so it binds like a method when set on the class."""
        return lambda decon, fit_type, **kwargs: self(decon, fit_type, **kwargs)

    def __call__(self, decon: AbsorptionDeconvolution, fit_type: str, **kwargs: Any) -> Any:
        self.calls.append((fit_type, decon.spectrum.blue_edge_location, kwargs))
        return DeconvolutionOutput(
            {fit_type: [self.outputs[fit_type]]},
            *[None] * 6,
            decon.name,
            smoothed_spectrum=self.smoothed,
        )


@pytest.mark.parametrize(
    ("rel_std", "len_dia", "expected_file", "uncertain"),
    [
        (
            [None, [fit(80.0), fit(80.2)], [], BOUNDS],
            None,
            "len_dia_rel_stdsynthetic650_nm_on.joblib",
            [False],
        ),
        (
            [None, [fit(80.0), fit(90.0)], [], BOUNDS],
            [None, [fit(80.0)], [], BOUNDS],
            "len_dia_correlationsynthetic650_nm_on.joblib",
            [True, False],
        ),
        (
            [None, [fit(80.0), fit(90.0)], [], BOUNDS],
            [FAILED_FIT, [], BOUNDS],
            "fit_uncertiansynthetic650_nm_on.joblib",
            [True, True],
        ),
    ],
)
def test_constrained_route(
    rel_std: list,
    len_dia: list | None,
    expected_file: str,
    uncertain: list[bool],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canned = _CannedFits({"len_dia_correlation_rel_std": rel_std, "len_dia_correlation": len_dia})
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    annotated: list[Any] = []
    result = analyze_spectrum(
        synthetic(),
        output_dir=tmp_path,
        smoothing_params=[51, 3],
        annotate=annotated.append,
        paper_filters=False,
    )
    assert result.route == "constrained_650" and result.uncertain == uncertain
    assert [p.name for p in tmp_path.iterdir()] == [expected_file]
    assert all(call[1] == 650 and call[2]["simulation_baseline"] for call in canned.calls)
    saved = joblib.load(tmp_path / expected_file)
    if uncertain == [True, True]:
        assert saved[0] == "Better Spectrum Please" and annotated == []
        assert all(obj.fit_description is None for obj in saved[1:])
    else:
        assert annotated == [result.output]
        assert saved.fit_description == (
            "650 nm on, red edge threhsold = None. Fully automated procedure"
        )


def test_variable_cutoff_and_red_cutoff_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canned = _CannedFits({"len_dia_correlation": [FAILED_FIT, [], BOUNDS]})
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    result = analyze_spectrum(synthetic(baseline=0.2), output_dir=tmp_path, paper_filters=False)
    assert result.route == "variable_cutoff"
    assert result.saved_path == tmp_path / "len_dia_correlationsynthetic790_nm_on.joblib"
    assert canned.calls[-1] == (
        "len_dia_correlation",
        790,
        {"simulation_baseline": False, "rebaseline_spectrum": True},
    )
    assert result.output.fit_description.startswith("790 nm on")
    # The red-cutoff variant fits only constrained-route spectra, without rebaselining.
    unfitted = analyze_spectrum(
        synthetic(baseline=0.2), procedure="red_cutoff", paper_filters=False
    )
    assert unfitted.output is None
    red = analyze_spectrum(synthetic(), procedure="red_cutoff", paper_filters=False)
    assert canned.calls[-1] == (
        "len_dia_correlation",
        790,
        {"simulation_baseline": False, "rebaseline_spectrum": False},
    )
    assert red.route == "constrained_650" and red.saved_path is None


@pytest.mark.parametrize("processes", [1, 2])
def test_run_batch_keeps_order_and_warns_on_shared_names(
    processes: int, caplog: pytest.LogCaptureFixture
) -> None:
    spectra = [
        synthetic(longitudinal_nm=700.0),
        synthetic(transverse=1.5),
        synthetic(longitudinal_nm=750.0),
    ]
    with caplog.at_level(logging.WARNING):
        results = run_batch(
            spectra, smoothing_params=[51, 3], processes=processes, paper_filters=False
        )
    assert [r.route for r in results] == ["peak_below_cutoff", "bad_spectrum", "peak_below_cutoff"]
    assert all(r.output is None and r.saved_path is None for r in results)
    assert all(r.rejected is None for r in results)
    assert results[0].summary() == "not fitted (peak_below_cutoff)"
    assert "synthetic" in caplog.text


# ----------------------------------------------------------------------- paper filters


def _stable(diameter: float) -> list:
    """A stable full_fit result whose best fit predicts mean diameter ``diameter``."""
    fits = [fit(80.0, diameter=diameter), fit(80.2, diameter=diameter)]
    return [fits[0], fits, [], BOUNDS]


@pytest.mark.parametrize("longitudinal_nm", [795.0, 796.0, 900.0])
def test_prefit_peak_is_the_analysis_peak(
    longitudinal_nm: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The gate is applied to the classifier's arrays; they must give the stored result's peak.
    monkeypatch.setattr(AbsorptionDeconvolution, "full_fit", lambda self, *a, **k: _stable(12.0))
    spectrum = synthetic(longitudinal_nm=longitudinal_nm)
    prepared = classify_spectrum(spectrum, [51, 3]).spectrum
    decon = AbsorptionDeconvolution(spectrum, smoothing_parameters=[51, 3], blue_edge_location=650)
    output = decon.fit_frontend("len_dia_correlation_rel_std", rebaseline_spectrum=True)
    assert np.array_equal(output.inputted_spectrum, prepared.input_absorbance)
    assert np.array_equal(output.wavelengths, prepared.input_wavelengths)
    assert peak_wavelength(output) == longitudinal_nm


def test_peak_gate_is_strict_and_runs_before_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canned = _CannedFits({"len_dia_correlation_rel_std": _stable(12.0)}, red_edge=0.1)
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    result = analyze_spectrum(
        synthetic(longitudinal_nm=795.0), output_dir=tmp_path, smoothing_params=[51, 3]
    )
    assert result.route == "constrained_650" and result.output is None
    assert result.saved_path is None
    assert result.rejected == "longitudinal peak at 795 nm, not above 795 nm"
    assert result.summary() == "rejected: longitudinal peak at 795 nm, not above 795 nm"
    assert canned.calls == [] and list(tmp_path.iterdir()) == []
    accepted = analyze_spectrum(
        synthetic(longitudinal_nm=796.0), output_dir=tmp_path, smoothing_params=[51, 3]
    )
    assert accepted.route == "constrained_650" and accepted.rejected is None
    assert accepted.saved_path.is_file()
    assert accepted.summary() == "80.0(1.0) 12.0(3.0) 4.0(5.0)"


def test_screening_failure_is_reported_as_rejected() -> None:
    result = analyze_spectrum(synthetic(transverse=1.5), smoothing_params=[51, 3])
    assert result.route == "bad_spectrum" and result.output is None
    assert result.rejected == "longitudinal peak is not the maximum of the spectrum (screening)"


@pytest.mark.parametrize(
    ("baseline", "fit_type", "route"),
    [
        (0.0, "len_dia_correlation_rel_std", "constrained_650"),
        (0.2, "len_dia_correlation", "variable_cutoff"),
    ],
)
@pytest.mark.parametrize(
    ("red_edge", "diameter", "reason"),
    [
        (0.1, 12.0, None),
        (0.5, 12.0, "red edge at 0.50 of the maximum, not below 0.5 (incomplete spectrum)"),
        # No diameter filter: the paper's 6 nm filter applies to the TEM diameter.
        (0.1, 2.0, None),
    ],
)
def test_post_fit_filters_drop_the_result_unsaved(
    baseline: float,
    fit_type: str,
    route: str,
    red_edge: float,
    diameter: float,
    reason: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canned = _CannedFits({fit_type: _stable(diameter)}, red_edge=red_edge)
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    annotated: list[Any] = []
    result = analyze_spectrum(
        synthetic(baseline=baseline),
        output_dir=tmp_path,
        smoothing_params=[51, 3],
        annotate=annotated.append,
    )
    assert result.rejected == reason and result.route == route
    if reason is None:
        assert result.saved_path.is_file()
        assert annotated == [result.output]
    else:
        assert result.output is None
        assert result.saved_path is None and list(tmp_path.iterdir()) == []
        assert annotated == []


def test_incomplete_spectrum_is_rejected_after_the_first_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    uncertain = [fit(80.0), [fit(80.0), fit(90.0)], [], BOUNDS]
    canned = _CannedFits(
        {"len_dia_correlation_rel_std": uncertain, "len_dia_correlation": _stable(12.0)},
        red_edge=0.9,
    )
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    result = analyze_spectrum(synthetic(), smoothing_params=[51, 3])
    assert result.route == "constrained_650" and result.rejected.startswith("red edge at 0.90")
    assert [call[0] for call in canned.calls] == ["len_dia_correlation_rel_std"]


def test_failed_and_uncertain_fits_are_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = [FAILED_FIT, [fit(60.0), fit(60.5)], BOUNDS]  # stable per A3-08
    canned = _CannedFits({"len_dia_correlation_rel_std": failed}, red_edge=0.1)
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    kept = analyze_spectrum(synthetic(), output_dir=tmp_path, smoothing_params=[51, 3])
    assert kept.rejected is None and kept.summary() == FAILED_FIT

    uncertain = [fit(80.0), [fit(80.0), fit(90.0)], [], BOUNDS]
    canned = _CannedFits(
        {"len_dia_correlation_rel_std": uncertain, "len_dia_correlation": uncertain}, red_edge=0.1
    )
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    unsure = analyze_spectrum(synthetic(), output_dir=tmp_path, smoothing_params=[51, 3])
    assert unsure.rejected is None and unsure.uncertain == [True, True]
    assert unsure.summary() == "no unique fit (Better Spectrum Please)"
    assert unsure.saved_path.name == "fit_uncertiansynthetic650_nm_on.joblib"


def test_v0_wrapper_keeps_the_filters_off(monkeypatch: pytest.MonkeyPatch) -> None:
    # A 793 nm peak and an incomplete red edge would both be rejected with the paper filters.
    canned = _CannedFits({"len_dia_correlation_rel_std": _stable(2.0)}, red_edge=0.9)
    monkeypatch.setattr(AbsorptionDeconvolution, "fit_frontend", canned.method())
    output = run_fit_on_all(synthetic(longitudinal_nm=793.0), smoothing_params=[51, 3])
    assert isinstance(output, DeconvolutionOutput)


def test_run_batch_reports_rejected_spectra() -> None:
    spectra = [synthetic(longitudinal_nm=700.0), synthetic(transverse=1.5)]
    results = run_batch(spectra, smoothing_params=[51, 3])
    assert [r.route for r in results] == ["peak_below_cutoff", "bad_spectrum"]
    assert [r.rejected for r in results] == [
        "longitudinal peak at 700 nm, not above 795 nm",
        "longitudinal peak is not the maximum of the spectrum (screening)",
    ]
