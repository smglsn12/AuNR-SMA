import numpy as np
import pandas as pd
import pytest

from aunr_sma.analysis.overlap import projected_normal_density
from aunr_sma.analysis.validation import (
    FIG2_FILTERS,
    STRICT_FILTERS,
    TruthSource,
    ValidationSample,
    overlap_summary,
    parity_statistics,
    resolve_truth,
    screen_sample,
    select_samples,
    table_header_truth,
    v0_parity_statistics,
    validation_table,
)
from aunr_sma.results import DeconvolutionOutput

WAVELENGTHS = np.arange(400, 1101)


def make_result(
    name: str = "Sample",
    sizes: tuple[float, ...] | None = (60.0, 8.0, 14.0, 2.0, 4.3, 0.6),
    fit_type: str = "len_dia_correlation",
    peak_nm: int = 900,
    last_smoothed: float = 0.1,
    description: str = "790 nm on, red edge threhsold = None. Fully automated procedure",
    true_values: list | None = None,
) -> DeconvolutionOutput:
    if sizes is None:
        best = "Failed Fit, all fits hit bounds"
    else:
        population = projected_normal_density(sizes[0], sizes[1], sizes[2], sizes[3])
        best = [population, None, None, 1.0, [np.float64(s) for s in sizes], None]
    spectrum = np.exp(-(((WAVELENGTHS - peak_nm) / 60.0) ** 2))
    result = DeconvolutionOutput(
        fit_results={fit_type: [[best, [], []]]},
        inputted_spectrum=spectrum,
        wavelengths=WAVELENGTHS,
        long_dims=np.arange(10, 501),
        short_dims=np.arange(5, 51),
        ars=np.linspace(1, 10, 91),
        ar_len_matrix_ars=np.linspace(1.5, 10, 86),
        name=name,
        smoothed_spectrum=np.array([1.0, last_smoothed]),
        smoothing_parameters=[51, 3],
        fit_description=description,
    )
    result.true_values = true_values
    return result


def test_prediction_summary_formats_like_v0() -> None:
    result = make_result(sizes=(37.45, 5.443, 7.54, 1.08, 5.13, 0.97))
    assert result.prediction_summary() == "37.4(5.4) 7.5(1.1) 5.1(1.0)"
    assert make_result(sizes=None).prediction_summary() == "Failed Fit, all fits hit bounds"


def test_table_header_truth_prefers_rounded_tem_statistics() -> None:
    result = make_result(true_values=[1.0] * 6)
    result.lengths_to_hist = [np.float64(40.0), np.float64(45.0)]
    result.diameters_to_hist = [np.float64(10.0), np.float64(11.0)]
    result.ars_to_hist = [np.float64(4.0), np.float64(4.1)]
    assert table_header_truth(result) == [42.5, 2.5, 10.5, 0.5, 4.0, 0.0]


def test_table_header_truth_without_tem() -> None:
    assert table_header_truth(make_result(true_values=[np.float64(45.41)] * 6))[0] == 45.41
    assert all(np.isnan(table_header_truth(make_result(true_values=None))))


def test_resolve_truth_policies() -> None:
    result = make_result(true_values=[7.0] * 6)
    result.lengths_to_hist = [np.float64(40.0)]
    result.diameters_to_hist = [np.float64(10.0)]
    result.ars_to_hist = [np.float64(4.0)]
    assert resolve_truth(result, "x.joblib", TruthSource.STORED)[0] == 7.0
    assert resolve_truth(result, "x.joblib", TruthSource.TABLE_HEADER)[0] == 40.0
    assert resolve_truth(result, "x.joblib", TruthSource.TABLE_HEADER_IF_MARKED)[0] == 7.0
    assert (
        resolve_truth(result, "A1_Post_Clean.joblib", TruthSource.TABLE_HEADER_IF_MARKED)[0] == 40.0
    )


@pytest.mark.parametrize(
    ("filters", "expected"), [(FIG2_FILTERS, "passed"), (STRICT_FILTERS, "peak")]
)
def test_peak_gate_inclusive_versus_strict(filters, expected) -> None:
    sample = ValidationSample(make_result(peak_nm=795), (60.0, 8.0, 14.0, 2.0, 4.3, 0.6), "s")
    assert screen_sample(sample, filters) == (expected, 795)


def test_screen_order_and_reasons() -> None:
    truth = (60.0, 8.0, 14.0, 2.0, 4.3, 0.6)
    thin = (60.0, 8.0, 6.0, 2.0, 4.3, 0.6)
    cases = [
        (ValidationSample(make_result(last_smoothed=0.6, peak_nm=700), truth, "a"), "incomplete"),
        (ValidationSample(make_result(), truth, "Zhang_2021_x.joblib"), "excluded"),
        (ValidationSample(make_result(peak_nm=700), thin, "b"), "peak"),
        (ValidationSample(make_result(), thin, "c"), "diameter"),
        (ValidationSample(make_result(), None, "d"), "no_truth"),
        (ValidationSample(make_result(), truth, "e"), "passed"),
    ]
    selection = select_samples([s for s, _ in cases], STRICT_FILTERS)
    assert selection.log["reason"].tolist() == [reason for _, reason in cases]
    assert [s.source for s in selection.kept] == ["e"]


def test_parity_statistics_v0_formulas() -> None:
    stats = parity_statistics("x", [1.0, 2.0, 3.0], [1.5, 2.0, 2.0])
    assert stats.mae == (0.5 + 0.0 + 1.0) / 3
    assert stats.r2 == pytest.approx(1 - (0.25 + 1.0) / 2.0)


def _table() -> pd.DataFrame:
    samples = [
        ValidationSample(
            make_result(
                "A1_Post_Clean",
                sizes=(40.04, 5.0, 10.0, 1.0, 4.0, 0.51),
                fit_type="len_dia_correlation_rel_std",
                description="650 nm on, red edge threhsold = None.",
            ),
            (41.0, 6.0, 10.5, 1.5, 4.1, np.nan),
        ),
        ValidationSample(
            make_result("Lit_1", sizes=(80.0, 9.0, 16.0, 2.0, 5.0, 0.7)),
            (78.0, 10.0, 15.0, 2.2, 5.2, 0.8),
        ),
        ValidationSample(make_result("Lit_2", sizes=None), (50.0, 5.0, 10.0, 1.0, 5.0, 0.5)),
        ValidationSample(
            make_result("Lit_3", sizes=(70.0, 7.0, 15.0, 1.5, 4.7, 0.65)),
            (72.0, 8.0, 15.0, 1.6, 4.8, 0.6),
        ),
    ]
    return validation_table(samples)


def test_validation_table_columns_and_flags() -> None:
    table = _table()
    assert table["group"].tolist() == ["HT", "literature", "literature", "literature"]
    assert table["procedure"].tolist() == ["650", "variable", "variable", "variable"]
    assert table["in_parity"].tolist() == [True, True, False, True]
    assert table["in_overlap"].tolist() == [True, True, False, True]


def test_v0_parity_rounds_predictions_except_for_ar_sd() -> None:
    table = _table()
    length = v0_parity_statistics(table, "len_mean")
    # 40.04 is rounded to 40.0 before the error is taken.
    assert length.mae == (abs(40.0 - 41.0) + abs(80.0 - 78.0) + abs(70.0 - 72.0)) / 3
    ar_sd = v0_parity_statistics(table, "ar_std")
    assert ar_sd.n == 2  # the HT sample has a NaN truth
    assert ar_sd.mae == pytest.approx((0.1 + 0.05) / 2)


def test_overlap_summary_groups() -> None:
    summary = overlap_summary(_table())
    assert summary.names == ["A1_Post_Clean", "Lit_1", "Lit_3"]
    assert summary.names_650_rel_std == ["A1_Post_Clean"]
    assert summary.names_variable == ["Lit_1", "Lit_3"]
    assert len(summary.as_v0_list()) == 13
    assert summary.mean == np.mean(summary.overlaps)
