from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from aunr_sma.workflows import application1 as app1

# ---------------------------------------------------------------- synthetic unit tests


def _fit(name: str, key: str, statistics: object) -> SimpleNamespace:
    return SimpleNamespace(name=name, fit_results={key: [[[None, None, None, None, statistics]]]})


def test_fit_predictions_follows_v0_rules():
    results = [
        (
            "len_dia_rel_stdA1650_nm_on.joblib",
            _fit("A1", "len_dia_correlation_rel_std", [1, 2, 3, 4, 5, 6]),
        ),
        (
            "len_dia_correlationB1790_nm_on.joblib",
            _fit("B1", "len_dia_correlation", list(range(6))),
        ),
        # a failed fit stores a message where the statistics belong
        ("len_dia_correlationF2790_nm_on.joblib", _fit("F2", "len_dia_correlation", "Failed Fit")),
        ("fit_uncertianC1650_nm_on.joblib", ["Better Spectrum Please", None, None]),
    ]
    assert app1.fit_predictions(results) == {"A1": [1, 2, 3, 4, 5, 6], "B1": [0, 1, 2, 3, 4, 5]}


def test_fit_predictions_rejects_duplicate_samples():
    results = [
        (
            "len_dia_correlationA1650_nm_on.joblib",
            _fit("A1", "len_dia_correlation", list(range(6))),
        ),
        (
            "len_dia_correlationA1790_nm_on.joblib",
            _fit("A1", "len_dia_correlation", list(range(6))),
        ),
    ]
    with pytest.raises(ValueError, match="A1"):
        app1.fit_predictions(results)


def _table() -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "Name": ["A1", "A2", "A3", "A4"],
            "Ag": [25, 50, 75, 40],
            "HQ": [50, 25, 75, 17],
            "tNaBH4": [60, 60, 20, 30],
            "rNaBH4": [1.0, 0.25, 0.25, 0.266666667],
        }
    )
    for column in app1.PREDICTION_COLUMNS:
        table[column] = [40.0, np.nan, 60.0, 50.0]
    return table


def test_fig3_contour_data_points_and_exclusions():
    panels = app1.fig3_contour_data(_table())
    assert [p.parameter for p in panels] == ["Length Mean", "Length Std", "AR Mean", "AR Std"]
    first = panels[0]
    assert first.names == ["A1", "A3"]  # A2 has no prediction, A4 excluded by hand (A5-06)
    assert np.array_equal(first.silver, [25.0, 75.0])
    assert np.array_equal(first.hq_ratio, [50 / (1.0 * 60), 75 / (0.25 * 20)])
    assert first.silver_limits == (20.0, 78.75)  # over every remaining well, predicted or not
    assert first.ticks == [30.0, 60.0, 90.0]
    assert len(first.levels) == 20
    assert app1.fig3_contour_data(_table(), exclude=())[0].names == ["A1", "A3", "A4"]
