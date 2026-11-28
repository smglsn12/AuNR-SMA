import json
from types import SimpleNamespace

import matplotlib.tri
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


# ---------------------------------------------------------------- dataset regression tests


@pytest.fixture(scope="module")
def stored_table(data_root):
    return app1.stored_predicted_sizes_table(data_root)


@pytest.mark.data
def test_recomputed_table_equals_stored_table(stored_table, data_root):
    recomputed = app1.predicted_sizes_table(data_root)
    assert list(recomputed["Name"]) == list(stored_table["Name"])
    assert list(recomputed.columns) == list(stored_table.columns)
    numeric = stored_table.select_dtypes("number").columns
    assert len(numeric) == 866
    for column in numeric:
        assert np.array_equal(recomputed[column], stored_table[column], equal_nan=True), column


@pytest.mark.data
def test_predictions_equal_notebook_printout(stored_table, workflow_fixtures):
    # A5 check: every printed digit of v0 cell 84 (43 predicted wells, 52 'NA')
    with open(workflow_fixtures / "application1" / "predictions_c084.json") as handle:
        printed = json.load(handle)["predictions"]
    assert list(printed) == list(stored_table["Name"])
    values = stored_table.set_index("Name")[list(app1.PREDICTION_COLUMNS)]
    for name, row in printed.items():
        expected = [np.nan if v is None else v for v in row]
        assert np.array_equal(values.loc[name].to_numpy(float), expected, equal_nan=True), name
    assert values["Predicted Length Mean"].notna().sum() == 43


@pytest.mark.data
def test_fig3_points_equal_notebook_printout(stored_table, workflow_fixtures):
    with open(workflow_fixtures / "application1" / "fig3a_points_c106.json") as handle:
        printed = np.array(json.load(handle)["rows"])
    panel = app1.fig3_contour_data(stored_table)[0]
    assert len(panel.values) == 42 and "A4" not in panel.names
    assert np.array_equal(panel.silver, printed[:, 0])
    assert np.array_equal(panel.hq_ratio, printed[:, 1])
    assert np.array_equal(panel.values, printed[:, 2])


@pytest.mark.data
def test_fig3_inputs_and_triangulation_match_v0(stored_table, replay_digests, fingerprint):
    for i, panel in enumerate(app1.fig3_contour_data(stored_table)):
        key = f"fig3_tricontourf/{i}"
        assert fingerprint(panel.hq_ratio) == replay_digests[f"{key}/x"]
        assert fingerprint(panel.silver) == replay_digests[f"{key}/y"]
        assert fingerprint(panel.values) == replay_digests[f"{key}/z"]
        assert fingerprint(panel.levels) == replay_digests[f"{key}/levels"]
        # A5-07: qhull keeps one point per duplicated site; same choice as matplotlib 3.5.1
        triangles = matplotlib.tri.Triangulation(panel.hq_ratio, panel.silver).triangles
        assert np.unique(triangles).tolist() == replay_digests[f"{key}/used"]
