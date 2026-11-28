import json

import matplotlib.tri
import numpy as np
import pytest

from aunr_sma.workflows import application1 as app1


@pytest.fixture(scope="module")
def stored_table(data_root):
    return app1.stored_predicted_sizes_table(data_root)


def test_recomputed_table_equals_stored_table(stored_table, data_root):
    recomputed = app1.predicted_sizes_table(data_root)
    assert list(recomputed["Name"]) == list(stored_table["Name"])
    assert list(recomputed.columns) == list(stored_table.columns)
    numeric = stored_table.select_dtypes("number").columns
    assert len(numeric) == 866
    for column in numeric:
        assert np.array_equal(recomputed[column], stored_table[column], equal_nan=True), column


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


def test_fig3_points_equal_notebook_printout(stored_table, workflow_fixtures):
    with open(workflow_fixtures / "application1" / "fig3a_points_c106.json") as handle:
        printed = np.array(json.load(handle)["rows"])
    panel = app1.fig3_contour_data(stored_table)[0]
    assert len(panel.values) == 42 and "A4" not in panel.names
    assert np.array_equal(panel.silver, printed[:, 0])
    assert np.array_equal(panel.hq_ratio, printed[:, 1])
    assert np.array_equal(panel.values, printed[:, 2])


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
