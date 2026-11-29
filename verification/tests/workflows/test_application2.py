import csv
import json

import numpy as np
import pytest

from aunr_sma.workflows import application2 as app2

# v0's ENET/GPR grids include settings that do not converge (as in v0's own run)
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")


@pytest.fixture(scope="module")
def application2_fixtures(unit_fixtures_dir):
    # row_order.csv, cv_results.json and table_s2.json are also read by the unit tests,
    # so they stay in tests/fixtures; fitted_data.json is only used here.
    return unit_fixtures_dir / "workflows" / "application2"


@pytest.fixture(scope="module")
def table_s2_order(application2_fixtures):
    with open(application2_fixtures / "row_order.csv", newline="") as handle:
        return [row["name"] for row in csv.DictReader(handle)]


@pytest.fixture(scope="module")
def stored_cv(application2_fixtures):
    with open(application2_fixtures / "cv_results.json") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def table_s2_dataset(data_root, table_s2_order):
    return app2.order_rows(app2.application2_dataset(data_root), order=table_s2_order)


def test_dataset_in_recovered_order_equals_fitted_arrays(table_s2_dataset, workflow_fixtures):
    # the extracted X/y are what the stored GridSearchCV objects were refitted on
    with open(workflow_fixtures / "application2" / "fitted_data.json") as handle:
        fitted = json.load(handle)
    assert len(table_s2_dataset) == 73
    assert list(table_s2_dataset["Name"]) == fitted["names"]
    assert np.array_equal(table_s2_dataset[list(app2.INPUT_COLUMNS)].to_numpy(float), fitted["X"])
    assert np.array_equal(table_s2_dataset[list(app2.OUTPUT_COLUMNS)].to_numpy(float), fitted["Y"])


@pytest.fixture(scope="module")
def table_s2_reference(application2_fixtures):
    with open(application2_fixtures / "table_s2.json") as handle:
        return json.load(handle)


# Per-split CV scores, v1 (scikit-learn 1.9) vs stored (scikit-learn 1.0.2 on Windows); the
# largest relative differences measured are in the comments. KNR/GPR agree to the last ulp
# of the summation; KRR to LAPACK rounding; ENET to its solver tolerance (tol=1e-4; same
# within 6e-15 when re-run with scikit-learn 1.0.2); BR differs even between the original
# Windows run and scikit-learn 1.0.2 on macOS (4.7e-4) and its best grid point flips for the
# diameter std (Table S2 value unchanged at 0.1 %). SVR: 261 of 396 fast grid points are
# bit-exact, the rest differ by up to 1.7e-3 (libsvm tolerance); every best point agrees
# to 8e-16.
SPLIT_RTOL = {"GPR": 1e-15, "KNR": 1e-15, "KRR": 1e-6, "ENET": 1e-3, "BR": 2e-3, "SVR": 5e-3}
FAST = ["ENET", "BR", "KRR", "GPR", "KNR"]


def _check_model(dataset, stored_cv, table_s2_reference, model):
    searches = app2.grid_search_all(dataset, models=(model,))
    for output, by_model in searches.items():
        search, stored = by_model[model], stored_cv["scores"][output][model]
        params = [dict(p) for p in search.cv_results_["params"]]
        assert params == stored_cv["params"][model]
        splits = np.column_stack([search.cv_results_[f"split{k}_test_score"] for k in range(5)])
        assert np.allclose(splits, stored["split_test_scores"], rtol=SPLIT_RTOL[model], atol=0)
        if model != "BR":
            assert search.best_params_ == stored["best_params"], output
        # Table S2 entry (percent, 0.1 rounding) is reproduced for every model and output
        printed = table_s2_reference["notebook_cell18"][output][model]
        assert round(-100 * search.best_score_, 1) == round(100 * printed, 1)
        if model in ("GPR", "KNR"):
            assert search.best_score_ == pytest.approx(stored["best_score"], rel=1e-15, abs=0)


@pytest.mark.parametrize("model", FAST)
def test_deterministic_models_reproduce_stored_cv_scores(
    table_s2_dataset, stored_cv, table_s2_reference, model
):
    # T4: every per-split CV score of the deterministic models, with the recovered row order
    _check_model(table_s2_dataset, stored_cv, table_s2_reference, model)


# Six of SVR's 72 grid points (linear kernel with C = 1000) take 18-30 s per fit and push the
# full grid to about 2 h. Their stored MAPEs are at least 0.015 above each output's best score,
# so they cannot change Table S2; this test checks the other 66 points (app2.SVR_FAST_GRID,
# which the notebook's RECOMPUTE_SVR option uses) against the stored scores.


@pytest.mark.slow
def test_svr_reproduces_stored_cv_scores(table_s2_dataset, stored_cv, table_s2_reference):
    stored_row = {
        json.dumps(params, sort_keys=True): row
        for row, params in enumerate(stored_cv["params"]["SVR"])
    }
    inputs = table_s2_dataset[list(app2.INPUT_COLUMNS)]
    for output in app2.OUTPUT_COLUMNS:
        searches = [
            app2.grid_search("SVR", inputs, table_s2_dataset[output], param_grid=grid)
            for grid in app2.SVR_FAST_GRID
        ]
        stored = stored_cv["scores"][output]["SVR"]
        checked = 0
        for search in searches:
            splits = np.column_stack([search.cv_results_[f"split{k}_test_score"] for k in range(5)])
            # Grid order differs from the stored search, so match rows by their parameters.
            for scores, params in zip(splits, search.cv_results_["params"], strict=True):
                row = stored_row[json.dumps(params, sort_keys=True)]
                expected = stored["split_test_scores"][row]
                assert np.allclose(scores, expected, rtol=SPLIT_RTOL["SVR"], atol=0), params
                checked += 1
        assert checked == 66
        best = max(searches, key=lambda search: search.best_score_)
        assert best.best_params_ == stored["best_params"], output
        printed = table_s2_reference["notebook_cell18"][output]["SVR"]
        assert round(-100 * best.best_score_, 1) == round(100 * printed, 1)


# ---------------------------------------------------------------- Figure 3e-h

#: RMS distance (px on the 72-dpi panels, where a marker is 7 px wide) allowed between the
#: forests of FIG3EH_PUBLISHED_SETTINGS and the digitised published markers. The settings
#: give 3.0-3.3 px; a typical seed of the same settings gives 4.4-5.0 px, and the seed-17
#: grid search of earlier v1 versions gave 20 px on panel e.
FIG3EH_MAX_RMS_PX = 3.5


@pytest.fixture(scope="module")
def published_markers(workflow_fixtures):
    with open(workflow_fixtures / "application2" / "fig3eh_published_markers.json") as handle:
        return json.load(handle)["panels"]


def test_digitised_markers_match_the_published_split_and_true_values(published_markers, data_root):
    dataset = app2.application2_dataset(data_root).set_index("Name")
    for panel in published_markers.values():
        markers = panel["markers"]
        assert len(markers) == 73 and sum(m["assigned"] for m in markers) >= 68
        test = {m["name"] for m in markers if m["split"] == "test"}
        assert test == set(app2.FIG3EH_TEST_SAMPLES)
        true = dataset.loc[[m["name"] for m in markers], panel["output"]].to_numpy()
        assert np.array_equal(true, [m["true"] for m in markers])
        # x calibration: isolated markers lie within the 0.5 px rounding of their true value
        assert panel["calibration"]["x_residual_px_max"] < 0.55


def test_published_settings_reproduce_the_published_markers(published_markers, data_root):
    outputs = [panel["output"] for panel in published_markers.values()]
    assert outputs == list(app2.FIG3EH_PUBLISHED_SETTINGS)
    fitted = app2.fig3eh_data(app2.application2_dataset(data_root), outputs=outputs)
    for panel, parity in zip(published_markers.values(), fitted, strict=True):
        names = parity.train_names + parity.test_names
        values = np.r_[parity.train_predicted, parity.test_predicted]
        predicted = dict(zip(names, values, strict=True))
        published = {m["name"]: m["published"] for m in panel["markers"] if m["assigned"]}
        tied = {name for group in panel["ties"] for name in group}
        residuals = [predicted[n] - value for n, value in published.items() if n not in tied]
        # Same-colour markers in one pixel column are interchangeable: compare them sorted.
        for group in panel["ties"]:
            ours = np.sort([predicted[name] for name in group])
            residuals.extend(ours - np.sort([published[name] for name in group]))
        assert len(residuals) == len(published)
        rms_px = np.sqrt(np.mean(np.square(residuals))) * panel["calibration"]["px_per_unit_y"]
        assert rms_px < FIG3EH_MAX_RMS_PX, (panel["output"], rms_px)
