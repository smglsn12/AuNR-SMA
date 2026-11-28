import csv
import json

import numpy as np
import pandas as pd
import pytest

from aunr_sma.workflows import application2 as app2

# v0's ENET/GPR grids include settings that do not converge (as in v0's own run)
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

# ---------------------------------------------------------------- synthetic unit tests


def test_param_grid_sizes_match_table_s1_plus_gpr():
    sizes = {
        model: int(np.prod([len(v) for v in grid.values()]))
        for model, grid in app2.PARAM_GRID.items()
    }
    assert sizes == {
        "ENET": 42,
        "BR": 16,
        "KRR": 36,
        "GPR": 5,
        "KNR": 16,
        "SVR": 72,
        "RFR": 48,
        "GBR": 256,
    }
    assert set(app2.TABLE_S1_MODELS) == set(app2.MODEL_NAMES) - {"GPR"}


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    base = {c: [1.0, 2.0, 3.0] for c in app2.INPUT_COLUMNS}
    labeled = pd.DataFrame({"Name": ["L1", "L2", "L3"], "NIMBUS Name": ["a", "b", "c"], **base})
    for column in app2.OUTPUT_COLUMNS:
        labeled[column] = [10.0, 11.0, 12.0]
    labeled["400"] = 0.1
    labeled["450"] = 0.2
    sma = pd.DataFrame({"Name": ["A1", "A2", "A3"], **base, "450": [0.3, 0.4, 0.5]})
    for column in app2.OUTPUT_COLUMNS:
        sma[column] = [20.0, np.nan, 22.0]
    return labeled, sma


def test_assemble_dataset_drops_unpredicted_wells_and_partial_columns():
    dataset = app2.assemble_dataset(*_frames())
    assert list(dataset["Name"]) == ["L1", "L2", "L3", "A1", "A3"]
    assert "400" not in dataset and "NIMBUS Name" not in dataset and "450" in dataset
    assert list(dataset.index) == [0, 1, 2, 0, 2]  # labels repeat, as in v0


def test_order_rows_by_names_or_seed():
    dataset = app2.assemble_dataset(*_frames())
    ordered = app2.order_rows(dataset, order=["A3", "L1", "A1", "L3", "L2"])
    assert list(ordered["Name"]) == ["A3", "L1", "A1", "L3", "L2"]
    seeded = app2.order_rows(dataset, random_state=3)
    assert list(seeded["Name"]) == list(app2.order_rows(dataset, random_state=3)["Name"])
    with pytest.raises(ValueError):
        app2.order_rows(dataset, order=["A3", "L1"])
    with pytest.raises(ValueError):
        app2.order_rows(dataset)


def test_make_estimator_seeds_only_randomised_models():
    assert app2.make_estimator("RFR", random_state=5).random_state == 5
    assert app2.make_estimator("GBR", random_state=5).random_state == 5
    assert "random_state" not in app2.make_estimator("SVR").get_params()
    # v0 (scikit-learn 1.0.2) used a fixed C(1.0) * RBF(1.0) kernel for kernel=None
    gpr = app2.make_estimator("GPR")
    assert all(h.fixed for h in gpr.kernel.hyperparameters)
    assert repr(gpr.kernel) == "1**2 * RBF(length_scale=1)"


def test_grid_search_and_table_s2_on_toy_data():
    rng = np.random.default_rng(0)
    inputs = pd.DataFrame(rng.uniform(1, 10, size=(20, 7)), columns=list(app2.INPUT_COLUMNS))
    target = inputs.sum(axis=1)
    search = app2.grid_search(
        "ENET", inputs, target, param_grid={"alpha": [0.1, 1.0], "l1_ratio": [0.5]}
    )
    assert search.n_splits_ == 5
    table = app2.table_s2({"Predicted Length Mean": {"ENET": search}})
    assert table.loc["Predicted Length Mean", "ENET"] == -search.best_score_


def _toy_dataset(n: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.uniform(1, 10, size=(n, 7)), columns=list(app2.INPUT_COLUMNS))
    data.insert(0, "Name", [f"S{i}" for i in range(n)])
    data["Predicted Length Mean"] = data[list(app2.INPUT_COLUMNS)].sum(axis=1)
    return data


def test_place_test_samples_controls_train_test_split():
    data = _toy_dataset()
    wanted = [f"S{i}" for i in range(30, 40)]
    placed = app2._place_test_samples(data, wanted, split_random_state=34)
    _, test = app2.train_test_split(placed, random_state=34)
    assert sorted(test["Name"]) == sorted(wanted)
    rest = [name for name in placed["Name"] if name not in wanted]
    assert rest == [f"S{i}" for i in range(30)]  # other rows keep their order


@pytest.mark.slow
def test_fig3eh_data_places_the_requested_test_split():
    data = _toy_dataset()
    wanted = [f"S{i}" for i in range(10)]  # 25 % of 40 rows
    (panel,) = app2.fig3eh_data(
        data, test_samples=wanted, random_state=0, outputs=("Predicted Length Mean",)
    )
    assert sorted(panel.test_names) == sorted(wanted)
    assert len(panel.train_names) == 30 and not set(panel.train_names) & set(wanted)
    expected = data.set_index("Name").loc[panel.test_names, "Predicted Length Mean"]
    assert np.array_equal(panel.test_true, expected.to_numpy())
    again = app2.fig3eh_data(
        data, test_samples=wanted, random_state=0, outputs=("Predicted Length Mean",)
    )[0]
    assert np.array_equal(again.test_predicted, panel.test_predicted)  # seeded
    with pytest.raises(ValueError):
        app2.fig3eh_data(data, test_samples=wanted[:3], outputs=("Predicted Length Mean",))


# ---------------------------------------------------------------- dataset regression tests


@pytest.fixture(scope="module")
def table_s2_order(workflow_fixtures):
    with open(workflow_fixtures / "application2" / "row_order.csv", newline="") as handle:
        return [row["name"] for row in csv.DictReader(handle)]


def test_library_row_order_is_the_extracted_one(table_s2_order):
    assert list(app2.TABLE_S2_ROW_ORDER) == table_s2_order
    assert set(app2.FIG3EH_TEST_SAMPLES) < set(table_s2_order)


@pytest.fixture(scope="module")
def stored_cv(workflow_fixtures):
    with open(workflow_fixtures / "application2" / "cv_results.json") as handle:
        return json.load(handle)


@pytest.fixture(scope="module")
def table_s2_dataset(data_root, table_s2_order):
    return app2.order_rows(app2.application2_dataset(data_root), order=table_s2_order)


@pytest.mark.data
def test_dataset_in_recovered_order_equals_fitted_arrays(table_s2_dataset, workflow_fixtures):
    # the extracted X/y are what the authors' GridSearchCV objects were refitted on
    with open(workflow_fixtures / "application2" / "fitted_data.json") as handle:
        fitted = json.load(handle)
    assert len(table_s2_dataset) == 73
    assert list(table_s2_dataset["Name"]) == fitted["names"]
    assert np.array_equal(table_s2_dataset[list(app2.INPUT_COLUMNS)].to_numpy(float), fitted["X"])
    assert np.array_equal(table_s2_dataset[list(app2.OUTPUT_COLUMNS)].to_numpy(float), fitted["Y"])


@pytest.fixture(scope="module")
def table_s2_reference(workflow_fixtures):
    with open(workflow_fixtures / "application2" / "table_s2.json") as handle:
        return json.load(handle)


def test_extracted_best_scores_are_the_notebook_table(stored_cv, table_s2_reference):
    # the extracted best scores are Application_2_code cell 18, i.e. Table S2
    for output, row in table_s2_reference["notebook_cell18"].items():
        for model, printed in row.items():
            assert round(-stored_cv["scores"][output][model]["best_score"], 8) == printed
            published = table_s2_reference["published_percent"][output].get(model)
            assert published is None or round(100 * printed, 1) == published


# Per-split CV scores, v1 (scikit-learn 1.9) vs stored (scikit-learn 1.0.2 on Windows); the
# largest relative differences measured are in the comments. KNR/GPR agree to the last ulp
# of the summation; KRR to LAPACK rounding; ENET to its solver tolerance (tol=1e-4; same
# within 6e-15 when re-run with scikit-learn 1.0.2); BR differs even between the authors'
# machine and scikit-learn 1.0.2 on macOS (4.7e-4) and its best grid point flips for the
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


@pytest.mark.data
@pytest.mark.parametrize("model", FAST)
def test_deterministic_models_reproduce_stored_cv_scores(
    table_s2_dataset, stored_cv, table_s2_reference, model
):
    # T4: every per-split CV score of the deterministic models, with the recovered row order
    _check_model(table_s2_dataset, stored_cv, table_s2_reference, model)


# Six of SVR's 72 grid points (linear kernel with C = 1000) take 18-30 s per fit and push the
# full grid to about 2 h. Their stored MAPEs are at least 0.015 above each output's best score,
# so they cannot change Table S2; this test checks the other 66 points against the stored scores.
_SVR_GRID = app2.PARAM_GRID["SVR"]
SVR_TESTED_GRID = [
    {**_SVR_GRID, "kernel": ["rbf", "sigmoid"]},
    {**_SVR_GRID, "kernel": ["linear"], "C": [c for c in _SVR_GRID["C"] if c != 1.0e3]},
]


@pytest.mark.data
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
            for grid in SVR_TESTED_GRID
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
