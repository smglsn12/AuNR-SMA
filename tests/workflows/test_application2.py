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


# ---------------------------------------------------------------- extracted reference values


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
