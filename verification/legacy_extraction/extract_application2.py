"""Extract portable reference data from the Application 2 model file ``ML_models.joblib``.

One-off script for the paper-era environment (Python 3.7, scikit-learn 1.0.2, pandas
1.3.5, joblib 1.1.0; see ``reference_env/README.md``). ``ML_models.joblib`` holds the
``GridSearchCV`` objects behind Table S2 (v0 ``Application_2_code.ipynb`` cells 12-15).
They cannot be unpickled with scikit-learn >= 1.5, so everything v1 needs is written to
JSON/CSV here and v1 never unpickles scikit-learn objects.

What is extracted:

1. The row order the models were fitted on. v0 shuffled the 73-row dataset with an
   unseeded ``DataFrame.sample(frac=1.0)`` (cell 5, A7-01). The refitted best estimators
   keep their training data (``KNeighborsRegressor._fit_X`` / ``_y``, ``KernelRidge.X_fit_``,
   ``GaussianProcessRegressor.X_train_``); every fitted row is matched to the unshuffled
   dataset of cells 1-4 on all 7 inputs and all 6 outputs (A7-05).
2. Per output and model: ``best_params_``, ``best_score_``, ``best_index_`` and
   ``cv_results_`` (parameters, mean/std/rank and the five per-split test scores).
3. Checks: the recovered order matches the head and tail printed by cell 5; re-running
   ``GridSearchCV`` here (scikit-learn 1.0.2) on that order reproduces the stored
   per-split scores of the deterministic models.

Usage::

    reference_env/.venv/bin/python -I verification/legacy_extraction/extract_application2.py \
        --data <dataset root> --out <output dir>

``row_order.csv``, ``cv_results.json`` and ``provenance.json`` are committed to
``tests/fixtures/workflows/application2`` (the unit tests read them too),
``fitted_data.json`` to ``verification/fixtures/workflows/application2``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

INPUTS = ["H2O", "CTAB", "Au", "Ag", "HQ", "NaBH4", "NaBH4_2nd"]
OUTPUTS = [
    "Predicted Length Mean",
    "Predicted Length Std",
    "Predicted Diameter Mean",
    "Predicted Diameter Std",
    "Predicted AR Mean",
    "Predicted AR Std",
]
# v0 cell 8 (param_dic) key order = model order inside each output's list.
MODELS = ["ENET", "BR", "KRR", "GPR", "KNR", "SVR", "RFR", "GBR"]
ESTIMATORS = {
    "ENET": ElasticNet,
    "BR": BayesianRidge,
    "KRR": KernelRidge,
    "GPR": GaussianProcessRegressor,
    "KNR": KNeighborsRegressor,
    "SVR": SVR,
    "RFR": RandomForestRegressor,
    "GBR": GradientBoostingRegressor,
}
DETERMINISTIC = ["ENET", "BR", "KRR", "GPR", "KNR", "SVR"]
# SVR's 72-point grid (C up to 1e3 on unscaled volumes) takes hours under Rosetta,
# so the default replay leaves it out; it is checked in the modern environment.
DEFAULT_REPLAY = ["ENET", "BR", "KRR", "GPR", "KNR"]
# Index labels of the shuffled frame printed by Application_2_code cell 5 (head, tail).
CELL5_HEAD = [19, 62, 72, 88, 16]
CELL5_TAIL = [75, 12, 12, 0, 11]


def sha256_file(path: str) -> str:
    """Return the sha256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def to_json(value: object) -> object:
    """Convert numpy scalars/arrays inside ``value`` to plain Python objects."""
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return [to_json(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def assemble(data: str) -> pd.DataFrame:
    """Rebuild the unshuffled 73-row dataset exactly as v0 cells 1-4 did."""
    folder = os.path.join(data, "Application_2_data")
    db1 = pd.read_csv(os.path.join(folder, "Nimbus_070721_labeled_HT_Run.csv"))
    db2 = joblib.load(os.path.join(folder, "Spectra_amts_predicted_sizes.joblib"))
    db2n = db2.replace("NA", np.nan).dropna(axis=0)
    all_db = pd.concat([db1, db2n]).dropna(axis=1)
    all_db["source"] = ["labeled"] * len(db1) + ["sma"] * len(db2n)
    return all_db


def recover_order(all_db: pd.DataFrame, models: list) -> tuple[list, np.ndarray, np.ndarray]:
    """Match every fitted row to the unshuffled dataset; return positions, X and Y."""
    x_fit = np.asarray(models[0][4][0].best_estimator_._fit_X, dtype=float)
    for out in models:
        assert np.array_equal(out[4][0].best_estimator_._fit_X, x_fit)
        assert np.array_equal(out[2][0].best_estimator_.X_fit_, x_fit)
        assert np.array_equal(out[3][0].best_estimator_.X_train_, x_fit)
    y_fit = np.column_stack(
        [np.asarray(out[4][0].best_estimator_._y, dtype=float) for out in models]
    )
    for j, out in enumerate(models):
        assert np.array_equal(out[3][0].best_estimator_.y_train_, y_fit[:, j])
    x_all = all_db[INPUTS].to_numpy(dtype=float)
    y_all = all_db[OUTPUTS].to_numpy(dtype=float)
    positions = []
    for k in range(len(x_fit)):
        match = np.flatnonzero((x_all == x_fit[k]).all(axis=1) & (y_all == y_fit[k]).all(axis=1))
        assert len(match) == 1, (k, match)
        positions.append(int(match[0]))
    assert sorted(positions) == list(range(len(all_db))), "not a permutation"
    return positions, x_fit, y_fit


def cv_record(search: GridSearchCV, name: str) -> dict:
    """Return the scores of a fitted GridSearchCV (no timings).

    Deterministic models keep the five per-split test scores of every grid point (their
    mean is ``mean_test_score``); the randomised RFR/GBR keep ``mean_test_score`` only,
    which is all a statistical comparison needs (keeps the fixture small).
    """
    results = search.cv_results_
    record = {
        "best_params": to_json(search.best_params_),
        "best_score": float(search.best_score_),
        "best_index": int(search.best_index_),
    }
    if name in DETERMINISTIC:
        splits = np.column_stack(
            [results[f"split{split}_test_score"] for split in range(search.n_splits_)]
        )
        record["split_test_scores"] = to_json(splits)
    else:
        record["mean_test_score"] = to_json(results["mean_test_score"])
    return record


def replay(x: np.ndarray, y: np.ndarray, models: list, names: list) -> dict:
    """Re-run deterministic grid searches on the recovered order (scikit-learn 1.0.2)."""
    report = {}
    for j, output in enumerate(OUTPUTS):
        for m, name in enumerate(MODELS):
            if name not in names:
                continue
            stored = models[j][m][0]
            search = GridSearchCV(
                ESTIMATORS[name](),
                param_grid=stored.param_grid,
                scoring="neg_mean_absolute_percentage_error",
            )
            search.fit(pd.DataFrame(x, columns=INPUTS), y[:, j])
            deltas = [
                np.max(
                    np.abs(
                        search.cv_results_[f"split{s}_test_score"]
                        - stored.cv_results_[f"split{s}_test_score"]
                    )
                )
                for s in range(5)
            ]
            report[f"{output}/{name}"] = {
                "max_abs_split_score_difference": float(max(deltas)),
                "same_best_params": search.best_params_ == stored.best_params_,
                "best_score": float(search.best_score_),
            }
            print(output, name, report[f"{output}/{name}"], flush=True)
    return report


def main() -> None:
    """Extract the Application 2 reference data and write it to ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="dataset root")
    parser.add_argument("--out", required=True, help="output folder (test fixtures)")
    parser.add_argument(
        "--replay",
        nargs="*",
        default=DEFAULT_REPLAY,
        choices=DETERMINISTIC,
        help="deterministic models to re-run in this environment as a check",
    )
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model_path = os.path.join(args.data, "Application_2_data", "ML_models.joblib")
    # The authors' own model file, loaded once in this isolated legacy environment.
    models = joblib.load(model_path)

    all_db = assemble(args.data)
    positions, x_fit, y_fit = recover_order(all_db, models)
    ordered = all_db.iloc[positions]
    labels = [int(i) for i in ordered.index]
    checks = {
        "n_rows": len(positions),
        "cell5_head_matches": labels[:5] == CELL5_HEAD,
        "cell5_tail_matches": labels[-5:] == CELL5_TAIL,
        "names_unique": bool(all_db["Name"].is_unique),
    }

    order = pd.DataFrame(
        {
            "position": range(len(positions)),
            "name": list(ordered["Name"]),
            "source": list(ordered["source"]),
            "source_index": labels,
            "unshuffled_position": positions,
        }
    )
    order.to_csv(os.path.join(args.out, "row_order.csv"), index=False)
    with open(os.path.join(args.out, "fitted_data.json"), "w") as handle:
        json.dump(
            {
                "inputs": INPUTS,
                "outputs": OUTPUTS,
                "names": list(ordered["Name"]),
                "X": to_json(x_fit),
                "Y": to_json(y_fit),
            },
            handle,
        )
    # the grid (and its point order) is the same for every output
    params = {name: to_json(models[0][m][1]["params"]) for m, name in enumerate(MODELS)}
    for out in models:
        assert all(to_json(out[m][1]["params"]) == params[n] for m, n in enumerate(MODELS))
    cv_results = {
        "outputs": OUTPUTS,
        "models": MODELS,
        "params": params,
        "scores": {
            output: {name: cv_record(models[j][m][0], name) for m, name in enumerate(MODELS)}
            for j, output in enumerate(OUTPUTS)
        },
    }
    with open(os.path.join(args.out, "cv_results.json"), "w") as handle:
        json.dump(cv_results, handle)
    provenance = {
        "source": "data/Application_2_data/ML_models.joblib (Application_2_code.ipynb cells "
        "12-15) and the dataset of cells 1-4",
        "script": "verification/legacy_extraction/extract_application2.py",
        "date": datetime.date.today().isoformat(),
        "environment": {
            "python": sys.version.split()[0],
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "sha256": {
            name: sha256_file(os.path.join(args.data, "Application_2_data", name))
            for name in (
                "ML_models.joblib",
                "Nimbus_070721_labeled_HT_Run.csv",
                "Spectra_amts_predicted_sizes.joblib",
            )
        },
        "files": {
            "row_order.csv": "the 73 rows in the order the models were fitted on "
            "(position = row of X/y; unshuffled_position = row of the "
            "concatenated cells-1-4 frame)",
            "fitted_data.json": "X (7 inputs) and Y (6 outputs) exactly as stored in the "
            "refitted estimators",
            "cv_results.json": "grid points per model ('params', cv_results_ order) and per "
            "output and model: best_params, best_score, best_index and the per-split test "
            "scores (deterministic models) or mean test scores (RFR, GBR)",
        },
        "checks": checks,
    }
    print(json.dumps(checks, indent=1), flush=True)
    checks["deterministic_replay_sklearn_1_0_2"] = replay(x_fit, y_fit, models, args.replay)
    with open(os.path.join(args.out, "provenance.json"), "w") as handle:
        json.dump(provenance, handle, indent=1)


if __name__ == "__main__":
    main()
