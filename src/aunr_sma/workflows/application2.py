"""Application 2: machine-learning models from synthesis conditions to particle size.

Ports the paper path of the v0 notebooks ``Application_2_code.ipynb`` (Tables S1 and
S2) and ``Application_2_Fig.ipynb`` (Figure 3e-h):

- :func:`assemble_dataset` (code cells 1-4): 30 manually labeled validation-run samples
  plus the 43 unlabeled-run wells with an SMA prediction = 73 rows; 7 reagent volumes as
  inputs, the 6 size statistics as outputs.
- :data:`PARAM_GRID` (code cell 8): Table S1, plus the Gaussian-process grid the paper
  leaves out (A7-06).
- :func:`grid_search_all` / :func:`table_s2` (code cells 9, 12, 17, 18): an exhaustive
  grid search per model and output with 5-fold cross-validation scored by the mean
  absolute percentage error (MAPE); Table S2 is the best mean CV MAPE.
- :func:`fig3eh_data` (figure cells 7-11): a random forest per output trained on 75 % of
  the rows, with its train and test predictions; by default with the forest settings and
  seeds that reproduce the published panels (:data:`FIG3EH_PUBLISHED_SETTINGS`).

v0 seeded nothing (A7-01..A7-03): the rows were shuffled with an unseeded
``DataFrame.sample(frac=1.0)`` and the 5 folds of the unshuffled ``KFold`` follow that
order; random forests and gradient boosting ran without ``random_state``. v1 makes the
row order and every seed explicit arguments. The order behind Table S2 was recovered
from the authors' model file (:data:`TABLE_S2_ROW_ORDER`, see
``verification/legacy_extraction/extract_application2.py``); with it the deterministic
models reproduce Table S2. The order behind Figure 3e-h is lost, but its test split was
read off the published panels (:data:`FIG3EH_TEST_SAMPLES`), and the forest settings and
seeds that come closest to the published predictions were found by matching the
digitised panels (:data:`FIG3EH_PUBLISHED_SETTINGS`).

Example (Table S2 of the deterministic models)::

    data = order_rows(application2_dataset(), order=TABLE_S2_ROW_ORDER)
    print((100 * table_s2(grid_search_all(data, models=("ENET", "KNR")))).round(1))
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import BayesianRidge, ElasticNet
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from aunr_sma.config import data_dir
from aunr_sma.workflows.application1 import PREDICTION_COLUMNS, stored_predicted_sizes_table

__all__ = [
    "FIG3EH_PARAM_GRID",
    "FIG3EH_PUBLISHED_SETTINGS",
    "FIG3EH_TEST_SAMPLES",
    "INPUT_COLUMNS",
    "MODEL_NAMES",
    "OUTPUT_COLUMNS",
    "PARAM_GRID",
    "SVR_FAST_GRID",
    "TABLE_S1_MODELS",
    "TABLE_S2_ROW_ORDER",
    "ParityData",
    "application2_dataset",
    "assemble_dataset",
    "fig3eh_data",
    "grid_search",
    "grid_search_all",
    "make_estimator",
    "order_rows",
    "read_labeled_runs",
    "table_s2",
]

#: Model inputs: reagent volumes (uL) of the synthesis.
INPUT_COLUMNS: tuple[str, ...] = ("H2O", "CTAB", "Au", "Ag", "HQ", "NaBH4", "NaBH4_2nd")
#: Model outputs: the six size statistics.
OUTPUT_COLUMNS: tuple[str, ...] = PREDICTION_COLUMNS
#: Models in v0 order (Table S2 columns, plus GPR which the paper omits).
MODEL_NAMES: tuple[str, ...] = ("ENET", "BR", "KRR", "GPR", "KNR", "SVR", "RFR", "GBR")
#: Models listed in Tables S1 and S2.
TABLE_S1_MODELS: tuple[str, ...] = ("ENET", "BR", "KRR", "KNR", "SVR", "RFR", "GBR")

#: Hyper-parameter grids of v0 code cell 8 (Table S1; ``GPR`` is not in the paper).
#: ``GBR.alpha`` has no effect with the default squared-error loss (A7-04).
PARAM_GRID: dict[str, dict[str, list[Any]]] = {
    "ENET": {
        "alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
        "l1_ratio": [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0],
    },
    "BR": {"alpha_init": [1.0e-9, 1.0e-4, 1.0, 1.0e3], "lambda_init": [1.0e-9, 1.0e-4, 1.0, 1.0e3]},
    "KRR": {
        "kernel": ["linear", "rbf", "sigmoid"],
        "alpha": [0.001, 0.1, 1.0],
        "gamma": [1.0e-6, 1.0e-3, 1.0, 1.0e3],
    },
    "GPR": {"alpha": [1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3, 1.0]},
    "KNR": {"n_neighbors": [3, 5, 8, 13], "p": [1.5, 2.0, 3.0, 5.0]},
    "SVR": {
        "kernel": ["linear", "rbf", "sigmoid"],
        "epsilon": [0.1, 1.0],
        "C": [1.0e-6, 1.0e-3, 1.0, 1.0e3],
        "gamma": [1.0e-6, 1.0e-3, 1.0],
    },
    "RFR": {
        "n_estimators": [30, 100, 200, 500],
        "min_samples_leaf": [1, 2, 3, 5],
        "max_features": [0.3, 0.6, 1.0],
    },
    "GBR": {
        "alpha": [0.01, 0.1, 0.5, 0.9],
        "n_estimators": [30, 100, 200, 500],
        "min_samples_leaf": [1, 2, 3, 5],
        "learning_rate": [0.01, 0.03, 0.1, 0.3],
    },
}

#: SVR grid for recomputing the Table S2 SVR row in seconds: the 72-point
#: ``PARAM_GRID["SVR"]`` without its six linear-kernel points with C = 1000 (2 epsilons x
#: 3 gammas), 66 points. Those six take 18-30 s per fit (about 2 h for the full grid) and,
#: in the authors' stored search, score at least 0.015 (MAPE) worse than the best point for
#: every output, so they cannot change Table S2. A list of two grids, as ``GridSearchCV``
#: accepts.
SVR_FAST_GRID: list[dict[str, list[Any]]] = [
    {**PARAM_GRID["SVR"], "kernel": ["rbf", "sigmoid"]},
    {
        **PARAM_GRID["SVR"],
        "kernel": ["linear"],
        "C": [c for c in PARAM_GRID["SVR"]["C"] if c != 1.0e3],
    },
]

#: Random-forest grid of the Figure 3e-h notebook (figure cell 10; differs from Table S1,
#: A7-11).
FIG3EH_PARAM_GRID: dict[str, list[Any]] = {
    "n_estimators": [100],
    "min_samples_leaf": [1, 2, 3, 5, 8],
    "max_features": [0.1, 0.3, 0.6, 1.0],
}

#: Row order (sample names) the Table S2 models were cross-validated in. v0 shuffled
#: without a seed (A7-01); this order was read from the training data stored inside the
#: authors' fitted models (``Application_2_data/ML_models.joblib``, A7-05) and matches the
#: head and tail of the shuffled frame printed by ``Application_2_code.ipynb`` cell 5.
TABLE_S2_ROW_ORDER: tuple[str, ...] = (
    "B5", "F11", "G1", "H3", "B2", "G6", "F3", "F6", "B4", "F12_Post_Clean_sonic_071621",
    "H2_nimbus_052621", "E4_nimbus_052621", "C3", "B2_Post_Clean", "C3_Post_Clean",
    "B3_Post_Clean", "C2", "H4_Post_Clean", "A10", "H5", "G12_Post_Clean_sonic_071621",
    "C4_nimbus_052621", "A3", "D1", "A9", "H1_Post_Clean_REAL", "A7", "D3", "A1",
    "C2_nimbus_051221", "A6", "B6_post_clean_REAL", "G6_Post_Clean", "B4_Pre_Clean_sonic_0720",
    "H1_Post_Clean_actually_g7", "D1_nimbus_051221", "A4", "C7", "D4", "D1_Post_Clean",
    "D4_Post_Clean", "F4", "H1", "B8_Post_Clean", "D2_nimbus_051221", "H2", "D2", "E3",
    "G4_Post_Clean", "C6", "H4", "F5", "F1", "E6", "G3_nimbus_052621", "A12_Post_Clean",
    "D5_Post_Clean", "C4_Post_Clean", "A2", "C2_Post_Clean", "D5", "H6", "D6", "D12",
    "A7_Post_Clean", "C12", "H8", "G4", "G12", "D12_Post_Clean_sonic_071621", "B1",
    "A11_Post_Clean", "C7_Post_Clean",
)  # fmt: skip

#: The 19 test samples of the published Figure 3e-h. v0's split is not reproducible
#: (unseeded shuffle, A7-02), so they were read off the v0 output images
#: (``Application_2_Fig.ipynb`` cell 12): every orange (test) marker sits at its sample's
#: true value on the x axis, and the axes span exactly the range of the 73 true values.
#: In the six parity panels, all 81 complete orange markers lie within 0.9 px of a value
#: of these samples and all 89 complete blue (training) markers within 0.8 px of a value
#: of the other 54 (WP-WORKFLOWS report). The ten shuffled rows v0 printed (cell 7, first
#: and last five) agree: each lands on a test position exactly when it is listed here.
FIG3EH_TEST_SAMPLES: tuple[str, ...] = (
    "A10", "A12_Post_Clean", "A3", "A7_Post_Clean", "B8_Post_Clean", "C12", "C3_Post_Clean",
    "C4_Post_Clean", "C6", "D12", "D4_Post_Clean", "D5", "D6", "E3", "F6", "G3_nimbus_052621",
    "G4", "G6", "H5",
)  # fmt: skip

#: Random-forest settings and seeds that reproduce the published Figure 3e-h panels with
#: :func:`fig3eh_data`'s default row order (v0 chose them by an unseeded grid search, so
#: neither the choice nor the forests can be regenerated, A7-02). Found by matching the
#: forests' predictions to all markers of the published panels, digitised from the v0
#: outputs (``verification/legacy_extraction/digitize_fig3eh.py``; 68-71 of 73 markers per
#: panel are determined, the rest are hidden): for each of the 20 grid settings, the RMS
#: distance to the published markers over 200 seeds, then the best of seeds 0-999 for the
#: two best settings. ``min_samples_leaf=1`` is clear for all four panels (any larger leaf
#: is at least 1.9 times as far on average); ``max_features`` is clear for panels f-h (the
#: runner-up is 7-10 % further, 8-14 standard errors), while 0.1 and 0.3 are equally good
#: for panel e, where 0.3 has the closer best seed. With these seeds the predictions lie
#: 3.0-3.3 px RMS from the published markers on the 72-dpi panels (a marker is 7 px wide;
#: a typical seed gives 4.4-5.0 px). The two diameter outputs are not in the paper and
#: keep the grid search.
FIG3EH_PUBLISHED_SETTINGS: dict[str, dict[str, Any]] = {
    "Predicted Length Mean": {"min_samples_leaf": 1, "max_features": 0.3, "random_state": 736},
    "Predicted Length Std": {"min_samples_leaf": 1, "max_features": 0.1, "random_state": 869},
    "Predicted AR Mean": {"min_samples_leaf": 1, "max_features": 1.0, "random_state": 679},
    "Predicted AR Std": {"min_samples_leaf": 1, "max_features": 0.1, "random_state": 927},
}

_ESTIMATORS: dict[str, type[RegressorMixin]] = {
    "ENET": ElasticNet,
    "BR": BayesianRidge,
    "KRR": KernelRidge,
    "GPR": GaussianProcessRegressor,
    "KNR": KNeighborsRegressor,
    "SVR": SVR,
    "RFR": RandomForestRegressor,
    "GBR": GradientBoostingRegressor,
}
_RANDOMISED = ("RFR", "GBR")
LABELED_CSV = "Application_2_data/Nimbus_070721_labeled_HT_Run.csv"


def read_labeled_runs(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Read the 30 labeled samples of the validation runs (v0 code cell 1).

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        ``Nimbus_070721_labeled_HT_Run.csv`` as read by v0.

    Examples
    --------
    .. code-block:: python

        labeled = read_labeled_runs()
        print(len(labeled))  # 30
    """
    return pd.read_csv(data_dir(root) / LABELED_CSV)


def assemble_dataset(labeled: pd.DataFrame, sma_table: pd.DataFrame) -> pd.DataFrame:
    """Combine the labeled samples with the SMA-labeled wells (v0 code cells 3-4).

    v0::

        db2n = db2.replace('NA', np.nan).dropna(axis=0)
        all_db = pd.concat([db1, db2n]).dropna(axis=1)

    Wells without an SMA prediction are dropped (43 of 95 remain), then every column
    missing from either table (e.g. the 400-449 nm spectra) is dropped. Index labels are
    the original row labels of each table and therefore repeat; ``Name`` is unique.

    Parameters
    ----------
    labeled : pandas.DataFrame
        Output of :func:`read_labeled_runs`.
    sma_table : pandas.DataFrame
        Application 1 table (NaN where a well has no prediction), e.g.
        :func:`aunr_sma.workflows.application1.stored_predicted_sizes_table`.

    Returns
    -------
    pandas.DataFrame
        73 rows: 30 labeled, then 43 SMA-labeled, in their file order.

    Examples
    --------
    .. code-block:: python

        dataset = assemble_dataset(read_labeled_runs(), stored_predicted_sizes_table())
    """
    predicted = sma_table.dropna(axis=0)
    return pd.concat([labeled, predicted]).dropna(axis=1)


def application2_dataset(root: str | os.PathLike[str] | None = None) -> pd.DataFrame:
    """Return the 73-row Application 2 dataset from the dataset files.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root (default: :func:`aunr_sma.config.data_dir`).

    Returns
    -------
    pandas.DataFrame
        See :func:`assemble_dataset`.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.application2 import application2_dataset

        dataset = application2_dataset()
    """
    return assemble_dataset(read_labeled_runs(root), stored_predicted_sizes_table(root))


def order_rows(
    dataset: pd.DataFrame,
    *,
    order: Sequence[str] | None = None,
    random_state: int | None = None,
) -> pd.DataFrame:
    """Put the rows in a given order (by ``Name``) or shuffle them with a seed.

    Replaces v0's unseeded ``all_db.sample(frac=1.0)`` (A7-01, A7-02). Since the
    cross-validation folds are contiguous blocks of rows, the order decides the folds.

    Parameters
    ----------
    dataset : pandas.DataFrame
        Output of :func:`assemble_dataset`.
    order : sequence of str, optional
        Sample names in the wanted order, e.g. :data:`TABLE_S2_ROW_ORDER`. Must be a
        permutation of ``dataset["Name"]``.
    random_state : int, optional
        Seed for ``DataFrame.sample(frac=1.0)`` when ``order`` is not given.

    Returns
    -------
    pandas.DataFrame
        The reordered dataset.

    Raises
    ------
    ValueError
        If ``order`` is not a permutation of the sample names, or neither argument is
        given.

    Examples
    --------
    .. code-block:: python

        shuffled = order_rows(dataset, random_state=17)
    """
    if order is not None:
        names = list(dataset["Name"])
        if sorted(order) != sorted(names) or len(set(names)) != len(names):
            raise ValueError("order must be a permutation of the unique sample names")
        position = {name: i for i, name in enumerate(names)}
        return dataset.iloc[[position[name] for name in order]]
    if random_state is None:
        raise ValueError("give either order or random_state (v0's unseeded shuffle is not ported)")
    return dataset.sample(frac=1.0, random_state=random_state)


def make_estimator(model: str, random_state: int | None = None) -> RegressorMixin:
    """Create one of the eight v0 regressors with the defaults v0 ran with.

    Parameters
    ----------
    model : str
        One of :data:`MODEL_NAMES`.
    random_state : int, optional
        Seed for the randomised models (``RFR``, ``GBR``); ignored by the others. v0
        left it unset (A7-03).

    Returns
    -------
    sklearn.base.RegressorMixin
        Unfitted estimator.

    Examples
    --------
    .. code-block:: python

        forest = make_estimator("RFR", random_state=0)
    """
    if model in _RANDOMISED:
        return _ESTIMATORS[model](random_state=random_state)
    if model == "GPR":
        # With kernel=None, scikit-learn 1.0.2 (v0) used this fixed kernel; scikit-learn 1.9
        # fits ConstantKernel() * RBF() with optimised hyper-parameters instead, which
        # changes every GPR score. v0's kernel is passed explicitly.
        kernel = ConstantKernel(1.0, constant_value_bounds="fixed") * RBF(
            1.0, length_scale_bounds="fixed"
        )
        return GaussianProcessRegressor(kernel=kernel)
    return _ESTIMATORS[model]()


def grid_search(
    model: str,
    inputs: pd.DataFrame | np.ndarray,
    target: pd.Series | np.ndarray,
    *,
    param_grid: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Sequence[Any]]] | None = None,
    scoring: str = "neg_mean_absolute_percentage_error",
    random_state: int | None = None,
    n_jobs: int | None = None,
) -> GridSearchCV:
    """Run v0's grid search for one model and one output (v0 code cell 9).

    ``GridSearchCV`` with 5 unshuffled folds (v0's default ``cv=5``), refit on all rows.

    Parameters
    ----------
    model : str
        One of :data:`MODEL_NAMES`.
    inputs : pandas.DataFrame or numpy.ndarray
        Reagent volumes, rows in the cross-validation order.
    target : pandas.Series or numpy.ndarray
        One output column.
    param_grid : mapping or sequence of mappings, optional
        Grid to search (default: ``PARAM_GRID[model]``), or a list of grids such as
        :data:`SVR_FAST_GRID`.
    scoring : str, default ``"neg_mean_absolute_percentage_error"``
        scikit-learn scorer name.
    random_state : int, optional
        Seed for ``RFR``/``GBR``.
    n_jobs : int, optional
        Parallel jobs for ``GridSearchCV``.

    Returns
    -------
    sklearn.model_selection.GridSearchCV
        The fitted search; ``-best_score_`` is the Table S2 value.

    Examples
    --------
    .. code-block:: python

        search = grid_search("SVR", data[list(INPUT_COLUMNS)], data["Predicted Length Mean"])
        print(-search.best_score_)
    """
    grid = PARAM_GRID[model] if param_grid is None else param_grid
    search = GridSearchCV(
        make_estimator(model, random_state),
        # GridSearchCV takes one grid (a dict) or a list of grids.
        param_grid=dict(grid) if isinstance(grid, Mapping) else [dict(g) for g in grid],
        scoring=scoring,
        cv=KFold(n_splits=5),
        n_jobs=n_jobs,
    )
    return search.fit(inputs, target)


def grid_search_all(
    dataset: pd.DataFrame,
    *,
    models: Sequence[str] = MODEL_NAMES,
    outputs: Sequence[str] = OUTPUT_COLUMNS,
    param_grids: Mapping[str, Any] | None = None,
    random_state: int | None = None,
    n_jobs: int | None = None,
) -> dict[str, dict[str, GridSearchCV]]:
    """Run the grid search of every model for every output (v0 code cells 9 and 12).

    Parameters
    ----------
    dataset : pandas.DataFrame
        The 73-row dataset in cross-validation order (see :func:`order_rows`).
    models : sequence of str, default all eight
        Models to fit.
    outputs : sequence of str, default all six
        Output columns.
    param_grids : mapping, optional
        Grid per model where it differs from :data:`PARAM_GRID`, e.g.
        ``{"SVR": SVR_FAST_GRID}``.
    random_state : int, optional
        Seed for ``RFR``/``GBR``.
    n_jobs : int, optional
        Parallel jobs per grid search.

    Returns
    -------
    dict
        ``{output: {model: fitted GridSearchCV}}``.

    Examples
    --------
    .. code-block:: python

        searches = grid_search_all(order_rows(dataset, order=names), models=("ENET",))
    """
    inputs = dataset[list(INPUT_COLUMNS)]
    grids = {} if param_grids is None else param_grids
    return {
        output: {
            model: grid_search(
                model,
                inputs,
                dataset[output],
                param_grid=grids.get(model),
                random_state=random_state,
                n_jobs=n_jobs,
            )
            for model in models
        }
        for output in outputs
    }


def table_s2(searches: Mapping[str, Mapping[str, GridSearchCV]]) -> pd.DataFrame:
    """Tabulate the best cross-validated MAPE (v0 code cell 18, Table S2).

    Parameters
    ----------
    searches : mapping
        Output of :func:`grid_search_all`.

    Returns
    -------
    pandas.DataFrame
        One row per output, one column per model; values are fractions (Table S2 prints
        them in percent, rounded to 0.1).

    Examples
    --------
    .. code-block:: python

        print((100 * table_s2(searches)).round(1))
    """
    return pd.DataFrame(
        {
            output: {model: -search.best_score_ for model, search in row.items()}
            for output, row in searches.items()
        }
    ).T


@dataclass(frozen=True)
class ParityData:
    """Train/test predictions of one Figure 3e-h parity panel.

    Attributes
    ----------
    output : str
        Output column, e.g. ``'Predicted Length Mean'`` (panel e).
    train_names, test_names : list of str
        Samples in each split.
    train_true, train_predicted, test_true, test_predicted : numpy.ndarray
        Values drawn as the blue (train) and orange (test) points.
    best_params : dict
        Random-forest parameters used (``n_estimators``, ``min_samples_leaf``,
        ``max_features``): the fixed settings or those chosen by the grid search.

    Examples
    --------
    .. code-block:: python

        panel = fig3eh_data(application2_dataset())[0]
        print(panel.output, len(panel.test_true))  # Predicted Length Mean 19
    """

    output: str
    train_names: list[str]
    test_names: list[str]
    train_true: np.ndarray
    train_predicted: np.ndarray
    test_true: np.ndarray
    test_predicted: np.ndarray
    best_params: dict[str, Any]


def fig3eh_data(
    dataset: pd.DataFrame,
    *,
    order: Sequence[str] | None = None,
    test_samples: Sequence[str] | None = FIG3EH_TEST_SAMPLES,
    random_state: int = 17,
    split_random_state: int = 34,
    outputs: Sequence[str] = OUTPUT_COLUMNS,
    settings: Mapping[str, Mapping[str, Any]] | None = FIG3EH_PUBLISHED_SETTINGS,
) -> list[ParityData]:
    """Fit the Figure 3e-h random forests and return their parity data (figure cells 7-11).

    v0, per output: ``train_test_split(X, y, random_state=34)`` (19 test / 54 train rows)
    on the shuffled rows, then ``GridSearchCV(RandomForestRegressor(), FIG3EH_PARAM_GRID,
    scoring='neg_mean_squared_error')`` with 5 unshuffled folds on the training rows, and
    predictions of the refitted best forest. v0's shuffle and forests were unseeded (its
    ``random.seed(17)`` seeds Python's ``random``, which neither pandas nor scikit-learn
    use, A7-02); here ``random_state`` seeds the shuffle. By default the published
    train/test split is restored (:data:`FIG3EH_TEST_SAMPLES`), so every point sits at its
    published x position, and each paper panel's forest is fitted with the settings and
    seed of :data:`FIG3EH_PUBLISHED_SETTINGS`, whose predictions lie about 3 px RMS from
    the published markers (on the 72-dpi panels). Those seeds hold for the default row
    order only: another ``random_state``, ``order``, ``test_samples`` or
    ``split_random_state`` changes the training rows' order and so the forests. Paper
    panels: e = length mean, f = length std, g = AR mean, h = AR std (the diameter outputs
    are not in the paper).

    Parameters
    ----------
    dataset : pandas.DataFrame
        Output of :func:`assemble_dataset` (unshuffled).
    order : sequence of str, optional
        Explicit row order; when given, ``random_state`` only seeds the grid-search
        forests.
    test_samples : sequence of str or None, default :data:`FIG3EH_TEST_SAMPLES`
        Samples to put in the test split: they are moved to the row positions that
        ``train_test_split`` draws for testing, the other rows keep their relative order.
        ``None`` keeps the split the shuffle gives (v0's procedure with a seed).
    random_state : int, default 17
        Seed of the row shuffle and of the grid-search forests.
    split_random_state : int, default 34
        Seed of ``train_test_split`` (v0 value).
    outputs : sequence of str, default all six
        Output columns.
    settings : mapping or None, default :data:`FIG3EH_PUBLISHED_SETTINGS`
        Fixed forest settings per output (``min_samples_leaf``, ``max_features`` and the
        forest's ``random_state``; ``n_estimators`` is 100, as in v0's grid). Outputs
        missing from it are tuned by v0's grid search; ``None`` runs the grid search for
        every output (v0's procedure, with seeded forests).

    Returns
    -------
    list of ParityData
        One entry per output.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.workflows.application2 import application2_dataset, fig3eh_data

        panels = fig3eh_data(application2_dataset())  # the published panels
        searched = fig3eh_data(application2_dataset(), settings=None)  # v0's grid search
    """
    # The dataset's index labels repeat (two source tables); a positional index lets the
    # split rows be traced back to sample names. The split itself depends only on the
    # number of rows, so this changes nothing in the fit.
    shuffled = order_rows(dataset, order=order, random_state=random_state).reset_index(drop=True)
    if test_samples is not None:
        shuffled = _place_test_samples(shuffled, test_samples, split_random_state)
    inputs = shuffled[list(INPUT_COLUMNS)]
    names = shuffled["Name"]
    panels = []
    for output in outputs:
        x_train, x_test, y_train, y_test = train_test_split(
            inputs, shuffled[output], random_state=split_random_state
        )
        fixed = None if settings is None else settings.get(output)
        if fixed is None:
            search = grid_search(
                "RFR",
                x_train,
                y_train,
                param_grid=FIG3EH_PARAM_GRID,
                scoring="neg_mean_squared_error",
                random_state=random_state,
            )
            forest, params = search.best_estimator_, dict(search.best_params_)
        else:
            # v0's refit of the grid-search winner, with the winner and its seed given.
            params = {
                "n_estimators": 100,
                "min_samples_leaf": fixed["min_samples_leaf"],
                "max_features": fixed["max_features"],
            }
            forest = make_estimator("RFR", fixed["random_state"]).set_params(**params)
            forest.fit(x_train, y_train)
        panels.append(
            ParityData(
                output=output,
                train_names=list(names[x_train.index]),
                test_names=list(names[x_test.index]),
                train_true=y_train.to_numpy(dtype=float),
                train_predicted=forest.predict(x_train),
                test_true=y_test.to_numpy(dtype=float),
                test_predicted=forest.predict(x_test),
                best_params=params,
            )
        )
    return panels


def _place_test_samples(
    frame: pd.DataFrame, test_samples: Sequence[str], split_random_state: int
) -> pd.DataFrame:
    """Reorder rows so that ``train_test_split`` selects exactly ``test_samples`` for testing."""
    is_test = frame["Name"].isin(test_samples).to_numpy()
    if is_test.sum() != len(set(test_samples)):
        raise ValueError("every test sample must appear once in the dataset")
    # Row positions train_test_split draws for the test split of a frame this long.
    _, test_positions = train_test_split(np.arange(len(frame)), random_state=split_random_state)
    if len(test_positions) != is_test.sum():
        raise ValueError(f"train_test_split draws {len(test_positions)} test rows")
    order = np.empty(len(frame), dtype=int)
    mask = np.zeros(len(frame), dtype=bool)
    mask[test_positions] = True
    order[np.sort(test_positions)] = np.flatnonzero(is_test)
    order[~mask] = np.flatnonzero(~is_test)
    return frame.iloc[order].reset_index(drop=True)
