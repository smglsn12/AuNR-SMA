"""The dataset loaders reproduce the tables behind the paper."""

import numpy as np

from aunr_sma import datasets
from aunr_sma.analysis.figure_data import fig2_selection
from aunr_sma.workflows.application1 import PREDICTION_COLUMNS, predicted_sizes_table
from aunr_sma.workflows.application2 import read_labeled_runs


def test_validation_sizes_equal_the_fig2_truths() -> None:
    # Every measured rod, as in the Fig. 2 validation; v0 rounded its truths to 0.1.
    table = datasets.validation_set()
    assert len(table) == 30 and int(table["n_particles"].sum()) == 39193
    assert table[list(datasets.REAGENTS)].sum(axis=1).eq(500.0).all()
    shared = [s for s in fig2_selection().kept if s.result.name in table.index]
    assert len(shared) == 19
    for sample in shared:
        ours = table.loc[sample.result.name, list(datasets.SIZE_COLUMNS)].to_numpy(float)
        assert np.allclose(np.round(ours, 1), sample.truth, atol=1e-9), sample.result.name


def test_application2_labels_are_the_rods_inside_the_simulated_range() -> None:
    # KI-099: the stored labels keep the rods with length > 10 nm and 5 < diameter < 50 nm.
    particles = datasets.validation_particles()
    inside = particles[
        (particles["length_nm"] > 10)
        & (particles["diameter_nm"] > 5)
        & (particles["diameter_nm"] < 50)
    ]
    assert len(particles) - len(inside) == 544
    groups = inside.groupby("sample", sort=False)
    means, sds = groups.mean(numeric_only=True), groups.std(ddof=0, numeric_only=True)
    columns = ("length_nm", "diameter_nm", "aspect_ratio")
    recomputed = np.column_stack([stat[c] for c in columns for stat in (means, sds)])
    stored = read_labeled_runs()[list(PREDICTION_COLUMNS)].to_numpy(dtype=float)
    assert np.max(np.abs(recomputed - stored)) < 1e-6


def test_ht_run_holds_the_paper_predictions() -> None:
    wells = datasets.ht_run(spectra=True)
    source = predicted_sizes_table()
    assert wells.index.tolist() == source["Name"].tolist()
    predicted = wells[list(datasets.SIZE_COLUMNS)].to_numpy()
    assert np.array_equal(
        predicted, source[list(PREDICTION_COLUMNS)].to_numpy(dtype=float), equal_nan=True
    )
    assert int(wells["length_mean_nm"].notna().sum()) == 43
    assert wells.columns[-1] == 1300 and wells[[450, 1300]].notna().all().all()


def test_simulations_shapes_and_usable_spheres() -> None:
    rods = datasets.simulated_rods()
    assert rods.shape == (10754, 1299)
    assert int(rods.loc[(20, 80)].idxmax()) == 836
    # Simulated rods: aspect ratio above 1.5 and up to 10.
    ratio = rods.index.get_level_values("length_nm") / rods.index.get_level_values("diameter_nm")
    assert ratio.min() > 1.5 and ratio.max() <= 10
    assert datasets.simulated_rods(simulated_only=False).shape == (46 * 491, 1299)
    assert datasets.simulated_spheres().shape == (513, 1299)
    assert datasets.simulated_spheres(usable_only=False).shape == (637, 1299)
