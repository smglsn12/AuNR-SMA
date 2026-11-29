"""The dataset loaders reproduce the tables behind the paper."""

from pathlib import Path

import numpy as np
import pandas as pd

from aunr_sma import datasets
from aunr_sma.analysis.figure_data import fig2_selection
from aunr_sma.workflows.application1 import PREDICTION_COLUMNS, predicted_sizes_table
from aunr_sma.workflows.application2 import read_labeled_runs

MANUAL = ["Long Rod", "Short_Rod_Wang"]


def test_validation_sizes_equal_the_fig2_truths() -> None:
    # Every measured rod, as in the Fig. 2 validation; v0 rounded its truths to 0.1.
    table = datasets.validation_set()
    # The 30 HT samples first, in file order, then our two manual samples.
    assert table.index.tolist() == [*read_labeled_runs()["Name"], *MANUAL]
    ht = table.iloc[:30]
    assert int(ht["n_particles"].sum()) == 39193
    assert table.loc[MANUAL, "n_particles"].tolist() == [7564, 3381]
    assert ht[list(datasets.REAGENTS)].sum(axis=1).eq(500.0).all()
    assert table.loc[MANUAL, ["well", *datasets.REAGENTS]].isna().all().all()
    shared = [s for s in fig2_selection().kept if s.result.name in table.index]
    # 19 HT samples and Long Rod; Short_Rod_Wang (peak near 695 nm) is not in Fig. 2.
    names = [s.result.name for s in shared]
    assert len(shared) == 20 and "Long Rod" in names and "Short_Rod_Wang" not in names
    for sample in shared:
        ours = table.loc[sample.result.name, list(datasets.SIZE_COLUMNS)].to_numpy(float)
        assert np.allclose(np.round(ours, 1), sample.truth, atol=1e-9), sample.result.name


def test_validation_spectra_are_the_stored_spectra(data_root: Path) -> None:
    table = datasets.validation_set(spectra=True)
    wavelengths = list(range(400, 1301))
    assert table.columns[-len(wavelengths) :].tolist() == wavelengths
    stored = read_labeled_runs()[[str(w) for w in wavelengths]].to_numpy(float)
    assert np.array_equal(table[wavelengths].iloc[:30].to_numpy(), stored)
    # Our manual samples on the same grid: NaN where the stored spectrum has no value.
    for name in MANUAL:
        csv = pd.read_csv(data_root / "All Spectra Corrected 11_23" / f"{name}.csv")
        spectrum = pd.Series(csv.iloc[:, 1].to_numpy(float), index=csv.iloc[:, 0].to_numpy(int))
        expected = spectrum.reindex(wavelengths).to_numpy()
        assert np.array_equal(
            table.loc[name, wavelengths].to_numpy(float), expected, equal_nan=True
        )
    assert table.loc["Long Rod", [400, 1300]].isna().all()


def test_application2_labels_are_the_rods_inside_the_simulated_range() -> None:
    # KI-099: the stored labels keep the rods with length > 10 nm and 5 < diameter < 50 nm.
    particles = datasets.validation_particles()
    # Application 2 used the 30 HT samples only.
    particles = particles[particles["sample"].isin(read_labeled_runs()["Name"])]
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
