"""T1 regression tests: v1 analysis of the stored v0 results vs v0's recorded outputs.

Golden values live in ``tests/fixtures/analysis/*.json``; each file records the
notebook cell it was taken from. The verification standard is <= 1e-12
relative (the values are in fact bit-identical on the reference machine).
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from aunr_sma import legacy
from aunr_sma.analysis import figure_data as fd
from aunr_sma.analysis.overlap import tem_population_matrix
from aunr_sma.analysis.validation import SIZE_PARAMETERS
from aunr_sma.io.tem import match_tem_file, particles_from_mat, truth_statistics, v0_file_order

pytestmark = pytest.mark.data
REL = 1e-12


def close(actual, expected) -> bool:
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    return actual.shape == expected.shape and bool(
        np.all(
            (np.isnan(actual) & np.isnan(expected))
            | (np.abs(actual - expected) <= REL * np.abs(expected))
        )
    )


@pytest.fixture(scope="module")
def gold(fixtures_dir: Path):
    def read(name: str) -> dict:
        return json.loads((fixtures_dir / "analysis" / name).read_text())

    return read


@pytest.fixture(scope="module")
def fig2(data_root: Path):
    selection = fd.fig2_selection(data_root)
    return selection, fd.validation_table(selection.kept)


@pytest.fixture(scope="module")
def aggregate(data_root: Path):
    return fd.load_aggregate_790(data_root)


# ------------------------------------------------------------------------------ Fig 2


def test_fig2_selection_matches_cell_55(fig2, gold) -> None:
    selection, _ = fig2
    expected = gold("fig2_validation.json")
    assert (
        dict(zip(selection.log["name"], selection.log["reason"], strict=True))
        == expected["outcomes"]
    )
    counts = selection.counts()
    assert counts["incomplete"] == expected["rejection_counts"]["incomplete"] == 12
    assert counts["peak"] == expected["rejection_counts"]["too close to threshold"] == 4
    assert counts["diameter"] == expected["rejection_counts"]["too low dia"] == 10
    assert len(selection.kept) == 41


def test_fig2_truths_predictions_and_overlaps_match_cells_58_and_64(fig2, gold) -> None:
    _, table = fig2
    samples = gold("fig2_validation.json")["samples"]
    assert table["name"].tolist() == [s["name"] for s in samples]
    truth = table[[f"true_{p}" for p in SIZE_PARAMETERS]].to_numpy()
    prediction = table[[f"pred_{p}" for p in SIZE_PARAMETERS]].to_numpy()
    assert close(truth, [s["truth"] for s in samples])
    assert close(prediction, [s["prediction"] for s in samples])
    assert close(table["overlap"], [s["overlap"] for s in samples])


def test_fig2i_validation_set_statistics(fig2, gold) -> None:
    _, table = fig2
    expected = gold("fig2_validation.json")
    data = fd.fig2i_overlaps("validation_set", table=table)
    stats = expected["overlap_statistics"]
    assert len(data.summary.overlaps) == stats["n"] == 41
    assert close(
        [data.summary.mean, data.summary.std, data.summary.median],
        [stats["mean"], stats["std"], stats["median"]],
    )
    assert data.summary.mean == pytest.approx(0.3022821951603981, rel=REL)
    assert data.counts.tolist() == expected["histogram_counts_41"]
    assert data.summary.names_650 == expected["overlap_650"]["names"]
    assert close(data.summary.overlaps_variable, expected["overlap_variable"]["overlaps"])
    assert close(data.summary.overlaps_650_rel_std, expected["overlap_650_rel_std"])
    assert close(data.summary.overlaps_650_normal, expected["overlap_650_normal"])


def test_fig2i_published_histogram_is_the_default(aggregate, gold) -> None:
    expected = gold("fig2i_published_fig4kl.json")["fig2i_published"]
    data = fd.fig2i_overlaps(aggregate=aggregate)
    assert (
        data.counts.tolist() == expected["counts"] == [5, 3, 5, 2, 4, 5, 4, 3, 3, 3, 1, 1, 2, 0, 1]
    )
    assert len(data.summary.overlaps) == expected["n"] == 42
    assert close(
        [data.summary.mean, data.summary.std, data.summary.median],
        [expected["mean"], expected["std"], expected["median"]],
    )


def test_fig2i_published_set_has_one_extra_sample(aggregate, fig2) -> None:
    _, table = fig2
    published = set(fd.fig2i_overlaps(aggregate=aggregate).summary.names)
    assert published - set(table["name"]) == {"C2_nimbus_062521_rnd_1"}


def test_fig2e_to_h_parity_statistics_match_cells_60_to_63(fig2, gold) -> None:
    _, table = fig2
    expected = gold("fig2_validation.json")
    panels = fd.fig2_parity(table)
    for panel, code in fd.FIG2_PARITY_PANELS.items():
        stats = panels[panel]["statistics"]
        assert close(
            [stats.r2, stats.mae], [expected["parity"][code]["r2"], expected["parity"][code]["mae"]]
        ), panel
    literature = panels["2g"]["literature_statistics"]
    reference = expected["parity_literature_ar_mean"]
    assert close([literature.r2, literature.mae], [reference["r2"], reference["mae"]])


def test_fig2e_to_h_points(fig2, gold) -> None:
    _, table = fig2
    samples = {s["name"]: s for s in gold("fig2_validation.json")["samples"]}
    panels = fd.fig2_parity(table)
    ht = [name for name in table["name"] if "Clean" in name or "nimbus" in name]
    assert len(ht) == 20
    true_ht, pred_ht = panels["2e"]["points"]["HT"]
    assert close(true_ht, [samples[n]["truth"][0] for n in ht])
    assert close(pred_ht, [samples[n]["prediction"][0] for n in ht])
    assert len(panels["2e"]["points"]["literature"][0]) == 21
    assert len(panels["2h"]["points"]["literature"][0]) == 14  # 7 NaN truths dropped


# ------------------------------------------------------------------------------ Fig 3


def test_fig3_unlabeled_set_and_histograms(data_root: Path, gold) -> None:
    expected = gold("fig3_unlabeled.json")
    selection = fd.fig3_unlabeled_selection(data_root)
    assert [s.name for s in selection.kept] == [p["name"] for p in expected["passed"]]
    assert len(selection.kept) == expected["n_passed"] == 97
    data = fd.fig3_unlabeled_histograms(data_root)
    assert data["names"] == expected["fig3_names"]
    assert len(data["names"]) == 64
    assert close(data["values"], expected["fig3_values"])
    for panel in ("3i", "3j", "3k", "3l"):
        assert data[panel].counts.tolist() == expected["counts"][panel], panel


def test_fig3_prediction_strings_equal_stored_tables(data_root: Path, gold) -> None:
    # Compared by position: several unlabeled samples share a name (KI-007).
    expected = [p["prediction"] for p in gold("fig3_unlabeled.json")["passed"]]
    kept = fd.fig3_unlabeled_selection(data_root).kept
    for sample, reference in zip(kept, expected, strict=True):
        assert sample.result.prediction_summary() == sample.result.output_table[1][2]
        assert sample.result.prediction_summary() == reference


# ------------------------------------------------------------------------------ Fig 4


def test_fig4k(data_root: Path, aggregate, gold) -> None:
    expected = gold("fig2i_published_fig4kl.json")["fig4k"]
    bars = fd.fig4k_cutoff_type(data_root, aggregate=aggregate)
    assert close([bars["blue"], bars["red"]], [expected["blue"], expected["red"]])
    assert bars["blue"] == pytest.approx(0.32099212865731974, rel=REL)
    assert bars["red"] == pytest.approx(0.10137620305214798, rel=REL)
    red = bars["red_summary"]
    assert close([red.std, red.median], [expected["red_std"], expected["red_median"]])


def test_fig4l(data_root: Path, aggregate, gold) -> None:
    expected = gold("fig2i_published_fig4kl.json")["fig4l"]
    bars = fd.fig4l_fit_uncertainty(data_root, aggregate=aggregate)
    assert close(
        [bars["one_fit"], bars["multiple_fits"]], [expected["one_fit"], expected["multiple_fits"]]
    )
    assert bars["one_fit"] == pytest.approx(0.3224443819329339, rel=REL)
    assert bars["multiple_fits"] == pytest.approx(0.060063774449122795, rel=REL)
    several = bars["multiple_fits_summary"]
    assert close(
        [several.std, several.median],
        [expected["multiple_fits_std"], expected["multiple_fits_median"]],
    )
    one = bars["one_fit_summary"]
    assert close(np.mean(one.overlaps_650_normal), expected["one_fit_normal_fallback"])


def test_fig4l_only_uncertain_normal_model(data_root: Path, gold) -> None:
    expected = gold("fig2i_published_fig4kl.json")["fig4l"]["only_uncertain_normal"]
    selection = fd.uncertain_fit_selection("normal", data_root)
    summary = fd.overlap_summary(fd.validation_table(selection.kept))
    assert close(
        [summary.mean, summary.std, summary.median],
        [expected["mean"], expected["std"], expected["median"]],
    )


def test_fig4_example_spectra(fig2) -> None:
    selection, _ = fig2
    panels = fd.fig4_example_spectra(selection)
    assert panels["4d"]["name"] == panels["4b"]["name"] == "D1_nimbus_051221"
    assert panels["4e"]["name"] == "Long Rod"
    assert panels["4b"]["absorbance"].max() == 1.0


@pytest.fixture(scope="module")
def edge_cutoff_dir(data_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    # Pre-extracted folder, or extract the Deflate64 zip (Python's zipfile cannot).
    given = os.environ.get("AUNR_SMA_EDGE_CUTOFF_DIR")
    if given and (Path(given) / "705_nm_on.joblib").exists():
        return Path(given)
    unzip = shutil.which("unzip")
    if unzip is None:
        pytest.skip("set AUNR_SMA_EDGE_CUTOFF_DIR or install unzip to extract the aggregates")
    target = tmp_path_factory.mktemp("edge_cutoff")
    subprocess.run(
        [unzip, "-q", str(data_root / fd.EDGE_CUTOFF_ZIP), "-d", str(target)], check=True
    )
    return target


@pytest.mark.slow
def test_fig4j_matches_edge_cells_17_to_21(edge_cutoff_dir: Path, gold) -> None:
    expected = gold("fig4j_edge_cutoff.json")
    frame = fd.fig4j_edge_cutoff(edge_cutoff_dir)
    assert frame["cutoff"].tolist() == expected["cutoffs"]
    assert frame["n_variable"].tolist() == expected["n_variable"]
    assert close(frame["mean_variable"], expected["mean_variable"])
    assert close(frame["mean_all"], expected["mean_all"])
    assert close(frame["std_all"], expected["std_all"])
    assert close(frame["median_all"], expected["median_all"])


# --------------------------------------------------------------------------- SI S1-S3


def test_si_s1_long_rod(data_root: Path, gold, fig2) -> None:
    expected = gold("si_overlaps.json")
    s1 = fd.si_s1_overlap_illustration(data_root)
    assert close(s1.overlap.overlap, expected["s1_long_rod_040424"])
    assert s1.overlap.overlap == pytest.approx(0.6009883460041656, rel=REL)
    assert s1.limits == fd.S1_S2_LIMITS
    _, table = fig2
    paper = table.loc[table["name"] == "Long Rod", "overlap"].iloc[0]
    assert close(paper, expected["long_rod_paper_files"])
    assert paper == pytest.approx(0.6009887949, rel=1e-9)


def test_si_s3_tables(aggregate, gold) -> None:
    expected = gold("si_overlaps.json")["s3"]
    rows = fd.si_s3_examples(aggregate=aggregate)
    for name, row in rows.items():
        reference = expected[name]
        overlap = row["illustration"].overlap.overlap
        assert close(overlap, reference["overlap"])
        assert f"{overlap:g}" == reference["printed_overlap"]
        assert row["truth_summary"] == reference["truth_summary"]
        assert row["prediction_summary"] == reference["prediction_summary"]
        assert row["fit_type"] == reference["fit_type"]
    assert list(rows) == ["C2_nimbus_051221", "B8_Post_Clean"]


def test_si_s2_rows(data_root: Path) -> None:
    rows = fd.si_s2_projection_examples(data_root)
    assert [row.name for row in rows] == ["B3_Post_Clean", "A12_Post_Clean", "Long Rod"]
    mats = v0_file_order((data_root / "TEM_Results").glob("*.mat"))
    for row in rows:
        sizes = particles_from_mat(loadmat(match_tem_file(row.name, mats)))
        assert list(row.truth) == truth_statistics(sizes)
        np.testing.assert_array_equal(
            row.measured, tem_population_matrix(sizes.lengths, sizes.diameters).T
        )
    # Colour-bar maxima used to identify the rows (si-11.png): 9e-3/2e-3, 2e-2/3.2e-3, 7e-3/4e-3.
    assert 7.5e-3 < rows[0].measured.max() <= 9e-3 and 1.75e-3 < rows[0].overlap.truth.max() <= 2e-3
    assert (
        1.75e-2 < rows[1].measured.max() <= 2e-2 and 2.8e-3 < rows[1].overlap.truth.max() <= 3.2e-3
    )
    assert 6e-3 < rows[2].measured.max() <= 7e-3 and 3.5e-3 < rows[2].overlap.truth.max() <= 4e-3


# ------------------------------------------------------------------------------- TEM


def test_tem_files_reproduce_stored_particles_and_truths(data_root: Path) -> None:
    mats = v0_file_order((data_root / "TEM_Results").glob("*.mat"))
    checked = 0
    for path in sorted((data_root / fd.PAPER_SET_DIR).glob("*.joblib")):
        result = legacy.load(path)
        if not result.lengths_to_hist:
            continue
        sizes = particles_from_mat(loadmat(match_tem_file(result.name, mats)))
        stored = result.tem_sizes()
        for mine, theirs in zip(
            (sizes.lengths, sizes.diameters, sizes.aspect_ratios),
            (stored.lengths, stored.diameters, stored.aspect_ratios),
            strict=True,
        ):
            assert mine.dtype == theirs.dtype and np.array_equal(mine, theirs)
        # The header string was written by v0 under numpy 1.21 (A4-11 round trip).
        header = result.output_table[0][2]
        parsed = [
            float(v)
            for v in header[len("Predictions ") :].replace("(", " ").replace(")", " ").split()
        ]
        assert truth_statistics(sizes) == parsed
        np.testing.assert_array_equal(
            tem_population_matrix(sizes.lengths, sizes.diameters, result.lengths, result.diameters),
            result.true_pop_matrix,
        )
        checked += 1
    assert checked == 21  # the 20 HT samples and Long Rod
