import json

import numpy as np
import pandas as pd
import pytest

from aunr_sma import legacy
from aunr_sma.workflows import plates

# ---------------------------------------------------------------- synthetic unit tests


def _plate_text(wavelengths: list[int], rows: str = "AB", columns: int = 3) -> str:
    """A miniature BioTek export with ``rows`` x ``columns`` wells."""
    lines = [
        "Procedure Summary",
        "",
        f"Read\tRead:  (A) Spectrum [{wavelengths[0]}nm to {wavelengths[-1]}nm by 1]",
        "",
    ]
    for k, _ in enumerate(wavelengths):
        lines.append("\t" + "\t".join(str(c + 1) for c in range(columns)))
        for r, letter in enumerate(rows):
            values = [
                "OVRFLW" if (k, r, c) == (0, 0, 1) else f"{0.1 * (k + 1) + r + c / 10:.3f}"
                for c in range(columns)
            ]
            lines.append(letter + "\t" + "\t".join(values) + "\tSpectrum Read#1")
    return "\n".join(lines) + "\n"


def test_read_plate_parses_wells_wavelengths_and_overflow(tmp_path):
    path = tmp_path / "plate.txt"
    path.write_text(_plate_text([300, 301]), encoding="cp1252")
    plate = plates.read_plate(path, n_rows=2, n_columns=3)
    assert list(plate.index) == ["A1", "A2", "A3", "B1", "B2", "B3"]
    assert list(plate.columns) == [300.0, 301.0]
    assert plate.loc["A2", 300.0] == 4.0  # OVRFLW
    assert plate.loc["B3", 301.0] == pytest.approx(0.2 + 1 + 0.2)
    assert plate.dtypes.unique().tolist() == [np.dtype(float)]


def test_read_plate_without_read_line_raises(tmp_path):
    path = tmp_path / "plate.txt"
    path.write_text(_plate_text([300, 301]).replace("Read\tRead:", "Note\tRead:"))
    with pytest.raises(ValueError, match="Read"):
        plates.read_plate(path, n_rows=2, n_columns=3)


def _synthetic_nirvana(n_wells: int = 3) -> pd.DataFrame:
    wavelengths = np.arange(350.0, 1351.0)
    rng = np.random.default_rng(0)
    values = rng.uniform(0.1, 1.0, size=(n_wells, len(wavelengths))).round(6)
    return pd.DataFrame(values, index=[f"A0{i + 1}" for i in range(n_wells)], columns=wavelengths)


def _synthetic_plate(n_wells: int = 3) -> pd.DataFrame:
    wavelengths = np.arange(300.0, 1000.0)
    values = np.linspace(0.5, 1.5, (n_wells + 1) * len(wavelengths)).reshape(n_wells + 1, -1)
    return pd.DataFrame(
        values, index=[f"A{i + 1}" for i in range(n_wells + 1)], columns=wavelengths
    )


def test_detector_step_formula():
    nirvana = _synthetic_nirvana()
    row = nirvana.iloc[1]
    expected = (row[1000.0] - row[1001.0]) - (
        (row[999.0] - row[1000.0]) + (row[1001.0] - row[1002.0])
    ) / 2
    assert plates.detector_step(nirvana, n_wells=3)[1] == pytest.approx(expected, abs=1e-15)


def test_stitch_and_baseline_window_step_and_zero_minimum():
    nirvana, plate = _synthetic_nirvana(), _synthetic_plate()
    step = [0.5, -0.25, 0.0]
    spectra = plates.stitch_and_baseline(nirvana, plate, step, last_wavelength_nm=1149.0, n_wells=3)
    assert list(spectra.index) == ["A1", "A2", "A3"]  # plate-reader names, by position (A7-22)
    assert spectra.columns[0] == 450.0 and spectra.columns[-1] == 1149.0
    assert np.allclose(spectra.min(axis=1), 0.0)
    raw = np.concatenate((nirvana.iloc[0, 100:651], nirvana.iloc[0, 651:800] + 0.5))
    assert np.allclose(spectra.iloc[0].to_numpy(), raw - raw.min(), atol=1e-14)


def test_merge_amounts_sorts_like_pandas13_when_amount_index_repeats():
    spectra = pd.DataFrame({450.0: [1.0, 2.0, 3.0]}, index=["A1", "C1", "A10"])
    amounts = pd.DataFrame(
        {
            "NaBH4": [10.0, 20.0, 30.0, np.nan, np.nan, np.nan],
            "NaBH4_2nd": [30.0, 0, 10, *[np.nan] * 3],
        },
        index=["A1", "C1", "A10", np.nan, np.nan, np.nan],
    )
    merged = plates.merge_amounts(amounts, spectra)
    assert list(merged.index) == ["A1", "A10", "C1"]
    assert merged.loc["A1", "tNaBH4"] == 40.0 and merged.loc["A1", "rNaBH4"] == 0.25
    unique = amounts.iloc[:3].copy()
    unique.loc["H12"] = [0.0, 0.0]
    assert list(plates.merge_amounts(unique, spectra).index) == ["A1", "C1", "A10"]


# ---------------------------------------------------------------- dataset regression tests


@pytest.fixture(scope="module")
def ht_1300(data_root):
    return plates.unlabeled_ht_run(data_root)


@pytest.mark.data
def test_detector_step_equals_notebook_printout(data_root, workflow_fixtures):
    nirvana = plates.read_nirvana(data_root / plates.UNLABELED_HT_DIR / "04012021_AuNR_nd.txt")
    with open(workflow_fixtures / "plates" / "raw_ht_detector_step_c019.json") as handle:
        printed = json.load(handle)["values"]
    assert plates.detector_step(nirvana) == printed


@pytest.mark.data
def test_unlabeled_run_bit_identical_to_v0(ht_1300, data_root, replay_digests, fingerprint):
    # v0 cells 0-23 replayed in the paper-era environment (pandas 1.3 default parser)
    assert fingerprint(ht_1300.to_numpy(float)) == replay_digests["raw_ht_1300_high/values"]
    assert list(ht_1300.index) == replay_digests["raw_ht_1300_high/index"]
    ht_1149 = plates.unlabeled_ht_run(data_root, last_wavelength_nm=1149.0)
    assert fingerprint(ht_1149.to_numpy(float)) == replay_digests["raw_ht_1149_high/values"]


@pytest.mark.data
@pytest.mark.parametrize(
    "file_name", ["Nirvana_data_processed_033021.csv", "Nirvana_data_processed_033021_amts.csv"]
)
def test_application1_inputs_are_the_1300_nm_version(ht_1300, data_root, read_csv_exact, file_name):
    # A7-21: the root CSVs (re-saved by a spreadsheet, 9 decimals) are the 450-1300 nm version
    header, names, stored = read_csv_exact(data_root / file_name)
    assert names == list(ht_1300.index)
    spectra_only = stored.shape[1] == 851  # the fit input has no reagent columns
    computed = (
        ht_1300[[c for c in ht_1300.columns if isinstance(c, float)]] if spectra_only else ht_1300
    )
    assert np.array_equal(np.round(computed.to_numpy(float), 9), stored)
    assert stored[names.index("A2"), header.index("450") - 1] == 0.430382


@pytest.mark.data
def test_stored_application1_fits_used_the_1300_nm_csv(data_root, read_csv_exact):
    _, names, stored = read_csv_exact(data_root / "Nirvana_data_processed_033021.csv")
    paths = sorted((data_root / "Nimbus_033021_fits").glob("*.joblib"))
    assert len(paths) == 44
    for path in paths:
        fit = legacy.load(path)
        row = stored[names.index(fit.name)]
        assert np.array_equal(np.asarray(fit.wavelengths), np.arange(450, 1301))
        assert np.array_equal(fit.inputted_spectrum, row - row.min()), path.name
        assert list(fit.smoothing_parameters) == [13, 3]
