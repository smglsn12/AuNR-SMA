import json

import numpy as np
import pytest

from aunr_sma import legacy
from aunr_sma.workflows import plates


@pytest.fixture(scope="module")
def ht_1300(data_root):
    return plates.unlabeled_ht_run(data_root)


def test_detector_step_equals_notebook_printout(data_root, workflow_fixtures):
    nirvana = plates.read_nirvana(data_root / plates.UNLABELED_HT_DIR / "04012021_AuNR_nd.txt")
    with open(workflow_fixtures / "plates" / "raw_ht_detector_step_c019.json") as handle:
        printed = json.load(handle)["values"]
    assert plates.detector_step(nirvana) == printed


def test_unlabeled_run_bit_identical_to_v0(ht_1300, data_root, replay_digests, fingerprint):
    # v0 cells 0-23 replayed in the paper-era environment (pandas 1.3 default parser)
    assert fingerprint(ht_1300.to_numpy(float)) == replay_digests["raw_ht_1300_high/values"]
    assert list(ht_1300.index) == replay_digests["raw_ht_1300_high/index"]
    ht_1149 = plates.unlabeled_ht_run(data_root, last_wavelength_nm=1149.0)
    assert fingerprint(ht_1149.to_numpy(float)) == replay_digests["raw_ht_1149_high/values"]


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
