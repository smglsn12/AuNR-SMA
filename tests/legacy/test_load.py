import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from aunr_sma import legacy
from aunr_sma.results import DeconvolutionOutput

VALIDATION_FITS = Path("040424_validation") / "790 nm on with true vals"


def test_unknown_v0_class_is_rejected(tmp_path: Path) -> None:
    # Minimal pickle stream: GLOBAL AuNR_Automated_Analysis.TEM_sizes, then STOP.
    path = tmp_path / "fake.pkl"
    path.write_bytes(b"cAuNR_Automated_Analysis\nTEM_sizes\n.")
    with pytest.raises(pickle.UnpicklingError, match="no v1 equivalent"):
        legacy.load(path)


def test_plain_joblib_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "plain.joblib"
    joblib.dump({"a": np.arange(3.0)}, path)
    assert np.array_equal(legacy.load(path)["a"], np.arange(3.0))


@pytest.mark.data
def test_stored_fit_result_loads_as_v1_class(data_root: Path) -> None:
    path = sorted((data_root / VALIDATION_FITS).glob("*.joblib"))[0]
    result = legacy.load(path)
    assert isinstance(result, DeconvolutionOutput)
    assert result.fit_results and isinstance(result.inputted_spectrum, np.ndarray)


@pytest.mark.data
def test_pandas13_dataframe_loads(data_root: Path) -> None:
    frame = legacy.load(data_root / "Application_2_data" / "Spectra_amts_predicted_sizes.joblib")
    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (95, 867)
