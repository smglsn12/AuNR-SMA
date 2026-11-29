from pathlib import Path

import numpy as np
import pandas as pd

from aunr_sma import legacy
from aunr_sma.results import DeconvolutionOutput

VALIDATION_FITS = Path("040424_validation") / "790 nm on with true vals"


def test_stored_fit_result_loads_as_v1_class(data_root: Path) -> None:
    path = sorted((data_root / VALIDATION_FITS).glob("*.joblib"))[0]
    result = legacy.load(path)
    assert isinstance(result, DeconvolutionOutput)
    assert result.fit_results and isinstance(result.inputted_spectrum, np.ndarray)


def test_pandas13_dataframe_loads(data_root: Path) -> None:
    frame = legacy.load(data_root / "Application_2_data" / "Spectra_amts_predicted_sizes.joblib")
    assert isinstance(frame, pd.DataFrame)
    assert frame.shape == (95, 867)
