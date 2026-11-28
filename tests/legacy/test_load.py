import functools
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pandas.core.internals.blocks import Block, new_block
from pandas.core.internals.managers import BlockManager

from aunr_sma import legacy
from aunr_sma.results import DeconvolutionOutput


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


def test_v0_deconvolution_output_loads_as_v1_class(tmp_path: Path) -> None:
    # Minimal v0 result: GLOBAL AuNR_Automated_Analysis.Deconvolution_Output, EMPTY_TUPLE +
    # NEWOBJ (cls.__new__(cls)), then BUILD with the state {"name": "A1"}, then STOP.
    path = tmp_path / "v0_result.pkl"
    path.write_bytes(
        b"cAuNR_Automated_Analysis\nDeconvolution_Output\n)\x81"
        b"}X\x04\x00\x00\x00nameX\x02\x00\x00\x00A1sb."
    )
    result = legacy.load(path)
    assert isinstance(result, DeconvolutionOutput)
    assert result.name == "A1"


class _Pandas13Pickler(pickle.Pickler):
    """Pickle DataFrame internals the way pandas 1.3 did.

    pandas 1.3 stored each block as ``partial(new_block, ndim=2)(values, placement)``
    with ``placement`` a plain array, which pandas >= 2 rejects.
    """

    def reducer_override(self, obj: object) -> object:
        if isinstance(obj, BlockManager):
            return BlockManager, (tuple(obj.blocks), list(obj.axes))
        if isinstance(obj, Block):
            return functools.partial(new_block, ndim=obj.ndim), (obj.values, obj.mgr_locs.as_array)
        return NotImplemented


def test_pandas13_style_dataframe_loads(tmp_path: Path) -> None:
    # Float columns 0 and 2 share one block, so its placement is a non-contiguous array.
    frame = pd.DataFrame({"a": [1.0, 2.0], "n": [1, 2], "b": [3.0, 4.0]})
    path = tmp_path / "pandas13.pkl"
    with open(path, "wb") as handle:
        _Pandas13Pickler(handle, protocol=3).dump(frame)
    pd.testing.assert_frame_equal(legacy.load(path), frame)
