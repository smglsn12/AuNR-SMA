"""Load result files written by the v0 manuscript code.

The paper's stored results are joblib pickles of v0 objects. On the modern
stack they fail to load for three reasons, which :func:`load` works around:

1. They reference v0 module names (``AuNR_Automated_Analysis``,
   ``Input_Object_Creation``) that no longer exist; these are mapped onto
   v1 classes.
2. DataFrames pickled by pandas 1.3 store block placements as plain arrays,
   which pandas >= 2 rejects; they are wrapped on the fly.
3. joblib stores numpy arrays outside the pickle stream, so joblib's own
   unpickler must be used rather than :mod:`pickle`.

Unpickling can execute arbitrary code. Only load files you trust, such as the
dataset published with the paper.
"""

from __future__ import annotations

import inspect
import os
import pickle
from typing import Any

import joblib.numpy_pickle as jnp
import pandas.core.internals.blocks as pd_blocks
from pandas._libs.internals import BlockPlacement

from aunr_sma.results import DeconvolutionOutput


class LegacyTestSpectraFit:
    """Attribute container for v0 ``Input_Object_Creation.test_spectra_fit`` objects.

    v0 saved whole validation sets (e.g. ``790_nm_on.joblib``) as instances of
    this class. Unpickling restores their attributes unchanged; the analysis
    code in :mod:`aunr_sma.analysis` reads them.

    Examples
    --------
    .. code-block:: python

        from aunr_sma import legacy

        validation_set = legacy.load("data/790_nm_on.joblib")
        print(type(validation_set).__name__, sorted(vars(validation_set)))
    """


# v0 (module, class) -> v1 replacement.
_CLASS_MAP: dict[tuple[str, str], type] = {
    ("AuNR_Automated_Analysis", "Deconvolution_Output"): DeconvolutionOutput,
    ("Input_Object_Creation", "test_spectra_fit"): LegacyTestSpectraFit,
}
_V0_MODULES = {module for module, _ in _CLASS_MAP}


def _new_block_compat(values: Any, placement: Any, ndim: int | None = None, **kwargs: Any) -> Any:
    """Rebuild a pandas block from a pandas-1.3 pickle on pandas >= 2."""
    # pandas 1.3 pickled the placement as an ndarray; pandas >= 2 needs a BlockPlacement.
    if not isinstance(placement, BlockPlacement):
        placement = BlockPlacement(placement)
    return pd_blocks.new_block(values, placement=placement, ndim=ndim, **kwargs)


class _LegacyUnpickler(jnp.NumpyUnpickler):
    """joblib unpickler that maps v0 classes and pandas-1.3 internals to v1."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _CLASS_MAP:
            return _CLASS_MAP[(module, name)]
        if module in _V0_MODULES:
            raise pickle.UnpicklingError(
                f"v0 class {module}.{name} has no v1 equivalent "
                "(it was not used by any paper result)."
            )
        if (module, name) == ("pandas.core.internals.blocks", "new_block"):
            return _new_block_compat
        return super().find_class(module, name)


# joblib >= 1.4 added a required ``ensure_native_byte_order`` argument.
_NEEDS_BYTE_ORDER = "ensure_native_byte_order" in inspect.signature(jnp.NumpyUnpickler).parameters


def load(path: str | os.PathLike[str]) -> Any:
    """Load a joblib file written by the v0 code (or any plain joblib file).

    Parameters
    ----------
    path : str or os.PathLike
        File to load, e.g. a per-spectrum result ``*.joblib`` from the dataset.

    Returns
    -------
    object
        The unpickled object. v0 ``Deconvolution_Output`` instances come back as
        :class:`aunr_sma.results.DeconvolutionOutput`, v0 ``test_spectra_fit``
        instances as :class:`LegacyTestSpectraFit`, and pandas-1.3 DataFrames as
        regular DataFrames.

    Raises
    ------
    pickle.UnpicklingError
        If the file references a v0 class that v1 does not provide.

    Examples
    --------
    .. code-block:: python

        from aunr_sma import legacy
        from aunr_sma.config import data_dir

        fit = legacy.load(next((data_dir() / "040424_validation").rglob("*.joblib")))
        print(fit.name, list(fit.fit_results))
    """
    filename = os.fspath(path)
    with open(filename, "rb") as handle:
        if _NEEDS_BYTE_ORDER:
            unpickler = _LegacyUnpickler(filename, handle, ensure_native_byte_order=True)
        else:  # pragma: no cover - older joblib
            unpickler = _LegacyUnpickler(filename, handle)
        return unpickler.load()
