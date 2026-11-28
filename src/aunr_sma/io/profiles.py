"""Load the simulated single-particle absorption profiles.

The paper's fits use one profile set, ``AuNR_Profiles_1_23_21.joblib``: a
float64 array of shape ``(46, 491, 1299)`` holding the absorption spectrum of
every gold nanorod with diameter 5-50 nm and length 10-500 nm (1 nm steps) on
the 401-1699 nm wavelength grid. v0 loaded three more profile files on every
construction (A1-17); they are only used by fit variants the paper never ran,
so they are not loaded here.
"""

import functools
import logging
import os
from pathlib import Path

import joblib
import numpy as np

from aunr_sma.config import data_dir

logger = logging.getLogger(__name__)

#: Dataset folder that holds the profile files.
PROFILES_DIRNAME: str = "Au NR Profiles (for size prediction model)"

#: The profile file used by the paper path.
PROFILES_FILENAME: str = "AuNR_Profiles_1_23_21.joblib"

#: Expected shape: (diameters 5..50, lengths 10..500, wavelengths 401..1699 nm).
PROFILES_SHAPE: tuple[int, int, int] = (46, 491, 1299)


def profiles_path(root: str | os.PathLike[str] | None = None) -> Path:
    """Return the path of the paper's profile file.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root; defaults to :func:`aunr_sma.config.data_dir`.

    Returns
    -------
    pathlib.Path
        ``<root>/Au NR Profiles (for size prediction model)/AuNR_Profiles_1_23_21.joblib``.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.profiles import profiles_path

        print(profiles_path())
    """
    return data_dir(root) / PROFILES_DIRNAME / PROFILES_FILENAME


@functools.cache
def _load_cached(path: Path) -> np.ndarray:
    logger.info("loading single-particle profiles from %s", path)
    # The profile files are the project's own data (a plain float64 array pickle).
    profiles = joblib.load(path)
    if not isinstance(profiles, np.ndarray) or profiles.shape != PROFILES_SHAPE:
        raise ValueError(
            f"{path} does not hold a {PROFILES_SHAPE} array "
            f"(got {type(profiles).__name__} {getattr(profiles, 'shape', None)})"
        )
    if profiles.dtype != np.float64:
        raise ValueError(f"{path} holds {profiles.dtype} profiles; float64 expected")
    # Shared between all fits in the process, so guard it against accidental writes.
    profiles.flags.writeable = False
    return profiles


def load_profiles(path: str | os.PathLike[str] | None = None) -> np.ndarray:
    """Load the single-particle profiles (once per process).

    v0: ``Absorption_decon.__init__`` L126 (``self.profiles``).

    Parameters
    ----------
    path : str or os.PathLike, optional
        Profile file to load. Defaults to :func:`profiles_path`.

    Returns
    -------
    numpy.ndarray
        Read-only float64 array of shape ``(46, 491, 1299)``.

    Raises
    ------
    ValueError
        If the file does not hold a float64 array of the expected shape.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.profiles import load_profiles

        profiles = load_profiles()
        print(profiles.shape)  # (46, 491, 1299)
    """
    resolved = Path(path) if path is not None else profiles_path()
    return _load_cached(resolved.expanduser().resolve())
