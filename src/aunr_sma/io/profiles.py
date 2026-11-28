"""Load the simulated single-particle absorption profiles.

The paper's fits use one profile set, ``AuNR_Profiles_1_23_21.joblib``: a
float64 array of shape ``(46, 491, 1299)`` holding the absorption spectrum of
every gold nanorod with diameter 5-50 nm and length 10-500 nm (1 nm steps) on
the 401-1699 nm wavelength grid. v0 loaded three more profile files on every
construction (A1-17); they are only used by fit variants the paper never ran.
One of them, the sphere (AuNS) profiles ``sphere_profiles_091321.joblib``, is
loaded on request by :func:`load_sphere_profiles` for the SI Figure S7 rebuild.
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

#: Sphere (AuNS) profile file, used only by the SI Figure S7 rebuild.
SPHERE_PROFILES_FILENAME: str = "sphere_profiles_091321.joblib"

#: Expected sphere shape: (aspect ratios 1.0..1.6, diameters 10..100, wavelengths 401..1699 nm).
SPHERE_PROFILES_SHAPE: tuple[int, int, int] = (7, 91, 1299)

#: Diameter grid of the sphere profiles, 10..100 nm (v0 ``self.sphere_dias``). The
#: "diameter" is the particle's **long** axis (the short axis is diameter / AR): at equal
#: diameter the integrated absorption falls with aspect ratio (KI-098).
SPHERE_DIAMETERS: np.ndarray = np.arange(10, 101, 1)

#: Aspect-ratio grid of the sphere profiles, built as v0 built it (``self.sphere_matrix_ars``):
#: float rounding makes ``np.arange(1, 1.6, 0.1)`` end at 1.6, so it has 7 values (A2-13).
SPHERE_ASPECT_RATIOS: np.ndarray = np.arange(1, 1.6, 0.1)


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
def _load_cached(path: Path, shape: tuple[int, int, int] = PROFILES_SHAPE) -> np.ndarray:
    logger.info("loading single-particle profiles from %s", path)
    # The profile files are the project's own data (a plain float64 array pickle).
    profiles = joblib.load(path)
    if not isinstance(profiles, np.ndarray) or profiles.shape != shape:
        raise ValueError(
            f"{path} does not hold a {shape} array "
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


def sphere_profiles_path(root: str | os.PathLike[str] | None = None) -> Path:
    """Return the path of the sphere (AuNS) profile file.

    Parameters
    ----------
    root : str or os.PathLike, optional
        Dataset root; defaults to :func:`aunr_sma.config.data_dir`.

    Returns
    -------
    pathlib.Path
        ``<root>/Au NR Profiles (for size prediction model)/sphere_profiles_091321.joblib``.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.profiles import sphere_profiles_path

        print(sphere_profiles_path())
    """
    return data_dir(root) / PROFILES_DIRNAME / SPHERE_PROFILES_FILENAME


def load_sphere_profiles(path: str | os.PathLike[str] | None = None) -> np.ndarray:
    """Load the sphere (AuNS) single-particle profiles (once per process).

    v0: ``Absorption_decon.__init__`` L130 (``self.sphere_profiles``). Only the SI
    Figure S7 rebuild uses them (:func:`aunr_sma.analysis.si_extra.si_s7_cases`).

    Parameters
    ----------
    path : str or os.PathLike, optional
        Profile file to load. Defaults to :func:`sphere_profiles_path`.

    Returns
    -------
    numpy.ndarray
        Read-only float64 array of shape ``(7, 91, 1299)``: aspect ratios
        :data:`SPHERE_ASPECT_RATIOS` x diameters (long axis) :data:`SPHERE_DIAMETERS` x
        the 401-1699 nm grid. Over 401-1300 nm, 124 of the 637 cells are not usable
        (KI-098): 82 hold zeros (68 of them at AR 1.5-1.6) and 42 negative absorption
        (long axes of 10-21 nm); :func:`aunr_sma.analysis.si_extra.valid_sphere_cells`
        marks the valid ones.

    Raises
    ------
    ValueError
        If the file does not hold a float64 array of the expected shape.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.io.profiles import load_sphere_profiles

        spheres = load_sphere_profiles()
        print(spheres.shape)  # (7, 91, 1299)
    """
    resolved = Path(path) if path is not None else sphere_profiles_path()
    return _load_cached(resolved.expanduser().resolve(), SPHERE_PROFILES_SHAPE)
