"""Project-wide constants and data-directory resolution.

The two edge-cutoff numbers are intentional and work together: a spectrum is
only analysed when its longitudinal plasmon peak lies redder than
:data:`PEAK_THRESHOLD_NM`, and the fitted part of the spectrum is truncated at
:data:`TRUNCATION_NM`, which guarantees at least 5 nm of data on the blue side
of the peak. Results folders named ``"790 nm on"`` refer to this truncation.
"""

import os
from pathlib import Path

#: Minimum longitudinal-peak wavelength (nm) for a spectrum to be analysed (paper: "795 nm cutoff").
PEAK_THRESHOLD_NM: float = 795.0

#: Blue edge (nm) of the fitted window for the variable-cutoff procedure ("790 nm on").
TRUNCATION_NM: float = 790.0

#: Blue edge (nm) of the fitted window for the constrained procedure used when the
#: spectrum is measured out to the baseline on the red edge.
CONSTRAINED_BLUE_EDGE_NM: float = 650.0

#: Environment variable that points to the project dataset.
DATA_ENV_VAR: str = "AUNR_SMA_DATA"


def data_dir(path: str | os.PathLike[str] | None = None) -> Path:
    """Return the root directory of the AuNR-SMA dataset.

    The directory is resolved in this order: the ``path`` argument, the
    ``AUNR_SMA_DATA`` environment variable, ``./data`` relative to the current
    working directory, then the ``data`` folder of the enclosing repository
    checkout (the nearest parent directory holding ``data_manifest.csv``), so
    that notebooks run from ``notebooks/`` find it without any set-up.

    Parameters
    ----------
    path : str or os.PathLike, optional
        Explicit dataset location. Takes precedence over everything else.

    Returns
    -------
    pathlib.Path
        Absolute path to the dataset root.

    Raises
    ------
    FileNotFoundError
        If the resolved directory does not exist.

    Examples
    --------
    .. code-block:: python

        from aunr_sma.config import data_dir

        profiles = data_dir() / "Au NR Profiles (for size prediction model)"
    """
    explicit = path or os.environ.get(DATA_ENV_VAR)
    if explicit:
        candidate = Path(explicit)
    else:
        candidate = Path.cwd() / "data"
        if not candidate.is_dir():
            # Jupyter starts kernels in the notebook's folder; fall back to the checkout root.
            checkout = next(
                (d for d in Path.cwd().parents if (d / "data_manifest.csv").is_file()), None
            )
            if checkout is not None:
                candidate = checkout / "data"
    candidate = candidate.expanduser().resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(
            f"AuNR-SMA dataset not found at {candidate}. Download it with "
            f"`uv run scripts/download_data.py` or set {DATA_ENV_VAR}."
        )
    return candidate
