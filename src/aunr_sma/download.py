"""Download the AuNR-SMA dataset, or the part of it a task needs, from Google Drive.

The dataset (1,745 files, 4.3 GB) is a public Google Drive folder. :func:`ensure`
downloads the files matching some patterns that are not present yet into their folders
under the dataset root, and checks each new file against the manifest (size and
SHA-256), so that a notebook or script can fetch only what it reads. Google Drive
sometimes refuses single files of a large folder; those are fetched again after a pause
(:data:`RETRY_PAUSES_S`). ``scripts/download_data.py`` mirrors the whole folder.

Examples
--------
.. code-block:: python

    from aunr_sma import download

    root = download.ensure(["All Spectra Corrected 11_23/Long Rod.csv"])
"""

from __future__ import annotations

import csv
import fnmatch
import functools
import hashlib
import os
import time
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

import gdown
from gdown.exceptions import DownloadError

from aunr_sma import config

__all__ = [
    "DRIVE_FOLDER_ID",
    "RETRY_PAUSES_S",
    "default_root",
    "download_files",
    "download_folder",
    "ensure",
    "manifest_path",
    "missing_files",
    "read_manifest",
    "select",
    "verify",
]

#: The public Google Drive folder that holds the dataset.
DRIVE_FOLDER_ID = "10ib3a317GnvsV7skDOs4LRmjGoQxSwdk"
#: Pauses (s) before the second and third download attempt when Google Drive refuses files.
RETRY_PAUSES_S = (60, 120)
_MANIFEST = "data_manifest.csv"


def manifest_path() -> Path:
    """Return the dataset manifest (path, size and SHA-256 of every file).

    An installed package carries a copy in ``aunr_sma/resources``; a repository checkout
    uses ``data_manifest.csv`` at its root, the copy ``scripts/make_data_manifest.py``
    writes.

    Returns
    -------
    pathlib.Path
        The manifest CSV.

    Raises
    ------
    FileNotFoundError
        If neither copy exists.

    Examples
    --------
    .. code-block:: python

        print(manifest_path().name)  # data_manifest.csv
    """
    packaged = resources.files("aunr_sma").joinpath("resources", _MANIFEST)
    if packaged.is_file():
        return Path(str(packaged))
    checkout = config._checkout_root()
    if checkout is not None:
        return checkout / _MANIFEST
    raise FileNotFoundError(f"{_MANIFEST} not found; reinstall aunr_sma")


def read_manifest(manifest: Path | None = None) -> dict[str, dict[str, str]]:
    """Read the manifest rows, keyed by path.

    Parameters
    ----------
    manifest : pathlib.Path, optional
        Manifest CSV (default: :func:`manifest_path`).

    Returns
    -------
    dict
        ``{path: {"path", "size_bytes", "sha256"}}`` in file order.

    Examples
    --------
    .. code-block:: python

        sizes = {path: int(row["size_bytes"]) for path, row in read_manifest().items()}
    """
    with (manifest or manifest_path()).open(newline="", encoding="utf-8") as handle:
        return {row["path"]: row for row in csv.DictReader(handle)}


def default_root() -> Path:
    """Return where the dataset lives or will be downloaded to.

    The same order as :func:`aunr_sma.config.data_dir`, without requiring the folder to
    exist: ``AUNR_SMA_DATA``, then ``./data`` if it exists, then the ``data`` folder of
    the repository checkout the package runs from, then ``./data``.

    Returns
    -------
    pathlib.Path
        Absolute path of the dataset root.

    Examples
    --------
    .. code-block:: python

        print(default_root())
    """
    explicit = os.environ.get(config.DATA_ENV_VAR)
    if explicit:
        return Path(explicit).expanduser().resolve()
    here = Path.cwd() / "data"
    checkout = config._checkout_root()
    if not here.is_dir() and checkout is not None:
        return checkout / "data"
    return here.resolve()


def select(patterns: Iterable[str], manifest: Path | None = None) -> list[str]:
    """List the dataset files matching shell-style patterns, in manifest order.

    Parameters
    ----------
    patterns : iterable of str
        Paths relative to the dataset root; ``*`` and ``?`` also match across folders
        (``"Nimbus_033021_fits/*"`` selects the whole folder).
    manifest : pathlib.Path, optional
        Manifest CSV (default: :func:`manifest_path`).

    Returns
    -------
    list of str
        Matching paths.

    Raises
    ------
    ValueError
        If a pattern matches no dataset file.

    Examples
    --------
    .. code-block:: python

        select(["All Spectra Corrected 11_23/Chang_2018_Figure_3_*.csv"])  # 5 paths
    """
    paths = list(read_manifest(manifest))
    selected: dict[str, None] = {}
    for pattern in patterns:
        matches = [path for path in paths if fnmatch.fnmatchcase(path, pattern)]
        if not matches:
            raise ValueError(f"no dataset file matches {pattern!r}")
        selected.update(dict.fromkeys(matches))
    return [path for path in paths if path in selected]


def missing_files(
    root: Path, paths: Iterable[str] | None = None, manifest: Path | None = None
) -> list[str]:
    """List the dataset files that are absent or have the wrong size (no hashing).

    Parameters
    ----------
    root : pathlib.Path
        Dataset root.
    paths : iterable of str, optional
        Files to check (default: every file of the manifest).
    manifest : pathlib.Path, optional
        Manifest CSV (default: :func:`manifest_path`).

    Returns
    -------
    list of str
        Paths that still need to be downloaded.

    Raises
    ------
    ValueError
        If a path is not in the manifest.

    Examples
    --------
    .. code-block:: python

        todo = missing_files(Path("data"), ["Long Rod.csv"])
    """
    rows = read_manifest(manifest)
    wanted = list(rows) if paths is None else list(paths)
    unknown = [path for path in wanted if path not in rows]
    if unknown:
        raise ValueError(f"not in {_MANIFEST}: " + ", ".join(unknown))
    return [
        path
        for path in wanted
        if not (root / path).is_file()
        or (root / path).stat().st_size != int(rows[path]["size_bytes"])
    ]


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(
    root: Path, paths: Iterable[str] | None = None, manifest: Path | None = None
) -> list[str]:
    """Check dataset files for presence, size and SHA-256.

    Parameters
    ----------
    root : pathlib.Path
        Dataset root.
    paths : iterable of str, optional
        Files to check (default: every file of the manifest).
    manifest : pathlib.Path, optional
        Manifest CSV (default: :func:`manifest_path`).

    Returns
    -------
    list of str
        One message per problem; empty when everything matches.

    Examples
    --------
    .. code-block:: python

        problems = verify(Path("data"))
    """
    rows = read_manifest(manifest)
    problems = []
    for path in rows if paths is None else paths:
        row, file = rows[path], root / path
        if not file.is_file():
            problems.append(f"missing: {path}")
        # Sizes first: free, and they catch truncated downloads before hashing.
        elif file.stat().st_size != int(row["size_bytes"]):
            problems.append(f"size mismatch: {path} (expected {row['size_bytes']} bytes)")
        elif _sha256(file) != row["sha256"]:
            problems.append(f"checksum mismatch: {path}")
    return problems


def download_folder(root: Path) -> None:
    """Mirror the whole Google Drive folder into ``root`` (4.3 GB).

    gdown downloads every file it can and raises ``DownloadError`` listing the ones
    Google Drive refused; the folder is fetched again after a pause
    (:data:`RETRY_PAUSES_S`), skipping finished files, up to three attempts in all.

    Parameters
    ----------
    root : pathlib.Path
        Destination; the folder's contents land directly in it.

    Raises
    ------
    gdown.exceptions.DownloadError
        If files are still missing after the last attempt.

    Examples
    --------
    .. code-block:: python

        download_folder(Path("data"))
    """
    root.mkdir(parents=True, exist_ok=True)
    attempts = len(RETRY_PAUSES_S) + 1
    for attempt in range(1, attempts + 1):
        try:
            # gdown >= 6 lists folders of any size; resume=True skips finished files. The
            # output path must not end with a separator, or gdown nests another folder level.
            gdown.download_folder(id=DRIVE_FOLDER_ID, output=str(root), resume=True)
            return
        except DownloadError as error:
            print(f"Download attempt {attempt} of {attempts} failed: {error}")
            if attempt == attempts:
                raise
            pause = RETRY_PAUSES_S[attempt - 1]
            print(f"Retrying in {pause} s; files already downloaded are skipped.")
            time.sleep(pause)


@functools.cache
def _drive_ids() -> dict[str, str]:
    """Map each dataset path to its Google Drive file ID (lists the folder once)."""
    listing = gdown.download_folder(
        id=DRIVE_FOLDER_ID, output="data", skip_download=True, quiet=True
    )
    return {item.path: item.id for item in listing}


def download_files(root: Path, paths: Iterable[str]) -> None:
    """Download single files of the Google Drive folder into their folders under ``root``.

    The folder is listed first (file IDs only, about a minute, once per session), then
    each file is fetched on its own into a temporary file next to its target. A file
    moves into place only once its size and SHA-256 match the manifest, so no
    unverified file ever lands under a dataset name (results are unpickled from the
    dataset). Files Google Drive refuses, or that arrive corrupted, are fetched again
    after a pause (:data:`RETRY_PAUSES_S`), up to three attempts in all.

    Parameters
    ----------
    root : pathlib.Path
        Dataset root; each file lands at ``root / path``.
    paths : iterable of str
        Paths relative to the dataset root, as in the manifest.

    Raises
    ------
    ValueError
        If a path is not in the manifest.
    gdown.exceptions.DownloadError
        If a path is not in the Drive folder, or files are still missing after the last
        attempt.

    Examples
    --------
    .. code-block:: python

        download_files(Path("data"), ["Long Rod.csv"])
    """
    root.mkdir(parents=True, exist_ok=True)
    todo = list(paths)
    rows = read_manifest()
    not_listed = [path for path in todo if path not in rows]
    if not_listed:
        raise ValueError(f"not in {_MANIFEST}: " + ", ".join(not_listed))
    ids = _drive_ids()
    unknown = [path for path in todo if path not in ids]
    if unknown:
        raise DownloadError("Not in the Google Drive folder: " + ", ".join(unknown))
    attempts = len(RETRY_PAUSES_S) + 1
    for attempt in range(1, attempts + 1):
        failed = []
        for path in todo:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f".{target.name}.download")
            try:
                # retries= covers dropped connections; a refused file raises at once.
                gdown.download(
                    id=ids[path], output=str(partial), quiet=True, resume=True, retries=2
                )
            except DownloadError as error:
                print(f"  failed: {path} ({error})")
                failed.append(path)
                continue
            if partial.stat().st_size != int(rows[path]["size_bytes"]) or (
                _sha256(partial) != rows[path]["sha256"]
            ):
                print(f"  failed: {path} (does not match the manifest)")
                partial.unlink()
                failed.append(path)
                continue
            partial.replace(target)  # atomic: the dataset name only ever holds a verified file
        if not failed:
            return
        print(f"Download attempt {attempt} of {attempts}: {len(failed)} file(s) failed.")
        if attempt == attempts:
            raise DownloadError("Failed to download: " + ", ".join(failed))
        pause = RETRY_PAUSES_S[attempt - 1]
        print(f"Retrying them in {pause} s.")
        time.sleep(pause)
        todo = failed


def ensure(patterns: Iterable[str], root: str | os.PathLike[str] | None = None) -> Path:
    """Make sure the dataset files matching ``patterns`` are present, downloading any missing.

    Missing files are downloaded (see :func:`download_files`), and every selected file,
    new or already present, is then checked against the manifest (size and SHA-256), so
    the files it returns are exactly the published ones. Folders are created as needed.

    Parameters
    ----------
    patterns : iterable of str
        Shell-style paths relative to the dataset root (see :func:`select`).
    root : str or os.PathLike, optional
        Dataset root (default: :func:`default_root`).

    Returns
    -------
    pathlib.Path
        The dataset root.

    Raises
    ------
    ValueError
        If a pattern matches no dataset file.
    RuntimeError
        If a file already present does not match the manifest (delete it and run again).

    Examples
    --------
    .. code-block:: python

        root = ensure(["Au NR Profiles (for size prediction model)/AuNR_Profiles_1_23_21.joblib"])
    """
    root = Path(root).expanduser().resolve() if root is not None else default_root()
    root.mkdir(parents=True, exist_ok=True)
    rows = read_manifest()
    paths = select(patterns)
    todo = missing_files(root, paths)
    if todo:
        size_mb = sum(int(rows[path]["size_bytes"]) for path in todo) / 1e6
        print(
            f"Downloading {len(todo)} of {len(paths)} file(s), {size_mb:,.0f} MB, from the "
            "AuNR-SMA Google Drive folder (only the first time) ..."
        )
        download_files(root, todo)
    # Files from earlier runs are checked as well: only verified files are handed on.
    problems = verify(root, paths)
    if problems:
        raise RuntimeError(
            "Dataset files do not match the manifest; delete them and run again:\n"
            + "\n".join(problems)
        )
    print(f"All {len(paths)} file(s) present and verified.")
    return root
