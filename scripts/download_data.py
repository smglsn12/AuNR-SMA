# /// script
# requires-python = ">=3.12"
# dependencies = ["gdown>=6"]
# ///
"""Download the AuNR-SMA dataset from Google Drive and verify it against the manifest.

The dataset lives in our public Google Drive folder. This script mirrors
the whole folder into ``--output`` (default: ``data/`` at the repository root),
then checks every file listed in ``data_manifest.csv`` for presence, size and
SHA-256. Re-running the same command resumes an interrupted download (files that
already exist are skipped); if every listed file is already present with the right
size, Google Drive is not contacted at all. Finally it unpacks the Fig 4j
edge-cutoff aggregates, ``Edge_cutoff_data/edge_cutoff_data.zip`` (6.2 GB
extracted), into ``Edge_cutoff_data/edge_cutoff_data/``, where ``aunr_sma`` looks
for them. The script never prompts, so it can run unattended (e.g. in CI).

``--files LIST`` downloads and verifies only the files named in ``LIST`` (one path
per line, relative to the dataset root). The "Verify v1 reproduction" workflow uses
it with ``verification/required_data.txt``, the files the reproduction checks read.

Usage::

    uv run scripts/download_data.py [--output DIR] [--files LIST] [--skip-verify]
                                    [--no-extract] [--force-download]

If you download somewhere other than ``data/``, point the package at it with the
``AUNR_SMA_DATA`` environment variable. See ``docs/data.md`` for the contents.
"""

import argparse
import csv
import hashlib
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import gdown
from gdown.exceptions import DownloadError

DRIVE_FOLDER_ID = "10ib3a317GnvsV7skDOs4LRmjGoQxSwdk"
#: Pauses (s) before the second and third download attempt when Google Drive refuses files.
RETRY_PAUSES_S = (60, 120)
REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data_manifest.csv"
EDGE_CUTOFF_ZIP = Path("Edge_cutoff_data") / "edge_cutoff_data.zip"
#: Where ``aunr_sma.analysis.figure_data.fig4j_edge_cutoff`` reads the aggregates by default.
EDGE_CUTOFF_DIR = Path("Edge_cutoff_data") / "edge_cutoff_data"


def download(output: Path) -> None:
    """Mirror the Google Drive dataset folder into ``output``.

    Google Drive sometimes refuses single files of a large folder. gdown then
    downloads the rest and raises ``DownloadError`` listing the refused files; the
    folder is fetched again after a pause (:data:`RETRY_PAUSES_S`), skipping the
    finished files, up to three attempts in all.

    Parameters
    ----------
    output : pathlib.Path
        Destination directory; the Drive folder's contents land directly in it.

    Raises
    ------
    gdown.exceptions.DownloadError
        If files are still missing after the last attempt.

    Examples
    --------
    .. code-block:: python

        download(Path("data"))
    """
    output.mkdir(parents=True, exist_ok=True)
    attempts = len(RETRY_PAUSES_S) + 1
    for attempt in range(1, attempts + 1):
        try:
            # gdown >= 6 lists folders of any size (gdown 5 stopped at 50 files per folder);
            # resume=True skips finished files and continues partial ones on a re-run. The
            # output path must not end with a separator, or gdown nests a "<folder name>/" level.
            gdown.download_folder(id=DRIVE_FOLDER_ID, output=str(output), resume=True)
            return
        except DownloadError as error:
            print(f"Download attempt {attempt} of {attempts} failed: {error}")
            if attempt == attempts:
                raise
            pause = RETRY_PAUSES_S[attempt - 1]
            print(f"Retrying in {pause} s; files already downloaded are skipped.")
            time.sleep(pause)


def download_files(output: Path, paths: list[str]) -> None:
    """Download only the listed files of the Google Drive folder into ``output``.

    The folder is listed first (file IDs only, no download), then each file is fetched
    on its own. Files that Google Drive refuses are fetched again after a pause
    (:data:`RETRY_PAUSES_S`), up to three attempts in all.

    Parameters
    ----------
    output : pathlib.Path
        Dataset root; each file lands at ``output / path``.
    paths : list of str
        Paths relative to the dataset root, as in ``data_manifest.csv``.

    Raises
    ------
    gdown.exceptions.DownloadError
        If a path is not in the Drive folder, or files are still missing after the
        last attempt.

    Examples
    --------
    .. code-block:: python

        download_files(Path("data"), ["Long Rod.csv"])
    """
    output.mkdir(parents=True, exist_ok=True)
    listing = gdown.download_folder(
        id=DRIVE_FOLDER_ID, output=str(output), skip_download=True, quiet=True
    )
    ids = {item.path: item.id for item in listing}
    unknown = [path for path in paths if path not in ids]
    if unknown:
        raise DownloadError("Not in the Google Drive folder: " + ", ".join(unknown))
    print(f"Downloading {len(paths)} file(s) from the Google Drive folder ...")
    todo = list(paths)
    attempts = len(RETRY_PAUSES_S) + 1
    for attempt in range(1, attempts + 1):
        failed = []
        for path in todo:
            target = output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                # retries= covers dropped connections; a refused file raises at once.
                gdown.download(id=ids[path], output=str(target), quiet=True, resume=True, retries=2)
            except DownloadError as error:
                print(f"  failed: {path} ({error})")
                failed.append(path)
        if not failed:
            return
        print(f"Download attempt {attempt} of {attempts}: {len(failed)} file(s) failed.")
        if attempt == attempts:
            raise DownloadError("Failed to download: " + ", ".join(failed))
        pause = RETRY_PAUSES_S[attempt - 1]
        print(f"Retrying them in {pause} s.")
        time.sleep(pause)
        todo = failed


def read_file_list(path: Path) -> list[str]:
    """Read a list of dataset paths: one per line; blank lines and ``#`` comments ignored.

    Parameters
    ----------
    path : pathlib.Path
        Text file such as ``verification/required_data.txt``.

    Returns
    -------
    list of str
        Paths relative to the dataset root.

    Examples
    --------
    .. code-block:: python

        paths = read_file_list(Path("verification/required_data.txt"))
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line.strip() and not line.startswith("#")]


def read_manifest(manifest: Path) -> list[dict[str, str]]:
    """Read the manifest rows (``path``, ``size_bytes``, ``sha256``).

    Parameters
    ----------
    manifest : pathlib.Path
        CSV written by ``scripts/make_data_manifest.py``.

    Returns
    -------
    list of dict
        One row per dataset file.

    Examples
    --------
    .. code-block:: python

        entries = read_manifest(Path("data_manifest.csv"))
    """
    with manifest.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def select_entries(manifest: Path, paths: list[str] | None = None) -> list[dict[str, str]]:
    """Return the manifest rows, or only those of ``paths``.

    Parameters
    ----------
    manifest : pathlib.Path
        CSV with columns ``path``, ``size_bytes`` and ``sha256``.
    paths : list of str, optional
        Paths to keep (see :func:`read_file_list`); every row when omitted.

    Returns
    -------
    list of dict
        The selected rows.

    Raises
    ------
    ValueError
        If a path is not in the manifest.

    Examples
    --------
    .. code-block:: python

        entries = select_entries(Path("data_manifest.csv"), ["Long Rod.csv"])
    """
    entries = read_manifest(manifest)
    if paths is None:
        return entries
    by_path = {entry["path"]: entry for entry in entries}
    unknown = [path for path in paths if path not in by_path]
    if unknown:
        raise ValueError(f"not in {manifest.name}: " + ", ".join(unknown))
    return [by_path[path] for path in paths]


def missing_files(data_dir: Path, manifest: Path, paths: list[str] | None = None) -> list[str]:
    """List the manifest files that are absent or have the wrong size (no hashing).

    Parameters
    ----------
    data_dir : pathlib.Path
        Dataset root the manifest paths are relative to.
    manifest : pathlib.Path
        CSV with columns ``path``, ``size_bytes`` and ``sha256``.
    paths : list of str, optional
        Check only these manifest paths.

    Returns
    -------
    list of str
        Paths that still need to be downloaded; empty if nothing does.

    Examples
    --------
    .. code-block:: python

        if missing_files(Path("data"), Path("data_manifest.csv")):
            download(Path("data"))
    """
    missing = []
    for entry in select_entries(manifest, paths):
        path = data_dir / entry["path"]
        if not path.is_file() or path.stat().st_size != int(entry["size_bytes"]):
            missing.append(entry["path"])
    return missing


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, read in chunks.

    Parameters
    ----------
    path : pathlib.Path
        File to hash.

    Returns
    -------
    str
        Lower-case hexadecimal digest.

    Examples
    --------
    .. code-block:: python

        digest = sha256_file(Path("data/Long Rod.csv"))
    """
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(data_dir: Path, manifest: Path, paths: list[str] | None = None) -> list[str]:
    """Check every manifest entry for presence, size and SHA-256.

    Parameters
    ----------
    data_dir : pathlib.Path
        Dataset root the manifest paths are relative to.
    manifest : pathlib.Path
        CSV with columns ``path``, ``size_bytes`` and ``sha256``.
    paths : list of str, optional
        Check only these manifest paths.

    Returns
    -------
    list of str
        One message per problem; empty when everything matches.

    Examples
    --------
    .. code-block:: python

        problems = verify(Path("data"), Path("data_manifest.csv"))
    """
    entries = select_entries(manifest, paths)
    problems = []
    for entry in entries:
        path = data_dir / entry["path"]
        expected_size = int(entry["size_bytes"])
        if not path.is_file():
            problems.append(f"missing: {entry['path']}")
            continue
        # Compare sizes first: it is free and catches truncated downloads before hashing.
        size = path.stat().st_size
        if size != expected_size:
            problems.append(
                f"size mismatch: {entry['path']} (expected {expected_size} bytes, found {size})"
            )
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"checksum mismatch: {entry['path']}")

    print(f"Checked {len(entries)} files listed in {manifest.name}: {len(problems)} problem(s).")
    return problems


def extract_edge_cutoff(data_dir: Path) -> bool:
    """Unpack the edge-cutoff aggregates next to their archive, skipping finished files.

    The archive uses Deflate64, which Python's ``zipfile`` cannot decompress, so a
    system tool does the work: ``unzip`` (Info-ZIP), else 7-Zip.
    ``zipfile`` still reads the archive's file list, which decides what to skip: a
    member is extracted only if no file of the same name and size exists yet.

    Parameters
    ----------
    data_dir : pathlib.Path
        Dataset root holding ``Edge_cutoff_data/edge_cutoff_data.zip``.

    Returns
    -------
    bool
        True if every member is in place afterwards (or there is no archive to
        extract); False if extraction failed or no tool could read the archive.

    Examples
    --------
    .. code-block:: python

        extract_edge_cutoff(Path("data"))
    """
    archive = data_dir / EDGE_CUTOFF_ZIP
    target = data_dir / EDGE_CUTOFF_DIR
    if not archive.is_file():
        # Only an unverified (--skip-verify) or partial download lacks the archive: the
        # manifest lists it. Nothing to extract is not an extraction failure.
        print(f"No edge-cutoff archive at {archive}; nothing to extract.")
        return True
    with zipfile.ZipFile(archive) as handle:
        members = [info for info in handle.infolist() if not info.is_dir()]
    # A size mismatch means an interrupted extraction: that member is extracted again.
    todo = [
        info.filename
        for info in members
        if not (target / info.filename).is_file()
        or (target / info.filename).stat().st_size != info.file_size
    ]
    if not todo:
        print(f"Edge-cutoff aggregates already extracted in {target}.")
        return True

    target.mkdir(parents=True, exist_ok=True)
    # First available tool wins; each command overwrites only the members listed in `todo`.
    # (bsdtar is no option: libarchive 3.7 rejects Deflate64 as an unsupported method.)
    tools = [
        (("unzip",), lambda exe: [exe, "-o", "-q", str(archive), *todo, "-d", str(target)]),
        (("7z", "7zz", "7za"), lambda exe: [exe, "x", "-y", f"-o{target}", str(archive), *todo]),
    ]
    for names, command in tools:
        exe = next((found for name in names if (found := shutil.which(name))), None)
        if exe is None:
            continue
        print(f"Extracting {len(todo)} file(s) from {archive.name} into {target} with {exe} ...")
        result = subprocess.run(command(exe), check=False)
        if result.returncode == 0:
            print("Edge-cutoff aggregates extracted.")
            return True
        print(f"{exe} failed with exit status {result.returncode}.")
        return False

    print(
        "Cannot extract the edge-cutoff aggregates (needed only for Fig 4j): neither unzip nor "
        "7-Zip was found, and Python's zipfile cannot read the archive's Deflate64 compression. "
        f'Install one and run:\n  unzip -o "{archive}" -d "{target}"\n'
        "or skip this step with --no-extract."
    )
    return False


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit status: 0 on success, 1 if verification or extraction fails.

    Examples
    --------
    .. code-block:: python

        main(["--output", "data"])
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data",
        help="directory to download into (default: data/ at the repository root)",
    )
    parser.add_argument(
        "--files",
        type=Path,
        help="download and verify only the dataset files listed in this file (one path per "
        "line), e.g. verification/required_data.txt",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="do not check the files against data_manifest.csv",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="contact Google Drive even if every manifest file is already present",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="do not unpack the Fig 4j edge-cutoff aggregates (6.2 GB) from their zip archive",
    )
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()

    # A complete copy (e.g. a restored CI cache) needs no network: sizes are checked here,
    # checksums below.
    paths = read_file_list(args.files) if args.files else None
    if paths is not None:
        # Only the listed files: skip those already in place unless a fresh copy is wanted.
        todo = paths if args.force_download else missing_files(output, MANIFEST, paths)
        if todo:
            download_files(output, todo)
        else:
            print("listed files already present; skipping download")
    elif not args.force_download and MANIFEST.is_file() and not missing_files(output, MANIFEST):
        print("dataset already complete; skipping download")
    else:
        download(output)

    if args.skip_verify:
        print(f"Dataset in {output} (verification skipped).")
    else:
        if not MANIFEST.is_file():
            print(f"Cannot verify: manifest not found at {MANIFEST}. Use --skip-verify.")
            return 1
        problems = verify(output, MANIFEST, paths)
        for problem in problems:
            print(f"  {problem}")
        if problems:
            # A re-run skips files that already exist, so mismatched ones must go first.
            print(
                "Verification FAILED. Delete any mismatched files listed above, then re-run "
                "this command to fetch the missing ones."
            )
            return 1
        print(f"All files verified in {output}.")

    if not args.no_extract and not extract_edge_cutoff(output):
        return 1

    if output != (REPO_ROOT / "data").resolve():
        print(f"Set AUNR_SMA_DATA={output} so that aunr_sma finds the dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
