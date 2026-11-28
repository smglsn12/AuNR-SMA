# /// script
# requires-python = ">=3.12"
# dependencies = ["gdown>=6"]
# ///
"""Download the AuNR-SMA dataset from Google Drive and verify it against the manifest.

The dataset lives in the authors' public Google Drive folder. This script mirrors
the whole folder into ``--output`` (default: ``data/`` at the repository root),
then checks every file listed in ``data_manifest.csv`` for presence, size and
SHA-256. Re-running the same command resumes an interrupted download (files that
already exist are skipped).

Usage::

    uv run scripts/download_data.py [--output DIR] [--skip-verify]

If you download somewhere other than ``data/``, point the package at it with the
``AUNR_SMA_DATA`` environment variable. See ``docs/data.md`` for the contents.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import gdown

DRIVE_FOLDER_ID = "10ib3a317GnvsV7skDOs4LRmjGoQxSwdk"
REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data_manifest.csv"


def download(output: Path) -> None:
    """Mirror the Google Drive dataset folder into ``output``.

    Parameters
    ----------
    output : pathlib.Path
        Destination directory; the Drive folder's contents land directly in it.

    Examples
    --------
    .. code-block:: python

        download(Path("data"))
    """
    output.mkdir(parents=True, exist_ok=True)
    # gdown >= 6 lists folders of any size (gdown 5 stopped at 50 files per folder);
    # resume=True skips finished files and continues partial ones on a re-run. The
    # output path must not end with a separator, or gdown nests a "<folder name>/" level.
    gdown.download_folder(id=DRIVE_FOLDER_ID, output=str(output), resume=True)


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


def verify(data_dir: Path, manifest: Path) -> list[str]:
    """Check every manifest entry for presence, size and SHA-256.

    Parameters
    ----------
    data_dir : pathlib.Path
        Dataset root the manifest paths are relative to.
    manifest : pathlib.Path
        CSV with columns ``path``, ``size_bytes`` and ``sha256``.

    Returns
    -------
    list of str
        One message per problem; empty when everything matches.

    Examples
    --------
    .. code-block:: python

        problems = verify(Path("data"), Path("data_manifest.csv"))
    """
    with manifest.open(newline="", encoding="utf-8") as handle:
        entries = list(csv.DictReader(handle))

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


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit status: 0 on success, 1 if verification fails.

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
        "--skip-verify",
        action="store_true",
        help="do not check the files against data_manifest.csv",
    )
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()

    download(output)

    if args.skip_verify:
        print(f"Downloaded to {output} (verification skipped).")
    else:
        if not MANIFEST.is_file():
            print(f"Cannot verify: manifest not found at {MANIFEST}. Use --skip-verify.")
            return 1
        problems = verify(output, MANIFEST)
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

    if output != (REPO_ROOT / "data").resolve():
        print(f"Set AUNR_SMA_DATA={output} so that aunr_sma finds the dataset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
