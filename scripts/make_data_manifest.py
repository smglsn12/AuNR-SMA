# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Write ``data_manifest.csv``: one row per dataset file with its size and SHA-256.

The manifest lets ``scripts/download_data.py`` check that a download is complete
and unaltered. Paths are relative to the dataset root, use ``/`` as separator and
are sorted. Hidden files and folders (names starting with ``.``) and gdown's partial
downloads (``*.part``) are skipped.

Usage::

    uv run scripts/make_data_manifest.py [DATA_DIR] [--output FILE]

``DATA_DIR`` defaults to ``data/`` and ``--output`` to ``data_manifest.csv``, both
at the repository root.
"""

import argparse
import csv
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("path", "size_bytes", "sha256")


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


def manifest_rows(data_dir: Path) -> list[tuple[str, int, str]]:
    """List every non-hidden file under ``data_dir`` as ``(path, size, sha256)``.

    Parameters
    ----------
    data_dir : pathlib.Path
        Dataset root.

    Returns
    -------
    list of tuple of (str, int, str)
        Relative POSIX path, size in bytes and SHA-256, sorted by path.

    Examples
    --------
    .. code-block:: python

        rows = manifest_rows(Path("data"))
    """
    rows = []
    for path in data_dir.rglob("*"):
        relative = path.relative_to(data_dir)
        # Skip OS clutter such as .DS_Store, and anything inside hidden folders.
        if not path.is_file() or any(part.startswith(".") for part in relative.parts):
            continue
        # A leftover partial download means the dataset is incomplete: say so, keep it out.
        if path.suffix == ".part":
            print(f"warning: skipping partial download {relative.as_posix()}")
            continue
        rows.append((relative.as_posix(), path.stat().st_size, sha256_file(path)))
    return sorted(rows)


def write_manifest(rows: list[tuple[str, int, str]], output: Path) -> None:
    """Write manifest rows to a CSV file with a ``path,size_bytes,sha256`` header.

    Parameters
    ----------
    rows : list of tuple of (str, int, str)
        Rows from :func:`manifest_rows`.
    output : pathlib.Path
        CSV file to (over)write.

    Examples
    --------
    .. code-block:: python

        write_manifest(manifest_rows(Path("data")), Path("data_manifest.csv"))
    """
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv : list of str, optional
        Arguments without the program name; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit status.

    Examples
    --------
    .. code-block:: python

        main(["data", "--output", "data_manifest.csv"])
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=REPO_ROOT / "data",
        help="dataset root to scan (default: data/ at the repository root)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "data_manifest.csv",
        help="manifest file to write (default: data_manifest.csv at the repository root)",
    )
    args = parser.parse_args(argv)

    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        parser.error(f"not a directory: {data_dir}")
    rows = manifest_rows(data_dir)
    write_manifest(rows, args.output)
    total_gb = sum(size for _, size, _ in rows) / 1e9
    print(f"Wrote {len(rows)} files ({total_gb:.2f} GB) from {data_dir} to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
