"""Download the AuNR-SMA dataset from Google Drive and verify it against the manifest.

The dataset lives in our public Google Drive folder. This script mirrors the whole
folder into ``--output`` (default: ``data/`` at the repository root), then checks every
file listed in ``data_manifest.csv`` for presence, size and SHA-256. Re-running the same
command resumes an interrupted download (files that already exist are skipped); if
every listed file is already present with the right size, Google Drive is not contacted
at all. Finally it unpacks the Fig 4j edge-cutoff aggregates,
``Edge_cutoff_data/edge_cutoff_data.zip`` (6.2 GB extracted), into
``Edge_cutoff_data/edge_cutoff_data/``, where ``aunr_sma`` looks for them. The script
never prompts, so it can run unattended (e.g. in CI). The downloading itself is done by
:mod:`aunr_sma.download`, which notebooks can also call directly.

``--files LIST`` downloads and verifies only the files named in ``LIST`` (one path per
line, relative to the dataset root). The "Verify v1 reproduction" workflow uses it with
``verification/required_data.txt``, the files the reproduction checks read.

Usage::

    uv run scripts/download_data.py [--output DIR] [--files LIST] [--skip-verify]
                                    [--no-extract] [--force-download]

If you download somewhere other than ``data/``, point the package at it with the
``AUNR_SMA_DATA`` environment variable. See ``docs/data.md`` for the contents.
"""

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

from aunr_sma.download import (
    download_files,
    download_folder,
    manifest_path,
    missing_files,
    verify,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
EDGE_CUTOFF_ZIP = Path("Edge_cutoff_data") / "edge_cutoff_data.zip"
#: Where ``aunr_sma.analysis.figure_data.fig4j_edge_cutoff`` reads the aggregates by default.
EDGE_CUTOFF_DIR = Path("Edge_cutoff_data") / "edge_cutoff_data"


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
        todo = paths if args.force_download else missing_files(output, paths)
        if todo:
            print(f"Downloading {len(todo)} file(s) from the Google Drive folder ...")
            download_files(output, todo)
        else:
            print("listed files already present; skipping download")
    elif not args.force_download and not missing_files(output):
        print("dataset already complete; skipping download")
    else:
        download_folder(output)

    if args.skip_verify:
        print(f"Dataset in {output} (verification skipped).")
    else:
        problems = verify(output, paths)
        checked = len(paths) if paths is not None else "every"
        print(f"Checked {checked} file(s) of {manifest_path().name}: {len(problems)} problem(s).")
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
