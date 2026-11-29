"""aunr_sma.download and scripts/download_data.py, with Google Drive mocked (no network)."""

import hashlib
import importlib.util
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from gdown.exceptions import DownloadError

from aunr_sma import download

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
FILES = {"A.csv": b"abc", "sub/B.joblib": b"bb", "C.csv": b"c"}


class _Listed(NamedTuple):
    """Stands in for gdown's GoogleDriveFileToDownload."""

    id: str
    path: str
    local_path: str


@pytest.fixture
def manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A three-file toy manifest, used as the package's manifest."""
    rows = ["path,size_bytes,sha256"]
    rows += [f"{p},{len(c)},{hashlib.sha256(c).hexdigest()}" for p, c in FILES.items()]
    path = tmp_path / "data_manifest.csv"
    path.write_text("\n".join(rows) + "\n")
    monkeypatch.setattr(download, "manifest_path", lambda: path)
    return path


@pytest.fixture
def drive(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A fake Google Drive folder holding FILES; records downloads and pauses."""
    state: dict[str, Any] = {"calls": [], "pauses": [], "refuse_once": set(), "corrupt": set()}
    by_id = {f"id-{p}": p for p in FILES}

    def download_folder(**kwargs: Any) -> list:
        assert kwargs["skip_download"]  # only listed here
        return [_Listed(i, p, "") for i, p in by_id.items()]

    def fetch(**kwargs: Any) -> str:
        path = by_id[kwargs["id"]]
        state["calls"].append(path)
        if path in state["refuse_once"]:
            state["refuse_once"].discard(path)
            raise DownloadError("Cannot retrieve the public link of the file.")
        content = b"wrong" if path in state["corrupt"] else FILES[path]
        Path(kwargs["output"]).write_bytes(content)
        return kwargs["output"]

    download._drive_ids.cache_clear()
    monkeypatch.setattr(download.gdown, "download_folder", download_folder)
    monkeypatch.setattr(download.gdown, "download", fetch)
    monkeypatch.setattr(download.time, "sleep", state["pauses"].append)
    yield state
    download._drive_ids.cache_clear()


def test_select_matches_patterns_across_folders(manifest: Path) -> None:
    assert download.select(["sub/*"]) == ["sub/B.joblib"]
    assert download.select(["*.csv"]) == ["A.csv", "C.csv"]
    with pytest.raises(ValueError, match=r"no dataset file matches 'D\.csv'"):
        download.select(["D.csv"])


def test_ensure_downloads_only_missing_files_into_new_folders(
    manifest: Path, drive: dict[str, Any], tmp_path: Path
) -> None:
    root = tmp_path / "fresh" / "data"
    (root.parent).mkdir()
    assert download.ensure(["A.csv", "sub/*"], root=root) == root
    assert drive["calls"] == ["A.csv", "sub/B.joblib"]
    assert (root / "sub" / "B.joblib").read_bytes() == b"bb"
    # A second call finds everything in place and does not contact Google Drive.
    download.ensure(["A.csv", "sub/*"], root=root)
    assert drive["calls"] == ["A.csv", "sub/B.joblib"]


def test_ensure_retries_refused_files_and_rejects_corrupt_ones(
    manifest: Path, drive: dict[str, Any], tmp_path: Path
) -> None:
    drive["refuse_once"].add("A.csv")
    download.ensure(["A.csv"], root=tmp_path / "data")
    assert drive["calls"] == ["A.csv", "A.csv"] and drive["pauses"] == [60]
    # A corrupted download never lands under its dataset name, even after three attempts.
    drive["corrupt"].add("C.csv")
    with pytest.raises(DownloadError, match=r"Failed to download: C\.csv"):
        download.ensure(["C.csv"], root=tmp_path / "data")
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["A.csv"]


def test_ensure_rejects_a_file_already_present_that_fails_its_checksum(
    manifest: Path, drive: dict[str, Any], tmp_path: Path
) -> None:
    (tmp_path / "C.csv").write_bytes(b"x")  # right size, wrong content
    with pytest.raises(RuntimeError, match=r"checksum mismatch: C\.csv"):
        download.ensure(["C.csv"], root=tmp_path)
    assert drive["calls"] == []  # the size matched, so nothing was downloaded


def test_download_files_gives_up_after_three_attempts(
    manifest: Path, drive: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        download.gdown, "download", lambda **k: (_ for _ in ()).throw(DownloadError("no"))
    )
    with pytest.raises(DownloadError, match=r"Failed to download: A\.csv"):
        download.download_files(tmp_path, ["A.csv"])
    assert drive["pauses"] == [60, 120]
    with pytest.raises(ValueError, match=r"not in data_manifest\.csv: D\.csv"):
        download.download_files(tmp_path, ["D.csv"])


def test_download_folder_retries_after_a_refused_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    pauses: list[float] = []

    def mirror(**kwargs: Any) -> list:
        calls.append(kwargs)
        if len(calls) == 1:
            raise DownloadError("Failed to download the following files:\n- data/A.joblib")
        return []

    monkeypatch.setattr(download.gdown, "download_folder", mirror)
    monkeypatch.setattr(download.time, "sleep", pauses.append)
    download.download_folder(tmp_path / "data")
    assert len(calls) == 2 and all(call["resume"] for call in calls) and pauses == [60]


def test_missing_files_and_verify(manifest: Path, tmp_path: Path) -> None:
    (tmp_path / "A.csv").write_bytes(b"abc")
    (tmp_path / "C.csv").write_bytes(b"x")  # right size, wrong content
    assert download.missing_files(tmp_path, ["A.csv", "sub/B.joblib"]) == ["sub/B.joblib"]
    assert download.verify(tmp_path, ["A.csv", "C.csv"]) == ["checksum mismatch: C.csv"]
    with pytest.raises(ValueError, match=r"not in data_manifest\.csv: D\.csv"):
        download.missing_files(tmp_path, ["D.csv"])


def test_default_root_follows_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUNR_SMA_DATA", str(tmp_path / "somewhere"))
    assert download.default_root() == (tmp_path / "somewhere").resolve()


def test_manifest_path_in_a_checkout_is_the_committed_manifest() -> None:
    path = download.manifest_path()
    assert path.name == "data_manifest.csv" and "Long Rod.csv" in download.read_manifest(path)


def test_script_reads_file_lists(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    listing = tmp_path / "files.txt"
    listing.write_text("# comment\nA.csv\n\nsub/B.csv\n")
    assert script.read_file_list(listing) == ["A.csv", "sub/B.csv"]
