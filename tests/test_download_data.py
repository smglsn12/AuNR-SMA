"""scripts/download_data.py: retries when Google Drive refuses files, and subset downloads."""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, NamedTuple

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"


class FakeDownloadError(Exception):
    """Stands in for gdown.exceptions.DownloadError (gdown is not a project dependency)."""


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Import the script against a fake gdown, so no network is touched."""
    gdown = types.ModuleType("gdown")
    exceptions = types.ModuleType("gdown.exceptions")
    exceptions.DownloadError = FakeDownloadError
    gdown.exceptions = exceptions
    monkeypatch.setitem(sys.modules, "gdown", gdown)
    monkeypatch.setitem(sys.modules, "gdown.exceptions", exceptions)
    spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _drive(script: types.ModuleType, monkeypatch: pytest.MonkeyPatch, failures: int) -> tuple:
    """Make download_folder fail ``failures`` times; record its calls and the pauses."""
    calls: list[dict[str, Any]] = []
    pauses: list[float] = []

    def download_folder(**kwargs: Any) -> list:
        calls.append(kwargs)
        if len(calls) <= failures:
            raise FakeDownloadError("Failed to download the following files:\n- data/A.joblib")
        return []

    monkeypatch.setattr(script.gdown, "download_folder", download_folder, raising=False)
    monkeypatch.setattr(script.time, "sleep", pauses.append)
    return calls, pauses


def test_download_retries_after_a_refused_file(
    script: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
) -> None:
    calls, pauses = _drive(script, monkeypatch, failures=1)
    script.download(tmp_path / "data")
    assert len(calls) == 2 and all(call["resume"] for call in calls)
    assert pauses == [60]
    printed = capsys.readouterr().out
    assert "attempt 1 of 3 failed" in printed and "data/A.joblib" in printed


def test_download_fails_after_three_attempts(
    script: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls, pauses = _drive(script, monkeypatch, failures=3)
    with pytest.raises(FakeDownloadError):
        script.download(tmp_path / "data")
    assert len(calls) == 3 and pauses == [60, 120]


class _Listed(NamedTuple):
    """Stands in for gdown's GoogleDriveFileToDownload."""

    id: str
    path: str
    local_path: str


def test_download_files_fetches_only_the_listed_files(
    script: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    listing = [
        _Listed("id-a", "A.csv", ""),
        _Listed("id-b", "sub/B.joblib", ""),
        _Listed("id-c", "C.csv", ""),
    ]
    refused_once = {"id-b"}
    calls: list[str] = []
    pauses: list[float] = []

    def download_folder(**kwargs: Any) -> list:
        assert kwargs["skip_download"]  # the folder is only listed
        return listing

    def download(**kwargs: Any) -> str:
        calls.append(kwargs["id"])
        if kwargs["id"] in refused_once:
            refused_once.discard(kwargs["id"])
            raise FakeDownloadError("Cannot retrieve the public link of the file.")
        Path(kwargs["output"]).write_text(kwargs["id"])
        return kwargs["output"]

    monkeypatch.setattr(script.gdown, "download_folder", download_folder, raising=False)
    monkeypatch.setattr(script.gdown, "download", download, raising=False)
    monkeypatch.setattr(script.time, "sleep", pauses.append)
    script.download_files(tmp_path / "data", ["A.csv", "sub/B.joblib"])
    # C.csv is not requested; the refused file is fetched again after the first pause.
    assert calls == ["id-a", "id-b", "id-b"] and pauses == [60]
    assert (tmp_path / "data" / "sub" / "B.joblib").read_text() == "id-b"


def test_download_files_rejects_paths_not_in_the_folder(
    script: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        script.gdown,
        "download_folder",
        lambda **kwargs: [_Listed("id-a", "A.csv", "")],
        raising=False,
    )
    with pytest.raises(FakeDownloadError, match=r"Not in the Google Drive folder: B\.csv"):
        script.download_files(tmp_path / "data", ["B.csv"])


def test_file_list_and_missing_files(script: types.ModuleType, tmp_path: Path) -> None:
    listing = tmp_path / "files.txt"
    listing.write_text("# comment\nA.csv\n\nsub/B.csv\n")
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("path,size_bytes,sha256\nA.csv,3,x\nsub/B.csv,2,y\nC.csv,1,z\n")
    (tmp_path / "A.csv").write_text("abc")
    paths = script.read_file_list(listing)
    assert paths == ["A.csv", "sub/B.csv"]
    # Only the listed files are checked: C.csv is missing but not requested.
    assert script.missing_files(tmp_path, manifest, paths) == ["sub/B.csv"]
    with pytest.raises(ValueError, match=r"not in manifest\.csv: D\.csv"):
        script.select_entries(manifest, ["D.csv"])
