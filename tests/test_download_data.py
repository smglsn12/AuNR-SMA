"""scripts/download_data.py retries the folder download when Google Drive refuses files."""

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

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
