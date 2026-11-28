from pathlib import Path

import pytest

from aunr_sma import config


def test_cutoff_constants_leave_five_nm_below_peak() -> None:
    assert config.PEAK_THRESHOLD_NM - config.TRUNCATION_NM == 5.0


def test_data_dir_prefers_explicit_path(tmp_path: Path) -> None:
    assert config.data_dir(tmp_path) == tmp_path.resolve()


def test_data_dir_reads_env_var(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(config.DATA_ENV_VAR, str(tmp_path))
    assert config.data_dir() == tmp_path.resolve()


def test_data_dir_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        config.data_dir(tmp_path / "absent")
