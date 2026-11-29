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


def test_data_dir_falls_back_to_the_package_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Jupyter runs notebooks/ as the working directory; the dataset sits at the checkout root.
    checkout = tmp_path / "checkout"
    (checkout / "data").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.setattr(config, "_checkout_root", lambda: checkout)
    monkeypatch.delenv(config.DATA_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path / "elsewhere")
    assert config.data_dir() == (checkout / "data").resolve()


def test_data_dir_ignores_datasets_in_parent_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A manifest and data/ planted above the working directory must not be picked up.
    (tmp_path / "data_manifest.csv").write_text("path,size_bytes,sha256\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "notebooks").mkdir()
    monkeypatch.setattr(config, "_checkout_root", lambda: None)  # e.g. an installed wheel
    monkeypatch.delenv(config.DATA_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path / "notebooks")
    with pytest.raises(FileNotFoundError):
        config.data_dir()


def test_checkout_root_is_this_repository() -> None:
    root = config._checkout_root()
    assert root is not None and (root / "pyproject.toml").is_file()
