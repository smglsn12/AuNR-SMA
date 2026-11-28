"""Shared pytest fixtures.

Tests marked ``@pytest.mark.data`` need the project dataset. They are skipped
when it is not available (e.g. on CI), so the fast unit tests always run.
"""

from pathlib import Path

import pytest

from aunr_sma.config import data_dir

FIXTURES = Path(__file__).parent / "fixtures"


def _dataset_root() -> Path | None:
    try:
        return data_dir()
    except FileNotFoundError:
        return None


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if _dataset_root() is not None:
        return
    skip = pytest.mark.skip(reason="project dataset not found (set AUNR_SMA_DATA)")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def data_root() -> Path:
    """Root of the project dataset (only for tests marked ``data``)."""
    root = _dataset_root()
    assert root is not None
    return root


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Directory holding small committed golden values."""
    return FIXTURES
