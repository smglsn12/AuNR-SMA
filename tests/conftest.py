"""Shared pytest fixtures.

Tests marked ``@pytest.mark.data`` read the project dataset. They are never
skipped silently: when the dataset is missing and such tests are selected, the
run stops with instructions. Run only the unit tests with
``pytest -m "not data"`` (this is what the fast CI job does); the data CI job
downloads the dataset and runs everything.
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


# trylast: run after pytest has applied ``-m`` deselection, so `-m "not data"` works offline.
@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    needing_data = [item for item in items if "data" in item.keywords]
    if needing_data and _dataset_root() is None:
        raise pytest.UsageError(
            f"{len(needing_data)} selected tests need the project dataset, which was not "
            "found. Download it with `uv run scripts/download_data.py` (or point "
            'AUNR_SMA_DATA at it), or run only the unit tests with `pytest -m "not data"`.'
        )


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
