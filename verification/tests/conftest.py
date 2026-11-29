"""Shared pytest fixtures for the paper-reproduction suite.

Every test here reads the project dataset and checks that v1 reproduces the v0
manuscript code and the published paper. The suite is a one-off verification,
not part of the per-push CI run: ``uv run pytest`` runs only the unit tests in
``tests/``; run this suite with ``uv run pytest verification``. When the dataset
is missing the run stops at collection time instead of skipping tests.
"""

from pathlib import Path

import pytest

from aunr_sma.config import data_dir

REPO = Path(__file__).resolve().parents[2]
#: Golden values used only by this suite.
FIXTURES = REPO / "verification" / "fixtures"
#: Golden values also used by the unit tests (kept once, in ``tests/fixtures``).
UNIT_FIXTURES = REPO / "tests" / "fixtures"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Stop the run with instructions when the dataset is not available."""
    try:
        data_dir()
    except FileNotFoundError as error:
        # The error names the path searched and how to get the data (download_data.py or
        # AUNR_SMA_DATA).
        raise pytest.UsageError(
            f"The paper-reproduction tests in verification/ need the project dataset. {error}"
        ) from error


@pytest.fixture(scope="session")
def data_root() -> Path:
    """Root of the project dataset."""
    return data_dir()


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Directory holding the committed golden values of this suite."""
    return FIXTURES


@pytest.fixture(scope="session")
def unit_fixtures_dir() -> Path:
    """Directory holding golden values shared with the unit tests."""
    return UNIT_FIXTURES
