"""Shared pytest fixtures.

The unit tests are self-contained and never read the project dataset. The
tests that check v1 against the dataset and the paper live in
``verification/tests`` (run them with ``uv run pytest verification``).
"""

from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="session")
def fixtures_dir() -> Path:
    """Directory holding small committed golden values."""
    return FIXTURES
