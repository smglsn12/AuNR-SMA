"""Shared fixtures for the workflow tests."""

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def workflow_fixtures(fixtures_dir: Path) -> Path:
    """Folder of the committed workflow golden values."""
    return fixtures_dir / "workflows"
