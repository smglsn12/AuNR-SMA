"""Shared fixtures for the workflow tests."""

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="session")
def workflow_fixtures(fixtures_dir: Path) -> Path:
    """Folder of the committed workflow golden values."""
    return fixtures_dir / "workflows"


@pytest.fixture(scope="session")
def replay_digests(workflow_fixtures: Path) -> dict:
    """Fingerprints of the arrays v0 computed/plotted in the paper-era environment."""
    with open(workflow_fixtures / "legacy_replay_digests.json") as handle:
        return json.load(handle)["digests"]


@pytest.fixture(scope="session")
def fingerprint() -> Callable[[np.ndarray], dict]:
    """Return a function computing the digest format of ``legacy_replay_digests.json``."""

    def _fingerprint(array: np.ndarray) -> dict:
        data = np.ascontiguousarray(array, dtype="<f8")
        return {"sha256": hashlib.sha256(data.tobytes()).hexdigest(), "shape": list(data.shape)}

    return _fingerprint


@pytest.fixture(scope="session")
def read_csv_exact() -> Callable[[Path], tuple[list[str], list[str], np.ndarray]]:
    """Return a CSV reader that parses every number with Python's correctly rounded float()."""

    def _read(path: Path) -> tuple[list[str], list[str], np.ndarray]:
        with open(path, newline="") as handle:
            rows = list(csv.reader(handle))
        names = [row[0] for row in rows[1:]]
        values = np.array([[float(x) if x else np.nan for x in row[1:]] for row in rows[1:]])
        return rows[0], names, values

    return _read
