"""Shared fixtures for the end-to-end tests."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from collections.abc import Callable

import pytest


def _run_fresh(snippet: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(snippet)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "OK"
    assert result.stderr == ""


@pytest.fixture
def run_fresh() -> Callable[[str], None]:
    """Run a snippet in a fresh interpreter. It must print OK and write no stderr."""
    return _run_fresh
