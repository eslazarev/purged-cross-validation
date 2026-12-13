"""The core comparison runs offline without optional competitor packages."""

import csv
import io
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "validation"


def run_example(*args: str) -> str:
    return subprocess.check_output([sys.executable, *args], cwd=EXAMPLES, text=True)


@pytest.mark.e2e
def test_windows_comparison() -> None:
    output = run_example("windows.py", "--seeds", "2")
    rows = {(r["case"], r["mode"], r["model"]): r for r in csv.DictReader(io.StringIO(output))}
    for case in ("fixed", "touch", "variable", "irregular", "BTC"):
        for mode in ("walk", "cpcv"):
            row = rows[case, mode, "purgedcv"]
            assert (
                row["runs"]
                == row["accepted"]
                == ("2" if case in ("variable", "irregular") else "1")
            )
            assert float(row["invalid"]) == float(row["omitted"]) == 0
    assert float(rows["fixed", "walk", "sklearn-5"]["omitted"]) == 0
    assert float(rows["BTC", "walk", "sklearn-5"]["invalid"]) == 19
    assert float(rows["BTC", "walk", "sklearn-20"]["omitted"]) == 64


@pytest.mark.e2e
def test_participants_and_external_splits() -> None:
    output = run_example("groups.py")
    assert "purgedcv shared IDs [0, 0, 0], overlapping rows [0, 0, 0]" in output
    assert "training sizes [36, 32, 36]" in output
    assert "external train [1], test [0], shared ID False, overlap True" in output
    assert "external train [10], test [0], shared ID True, overlap False" in output
