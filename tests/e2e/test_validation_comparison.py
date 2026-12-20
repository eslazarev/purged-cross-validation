"""Core tests run offline. The opt-in comparison uses uv and needs network access."""

import csv
import importlib.util
import io
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "validation"


def run_example(*args: str) -> str:
    return subprocess.check_output([sys.executable, *args], cwd=EXAMPLES, text=True)


@pytest.mark.e2e
def test_windows_comparison(capfd: pytest.CaptureFixture[str]) -> None:
    output = run_example("windows.py", "--seeds", "2")
    report = capfd.readouterr().err
    assert "later prediction resolved first in 148 of 979 adjacent pairs" in report
    assert "BTC walk: 3394 eligible row-fold pairs" in report
    assert "BTC cpcv: 5739 eligible row-fold pairs" in report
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
    fixed = rows["fixed", "walk", "sklearn-5"]
    assert float(fixed["invalid"]) == float(fixed["omitted"]) == 0
    for gap in range(19):
        assert float(rows["BTC", "walk", f"sklearn-{gap}"]["invalid"]) > 0
    for gap, expected in [(0, (36, 0)), (5, (19, 8)), (10, (13, 27)), (19, (0, 59)), (20, (0, 64))]:
        row = rows["BTC", "walk", f"sklearn-{gap}"]
        assert (float(row["invalid"]), float(row["omitted"])) == expected


@pytest.mark.e2e
def test_participants_and_external_splits() -> None:
    output = run_example("groups.py")
    assert "purgedcv shared IDs [0, 0, 0], overlapping rows [0, 0, 0]" in output
    assert "training sizes [36, 32, 36]" in output
    assert "GroupKFold shared IDs [0, 0, 0]" in output
    assert "training sizes [40, 40, 40]" in output
    assert "external train [1], test [0], shared ID False, overlap True" in output
    assert "external train [10], test [0], shared ID True, overlap False" in output


@pytest.fixture
def windows() -> ModuleType:
    spec = importlib.util.spec_from_file_location("windows", EXAMPLES / "windows.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.e2e
@pytest.mark.parametrize("backend", ["core", "timeseriescv-git"])
def test_rejects_unsupported_checks(backend: str) -> None:
    result = subprocess.run(
        [sys.executable, "windows.py", backend, "--check-btc-counts"],
        cwd=EXAMPLES,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--check-btc-counts requires" in result.stderr


@pytest.mark.e2e
def test_runner_rejects_extra_arguments() -> None:
    result = subprocess.run(
        ["sh", "run.sh", "--check-btc-counts", "extra"],
        cwd=EXAMPLES,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "Usage:" in result.stderr


@pytest.mark.e2e
@pytest.mark.parametrize(
    "backend,defect",
    [("timeseriescv", "count"), ("timeseriescv", "blocks"), ("skfolio", "minimum")],
)
def test_cli_rejects_wrong_counts_after_printing_csv(
    windows: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    backend: str,
    defect: str,
) -> None:
    # Replace only the expensive comparison. Exercise argument parsing and the actual CLI gate.
    counts = {
        ("BTC", mode, model): (invalid, omitted)
        for mode, model, invalid, omitted in windows.EXPECTED_BTC[backend]
    }
    if backend == "skfolio":
        for width in range(windows.SKFOLIO_MIN_CLEAN_WIDTH):
            counts.setdefault(("BTC", "cpcv", f"skfolio-{width}"), (1, 0))
    summary = pd.DataFrame(
        list(counts.values()),
        index=pd.MultiIndex.from_tuples(list(counts)),
        columns=["invalid", "omitted"],
    )
    errors = windows.EXPECTED_BTC_TIMESERIESCV_ERRORS.copy()
    monkeypatch.setattr(windows, "compare", lambda *_: (summary, errors))
    args = [backend, "--check-btc-counts"]
    windows.main(args)
    capsys.readouterr()
    if defect == "count":
        summary.loc[("BTC", "cpcv", backend), "omitted"] = counts[("BTC", "cpcv", backend)][1] - 1
        message = "BTC cpcv timeseriescv"
    elif defect == "blocks":
        errors.clear()
        message = "BTC timeseriescv blocks"
    else:
        model = f"skfolio-{windows.SKFOLIO_MIN_CLEAN_WIDTH - 1}"
        summary.loc[("BTC", "cpcv", model), "invalid"] = 0
        message = f"Expected overlaps for {model}"
    with pytest.raises(AssertionError, match=message):
        windows.main(args)
    assert "BTC,cpcv," in capsys.readouterr().out


@pytest.mark.e2e
def test_git_revision_reports_unsorted_btc(
    windows: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The real splitter validates the order when the caller consumes the first fold.
    def reject(_: int) -> None:
        raise ValueError("eval_times should be sorted")

    def splitters(backend: str, *_: object) -> Iterator[tuple[str, str, Iterator[None]]]:
        for mode in ("walk", "cpcv"):
            yield mode, backend, map(reject, [0])

    monkeypatch.setattr(windows, "splitters", splitters)
    windows.main(["timeseriescv-git", "--seeds", "1"])
    rows = capsys.readouterr().out.splitlines()
    for mode in ("walk", "cpcv"):
        assert f"BTC,{mode},timeseriescv-git,unsupported,unsupported,0,1" in rows


@pytest.mark.e2e
def test_git_revision_must_reject_btc(windows: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    index = pd.MultiIndex.from_tuples(
        [("BTC", mode, "timeseriescv-git") for mode in ("walk", "cpcv")]
    )
    summary = pd.DataFrame({"accepted": [0, 1]}, index=index)
    monkeypatch.setattr(windows, "compare", lambda *_: (summary, {}))
    with pytest.raises(AssertionError, match="reject BTC cpcv"):
        windows.main(["timeseriescv-git"])


@pytest.mark.e2e
@pytest.mark.skipif(
    os.environ.get("PURGEDCV_CHECK_COMPARISONS") != "1",
    reason="Set PURGEDCV_CHECK_COMPARISONS=1 to run the pinned comparisons with uv",
)
def test_pinned_comparisons(windows: ModuleType) -> None:
    result = subprocess.run(
        ["sh", "run.sh", "--check-btc-counts"], cwd=EXAMPLES, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    # GroupKFold can break ties differently across versions. run.sh pins scikit-learn 1.9.1.
    assert "GroupKFold shared IDs [0, 0, 0], overlapping rows [34, 35, 31]" in result.stdout
    # BTC runs once regardless of the synthetic seed count: accepted=1, runs=1.
    for rows in windows.EXPECTED_BTC.values():
        for mode, model, invalid, omitted in rows:
            assert (
                f"BTC,{mode},{model},{invalid:.2f},{omitted:.2f},1,1" in result.stdout.splitlines()
            )
    # Five blocks give ten distinct pairs of test blocks.
    assert result.stderr.count("BTC timeseriescv (") == 10
    for pair, (invalid, omitted) in windows.EXPECTED_BTC_TIMESERIESCV_ERRORS.items():
        assert f"{pair}: invalid={invalid} omitted={omitted}" in result.stderr
