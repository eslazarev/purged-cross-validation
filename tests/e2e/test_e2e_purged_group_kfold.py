"""End-to-end tests for PurgedGroupKFold."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from purgedcv import PurgedGroupKFold
from purgedcv.diagnostics import assert_groups_disjoint
from purgedcv.exceptions import GroupLeakageError


@pytest.mark.e2e
def test_group_folds_follow_first_appearance() -> None:
    times = pd.date_range("2024-01-01", periods=6)
    cv = PurgedGroupKFold(
        n_splits=3,
        prediction_times=times,
        evaluation_times=times + pd.Timedelta(hours=1),
        groups=[8, 3, 5, 3, 8, 5],
    )
    folds = cv.split(np.zeros((len(times), 1)))
    assert [test.tolist() for _, test in folds] == [[0, 4], [1, 3], [2, 5]]


@pytest.mark.e2e
def test_group_labels_keep_python_datetime_equality() -> None:
    first = datetime(2024, 11, 3, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    groups = [first, first.replace(fold=1), datetime(2024, 11, 4, tzinfo=UTC)]
    times = pd.date_range("2024-01-01", periods=3)
    with pytest.raises(GroupLeakageError):
        assert_groups_disjoint(np.array([0]), np.array([1]), groups)
    with pytest.raises(ValueError, match=r"number of unique groups \(2\)"):
        PurgedGroupKFold(3, prediction_times=times, evaluation_times=times, groups=groups)


@pytest.mark.e2e
def test_user_story_clinical_patient_split() -> None:
    """A clinical researcher splits 6 patients x 5 observations each into
    3 folds. No patient appears in both train and test of any fold."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D"))
    evalu = pred + pd.Timedelta(days=1)
    patient_ids = pd.Series(np.repeat([0, 1, 2, 3, 4, 5], 5))
    cv = PurgedGroupKFold(
        n_splits=3,
        purge_horizon="2D",
        embargo="1D",
        prediction_times=pred,
        evaluation_times=evalu,
        groups=patient_ids,
    )
    X = np.zeros((30, 1))  # noqa: N806
    folds = list(cv.split(X))
    assert len(folds) == 3
    seen_test_patients: set[int] = set()
    for train_idx, test_idx in folds:
        train_patients = set(patient_ids.iloc[train_idx].tolist())
        test_patients = set(patient_ids.iloc[test_idx].tolist())
        assert train_patients & test_patients == set()
        seen_test_patients.update(test_patients)
    # All 6 patients are seen in test across the 3 folds.
    assert seen_test_patients == {0, 1, 2, 3, 4, 5}


@pytest.mark.e2e
def test_subprocess_purged_group_kfold_smoke() -> None:
    snippet = textwrap.dedent("""\
        import numpy as np
        import pandas as pd
        from purgedcv import PurgedGroupKFold
        from purgedcv.exceptions import GroupLeakageError
        pred = pd.Series(pd.date_range("2024-01-01", periods=20, freq="D"))
        evalu = pred + pd.Timedelta(days=1)
        groups = pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3])
        cv = PurgedGroupKFold(
            n_splits=2,
            prediction_times=pred,
            evaluation_times=evalu,
            groups=groups,
        )
        folds = list(cv.split(np.zeros((20, 1))))
        assert len(folds) == 2
        # Verify the GroupLeakageError import is alive at runtime:
        assert GroupLeakageError.__name__ == "GroupLeakageError"
        print("OK")
        """)
    result = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "OK"
    assert result.stderr == ""
