"""End-to-end tests for ``apply_embargo``.

User stories:
- A quantitative researcher applies a 2-day embargo after every test fold
  to prevent serial-correlation leakage in their financial-strategy
  backtest.
- The composition `apply_embargo -> assert_embargo_respected` must always
  be silent — this contract is the foundation of D5 splitters.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from purgedcv import apply_embargo
from purgedcv.diagnostics import assert_embargo_respected


@pytest.mark.e2e
def test_user_story_embargo_then_diagnostic_clean() -> None:
    """A researcher applies a 2-day embargo; the result must pass the
    diagnostic with the same embargo value."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D"))
    evalu = pred + pd.Timedelta(days=1)
    train_idx = np.arange(0, 30)
    test_idx = np.arange(10, 15)
    emb = pd.Timedelta(days=2)
    embargoed = apply_embargo(train_idx, test_idx, pred, evalu, embargo=emb)
    # At least the first post-test row dropped.
    assert len(embargoed) < len(train_idx)
    # And the diagnostic agrees.
    assert_embargo_respected(embargoed, test_idx, pred, evalu, embargo=emb)


@pytest.mark.e2e
def test_user_story_zero_embargo_is_identity() -> None:
    """Users who pass embargo=0 (deliberately or by default) should see
    their train_idx returned unchanged."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=50, freq="D"))
    evalu = pred + pd.Timedelta(days=1)
    train_idx = np.arange(0, 40)
    test_idx = np.arange(40, 50)
    result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(0))
    np.testing.assert_array_equal(result, train_idx)


@pytest.mark.e2e
def test_user_story_fractional_embargo_then_diagnostic_clean() -> None:
    """A bar-based strategy can use a 10% embargo without translating bars
    into a wall-clock duration."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=30, freq="h"))
    evalu = pred + pd.Timedelta(hours=1)
    test_idx = np.arange(10, 15)
    train_idx = np.concatenate([np.arange(0, 10), np.arange(15, 30)])

    embargoed = apply_embargo(
        train_idx,
        test_idx,
        pred,
        evalu,
        embargo_fraction=0.1,
    )

    assert {15, 16, 17}.isdisjoint(embargoed)
    assert_embargo_respected(
        embargoed,
        test_idx,
        pred,
        evalu,
        embargo_fraction=0.1,
    )


@pytest.mark.e2e
def test_user_story_pre_test_history_preserved() -> None:
    """Asymmetry visible at API level: embargo never drops pre-test data."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D"))
    evalu = pred + pd.Timedelta(days=1)
    train_idx = np.arange(0, 5)  # all pre-test
    test_idx = np.arange(20, 25)
    result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(days=100))
    np.testing.assert_array_equal(result, train_idx)


@pytest.mark.e2e
def test_subprocess_fresh_interpreter_embargo() -> None:
    snippet = textwrap.dedent("""\
        import numpy as np
        import pandas as pd
        from purgedcv import apply_embargo
        from purgedcv.diagnostics import assert_embargo_respected

        pred = pd.Series(pd.date_range("2024-01-01", periods=30, freq="D"))
        evalu = pred + pd.Timedelta(days=1)
        train = np.arange(0, 25)
        test = np.arange(10, 15)
        emb = pd.Timedelta(days=2)
        embargoed = apply_embargo(train, test, pred, evalu, embargo=emb)
        assert_embargo_respected(embargoed, test, pred, evalu, embargo=emb)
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


@pytest.mark.e2e
def test_user_story_fraction_embargo_drops_the_documented_floor(
    run_fresh: Callable[[str], None],
) -> None:
    """User Story: a user asks for ``embargo_fraction=0.29`` on 100 rows and
    expects the documented ``floor(100 * 0.29) == 29`` rows embargoed, in
    both the embargo and the assertion that checks it."""
    run_fresh("""\
        import numpy as np
        import pandas as pd
        from purgedcv import apply_embargo
        from purgedcv.diagnostics import assert_embargo_respected

        times = pd.Series(pd.date_range("2024-01-01", periods=100, freq="D"))
        kept = apply_embargo(np.arange(1, 100), np.array([0]), times, times, embargo_fraction=0.29)
        assert kept[0] == 30, kept[0]
        assert_embargo_respected(kept, np.array([0]), times, times, embargo_fraction=0.29)
        times = pd.Series(pd.date_range("2024-01-01", periods=1_000_000, freq="min"))
        kept = apply_embargo(
            np.arange(1, 1_000_000), np.array([0]), times, times, embargo_fraction=0.5 - 1e-10
        )
        assert kept[0] == 500_000, kept[0]
        print("OK")
        """)


@pytest.mark.e2e
def test_user_story_embargo_near_latest_timestamp_does_not_overflow(
    run_fresh: Callable[[str], None],
) -> None:
    """User Story: a test fold ends a few days before the latest time its dtype
    can hold, also for big-endian and ``datetime64[s]`` times. The embargo
    window is capped there instead of raising an overflow error."""
    run_fresh("""\
        import numpy as np
        import pandas as pd
        from purgedcv import apply_embargo
        from purgedcv.diagnostics import assert_embargo_respected

        times = pd.Series([pd.Timestamp.max - pd.Timedelta(days=d) for d in (2, 1, 0)])
        kept = apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="3D")
        assert kept.size == 0
        assert_embargo_respected(kept, np.array([0]), times, times, embargo="3D")
        for coarse in (times.to_numpy().astype(">M8[ns]"), np.array([2**63 - 3] * 3, "M8[s]")):
            kept = apply_embargo(np.array([1, 2]), np.array([0]), coarse, coarse, embargo="3D")
            assert kept.size == 0, coarse.dtype
            assert_embargo_respected(kept, np.array([0]), coarse, coarse, embargo="3D")
        print("OK")
        """)


def test_user_story_embargo_on_timedelta_times_near_the_limit(
    run_fresh: Callable[[str], None],
) -> None:
    """User Story: times are durations since an origin (``timedelta64[ns]``).
    Near the int64 limit the embargo window is capped in the same dtype, and
    on ordinary durations the result matches the plain window."""
    run_fresh("""\
        import numpy as np
        import pandas as pd
        from purgedcv import apply_embargo
        from purgedcv.diagnostics import assert_embargo_respected

        latest = 2**63 - 1
        near = pd.to_timedelta(np.array([latest - d for d in (30, 20, 10, 5)]), unit="ns")
        train, test = np.array([0, 2, 3]), np.array([1])
        kept = apply_embargo(train, test, near, near, embargo="1D")
        assert kept.tolist() == [0], kept
        assert_embargo_respected(kept, test, near, near, embargo="1D")

        ordinary = pd.Series(pd.to_timedelta(np.arange(6), unit="D"))
        train = np.array([0, 2, 3, 4, 5])
        kept = apply_embargo(train, test, ordinary, ordinary, embargo="36h")
        assert kept.tolist() == [0, 3, 4, 5], kept
        assert_embargo_respected(kept, test, ordinary, ordinary, embargo="36h")
        print("OK")
        """)


def test_user_story_nanosecond_embargo_on_early_second_times(
    run_fresh: Callable[[str], None],
) -> None:
    """User Story: times are ``datetime64[s]`` far before 1678, where
    nanoseconds cannot hold them, and the embargo is ``"1ns"``. Under
    pandas 3.1 this raised ``OutOfBoundsDatetime``. The window end is now
    computed in seconds and rounds up to one second."""
    run_fresh("""\
        import numpy as np
        from purgedcv import apply_embargo
        from purgedcv.diagnostics import assert_embargo_respected

        early = np.array([-(2**62) + d for d in (0, 1, 2)], dtype="datetime64[s]")
        train, test = np.array([1, 2]), np.array([0])
        kept = apply_embargo(train, test, early, early, embargo="1ns")
        assert kept.tolist() == [2], kept
        assert_embargo_respected(kept, test, early, early, embargo="1ns")
        assert apply_embargo(train, test, early, early, embargo="2s").size == 0
        print("OK")
        """)


def test_user_story_duration_embargo_on_monthly_times(
    run_fresh: Callable[[str], None],
) -> None:
    """User Story: monthly data is stored as ``datetime64[M]`` and the
    splitter gets a ``"40D"`` embargo. The folds match the same times as
    days, and the embargo diagnostic accepts every fold."""
    run_fresh("""\
        import numpy as np
        from purgedcv import PurgedKFold
        from purgedcv.diagnostics import assert_embargo_respected

        pred = np.arange("2010-01", "2015-01", dtype="M8[M]")
        ev = pred + np.timedelta64(1, "M")
        X = np.zeros((pred.size, 1))
        cv = PurgedKFold(n_splits=3, embargo="40D", prediction_times=pred, evaluation_times=ev)
        folds = list(cv.split(X))
        assert [train.size for train, _ in folds] == [38, 38, 40], folds
        days = PurgedKFold(
            n_splits=3, embargo="40D",
            prediction_times=pred.astype("M8[D]"), evaluation_times=ev.astype("M8[D]"),
        )
        for (train, test), (day_train, _) in zip(folds, days.split(X)):
            assert train.tolist() == day_train.tolist()
            assert_embargo_respected(train, test, pred, ev, embargo="40D")
        print("OK")
        """)
