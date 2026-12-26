"""End-to-end tests for the public ``parse_horizon`` entry point.

These tests treat ``purgedcv`` as an installed third-party library and
exercise its public surface the way a data scientist would write it. Two
flavors:

1. **User-story** — pytest functions using ``from purgedcv import parse_horizon``
   that walk through a realistic happy path plus a failure mode with a
   useful error message.
2. **Subprocess smoke** — spawns a fresh Python interpreter so we catch
   any import-time side effects or missed re-exports that the in-process
   tests would not see.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from collections.abc import Callable

import pandas as pd
import pytest

from purgedcv import parse_horizon


@pytest.mark.e2e
def test_user_story_typical_offset_strings() -> None:
    """User story: a researcher converts engineering-shorthand horizons to Timedeltas."""
    assert parse_horizon("2D") == pd.Timedelta(days=2)
    assert parse_horizon("6h") == pd.Timedelta(hours=6)
    assert parse_horizon("30min") == pd.Timedelta(minutes=30)
    assert parse_horizon("1W") == pd.Timedelta(weeks=1)


@pytest.mark.e2e
def test_user_story_existing_timedelta_passes_through() -> None:
    """User story: code that already has ``pd.Timedelta`` objects shouldn't need to convert."""
    horizon = pd.Timedelta(hours=12)
    assert parse_horizon(horizon) is horizon or parse_horizon(horizon) == horizon


@pytest.mark.e2e
def test_user_story_calendar_ambiguous_input_is_rejected_with_useful_message() -> None:
    """User story: a researcher accidentally passes 'M' for 'month'.

    They should get a clear error explaining the issue, not a silent
    miscoercion to '1 minute' or similar.
    """
    with pytest.raises(ValueError) as exc_info:
        parse_horizon("M")
    message = str(exc_info.value).lower()
    assert "ambiguous" in message, f"error should mention ambiguity, got: {message}"
    assert "'m'" in message


@pytest.mark.e2e
def test_user_story_month_start_with_count_is_not_read_as_milliseconds(
    run_fresh: Callable[[str], None],
) -> None:
    """User story: a researcher writes ``purge_horizon="1MS"`` for one month
    start. pandas reads ``MS`` after a count as milliseconds, so the splitter
    must refuse it instead of purging for one millisecond."""
    run_fresh("""\
        import pandas as pd
        import pytest
        from purgedcv import PurgedKFold, parse_horizon

        times = pd.Series(pd.date_range("2024-01-01", periods=6, freq="D"))
        for value in ("1MS", "2MS", "1M", "2Y"):
            with pytest.raises(ValueError, match="calendar-ambiguous"):
                PurgedKFold(
                    n_splits=3, prediction_times=times, evaluation_times=times,
                    purge_horizon=value,
                )
        assert parse_horizon("1ms").total_seconds() == 0.001
        print("OK")
        """)


@pytest.mark.e2e
@pytest.mark.parametrize(
    "missing",
    [
        '"NaT"',
        'np.timedelta64("NaT", "ns")',
        "pd.NaT",
        'float("nan")',
        "pd.NA",
        'np.datetime64("NaT", "ns")',
    ],
)
def test_user_story_missing_horizon_raises_value_error_everywhere(
    run_fresh: Callable[[str], None], missing: str
) -> None:
    """User story: a missing horizon reaches a splitter or a diagnostic. Every
    form of NaT gives the same ``ValueError``, so one ``except`` clause works."""
    run_fresh(f"""\
        import numpy as np
        import pandas as pd
        import pytest
        from purgedcv import PurgedKFold, apply_embargo
        from purgedcv.diagnostics import compute_overlap_fraction

        times = pd.Series(pd.date_range("2024-01-01", periods=6, freq="D"))
        with pytest.raises(ValueError, match="non-missing"):
            PurgedKFold(
                n_splits=3, prediction_times=times, evaluation_times=times,
                purge_horizon={missing},
            )
        with pytest.raises(ValueError, match="non-missing"):
            compute_overlap_fraction(
                np.array([0, 1]), np.array([3, 4]), times, times, purge_horizon={missing}
            )
        with pytest.raises(ValueError, match="non-missing"):
            apply_embargo(np.array([0, 1]), np.array([3, 4]), times, times, embargo={missing})
        print("OK")
        """)


@pytest.mark.e2e
def test_subprocess_fresh_interpreter_can_use_parse_horizon() -> None:
    """A fresh Python interpreter that just imports the library can call
    ``parse_horizon`` and get the expected result, with no stderr noise."""
    snippet = textwrap.dedent("""\
        import pandas as pd
        from purgedcv import parse_horizon
        result = parse_horizon("3D")
        assert result == pd.Timedelta(days=3), f"got {result}"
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
