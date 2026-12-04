"""End-to-end tests for ``validate_times``.

User stories:
- A researcher prepares prediction/evaluation time arrays for their splitter
  and wants a single up-front check that catches the common mistakes.
- The error message must point at the offending row, not just say
  "invalid input", so the researcher can fix their data quickly.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from purgedcv import purge, validate_times


@pytest.mark.e2e
def test_user_story_well_formed_data_passes_silently() -> None:
    """A standard daily-cadence dataset with 24h horizons validates clean."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    evalu = pred + pd.Timedelta(days=1)
    validate_times(pred, evalu)


@pytest.mark.e2e
def test_user_story_length_mismatch_reported() -> None:
    """The researcher's labels Series got truncated by accident."""
    pred = pd.Series(pd.date_range("2024-01-01", periods=10, freq="D"))
    evalu = pd.Series(pd.date_range("2024-01-02", periods=9, freq="D"))
    with pytest.raises(ValueError, match="length"):
        validate_times(pred, evalu)


@pytest.mark.e2e
def test_user_story_inverted_horizon_at_specific_row_reported() -> None:
    """A row where the evaluation time landed BEFORE the prediction time —
    common when a researcher subtracts instead of adding a horizon."""
    pred = pd.Series(pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-10"]))
    evalu = pd.Series(pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-09"]))
    with pytest.raises(ValueError) as exc_info:
        validate_times(pred, evalu)
    message = str(exc_info.value)
    assert "index 2" in message
    assert "2024-01-09" in message
    assert "2024-01-10" in message


@pytest.mark.e2e
def test_user_story_nat_values_rejected() -> None:
    pred = pd.Series([pd.Timestamp("2024-01-01"), pd.NaT, pd.Timestamp("2024-01-03")])
    evalu = pd.Series(
        [pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    )
    with pytest.raises(ValueError, match="NaT"):
        validate_times(pred, evalu)


@pytest.mark.e2e
def test_user_story_mixed_timezone_awareness_rejected() -> None:
    """Mixing tz-aware prediction_times with tz-naive evaluation_times would
    shift label horizons by the UTC offset and hide temporal leakage."""
    from purgedcv import PurgedKFold

    pred = pd.date_range("2024-01-01", periods=10, freq="D", tz="America/New_York")
    evalu = pd.date_range("2024-01-02 02:00", periods=10, freq="D")
    with pytest.raises(ValueError, match="timezone"):
        validate_times(pred, evalu)
    with pytest.raises(ValueError, match="timezone"):
        PurgedKFold(2, prediction_times=pred, evaluation_times=evalu)


@pytest.mark.e2e
@pytest.mark.parametrize("chunked", [False, True], ids=["array", "chunked-array"])
@pytest.mark.parametrize("encoded", [False, True], ids=["plain", "dictionary"])
def test_purge_checks_arrow_timezone_before_numpy_conversion(chunked: bool, encoded: bool) -> None:
    pa = pytest.importorskip("pyarrow")
    zone = "America/New_York"
    pred = pa.array(pd.DatetimeIndex(["2024-01-01 09:00", "2024-01-01 12:00"], tz=zone))
    if encoded:
        pred = pred.dictionary_encode()
    if chunked:
        pred = pa.chunked_array([pred.slice(0, 1), pred.slice(1)])
    ends = pd.DatetimeIndex(["2024-01-01 16:00", "2024-01-01 20:00"])
    train, test = np.array([0]), np.array([1])
    with pytest.raises(ValueError, match="timezone"):
        purge(train, test, pred, ends.to_numpy())
    utc = pd.DatetimeIndex(["2024-01-01 14:00", "2024-01-01 17:00"], tz="UTC")
    validate_times(pred, utc)
    validate_times(utc, pred)
    assert purge(train, test, pred, ends.tz_localize(zone).tz_convert("UTC")).size == 0


@pytest.mark.e2e
def test_dictionary_encoded_arrow_null_keeps_its_position() -> None:
    pa = pytest.importorskip("pyarrow")
    times = pa.array([0, 1, None], type=pa.timestamp("us", tz="UTC")).dictionary_encode()
    chunked = pa.chunked_array([times.slice(0, 2), times.slice(2)])
    with pytest.raises(ValueError, match="NaT"):
        validate_times(chunked, chunked)


@pytest.mark.e2e
def test_repeated_local_hour_with_two_utc_offsets() -> None:
    pred = [
        datetime.fromisoformat("2024-11-03T01:30:00-04:00"),
        datetime.fromisoformat("2024-11-03T01:30:00-05:00"),
    ]
    utc = pd.DatetimeIndex(["2024-11-03 05:30", "2024-11-03 06:30"], tz="UTC")
    validate_times(pred, utc)
    validate_times(utc, pred)
    with pytest.raises(ValueError, match=r"dtype|timezone"):
        validate_times([pred[0], pred[1].replace(tzinfo=None)], utc, require_monotonic=False)


@pytest.mark.e2e
def test_purge_uses_second_occurrence_of_repeated_local_hour() -> None:
    first = datetime(2024, 11, 3, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    # Repeated labels exercise pandas' datetime cache. The second 01:30 ends at 06:30 UTC.
    ends = [first] * 60 + [first.replace(fold=1), datetime(2024, 11, 4, tzinfo=UTC)]
    starts = pd.DatetimeIndex(
        ["2024-11-03 05:00"] * 60 + ["2024-11-03 05:15", "2024-11-03 06:00"], tz="UTC"
    )
    assert purge(np.array([60]), np.array([61]), starts, ends).size == 0


@pytest.mark.e2e
def test_subprocess_fresh_interpreter_validate_clean_path() -> None:
    snippet = textwrap.dedent("""\
        import pandas as pd
        from purgedcv import validate_times
        pred = pd.Series(pd.date_range("2024-01-01", periods=5, freq="D"))
        evalu = pred + pd.Timedelta(hours=12)
        validate_times(pred, evalu)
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
