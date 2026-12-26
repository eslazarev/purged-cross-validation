"""Internal: embargo primitive (Domain D3).

See *Advances in Financial Machine Learning* (Lopez de Prado, Wiley 2018),
chapter 7 section 7.4.2.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from purgedcv._intervals import points_in_any_closed_interval
from purgedcv._time import HorizonLike, _coerce_and_validate_times, parse_horizon
from purgedcv._validation import _validate_integer, _validate_positional_indices

from ._typing import NDArrayAny, TimesLike

_FLOAT_NOISE_ULPS = 4
_INT64_MAX = int(np.iinfo(np.int64).max)
_ATTOSECONDS_PER_UNIT = {
    "W": 7 * 86_400 * 10**18,
    "D": 86_400 * 10**18,
    "h": 3_600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}
# pandas 3.0 raises OverflowError for an out-of-range window end, and
# pandas 3.1 raises OutOfBoundsDatetime or OutOfBoundsTimedelta instead.
_OVERFLOW_ERRORS = (OverflowError, pd.errors.OutOfBoundsDatetime, pd.errors.OutOfBoundsTimedelta)


def _validate_embargo_modes(
    embargo: HorizonLike | None,
    embargo_observations: int | None,
    embargo_fraction: float | None,
) -> tuple[pd.Timedelta | None, int | None, float | None]:
    """Validate the three mutually-exclusive embargo modes."""
    supplied = sum(value is not None for value in (embargo, embargo_observations, embargo_fraction))
    if supplied > 1:
        raise ValueError(
            "embargo, embargo_observations, and embargo_fraction are mutually exclusive; "
            "supply at most one."
        )

    duration = parse_horizon(embargo) if embargo is not None else None
    observations = (
        _validate_integer("embargo_observations", embargo_observations, minimum=0)
        if embargo_observations is not None
        else None
    )
    fraction: float | None = None
    if embargo_fraction is not None:
        if isinstance(embargo_fraction, bool) or not isinstance(
            embargo_fraction, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                "embargo_fraction must be a real number in [0, 1], got "
                f"{type(embargo_fraction).__name__}."
            )
        fraction = float(embargo_fraction)
        if not np.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            raise ValueError(f"embargo_fraction must be in [0, 1], got {embargo_fraction}.")
    return duration, observations, fraction


def _positional_embargo_mask(
    train_idx: NDArrayAny,
    test_idx: NDArrayAny,
    embargo_observations: int,
) -> NDArrayAny:
    """Return a mask for train rows in the post-test positional windows."""
    if embargo_observations == 0 or len(train_idx) == 0 or len(test_idx) == 0:
        return np.zeros(len(train_idx), dtype=bool)

    sorted_test = np.sort(test_idx)
    run_ends = sorted_test[np.r_[np.diff(sorted_test) > 1, True]]
    in_embargo = np.zeros(len(train_idx), dtype=bool)
    for run_end in run_ends:
        in_embargo |= (train_idx > run_end) & (train_idx <= int(run_end) + embargo_observations)
    return in_embargo


def apply_embargo(
    train_idx: NDArrayAny,
    test_idx: NDArrayAny,
    prediction_times: TimesLike,
    evaluation_times: TimesLike,
    embargo: HorizonLike | None = None,
    *,
    embargo_observations: int | None = None,
    embargo_fraction: float | None = None,
) -> NDArrayAny:
    """Drop training rows inside a post-test embargo window.

    Choose at most one embargo mode:

    - ``embargo`` uses a wall-clock duration and drops rows whose
      ``prediction_time`` falls inside any closed window
      ``[test_evaluation_time, test_evaluation_time + embargo]``;
    - ``embargo_observations`` drops that many row positions immediately
      after each contiguous test block;
    - ``embargo_fraction`` drops ``floor(n_samples * fraction)`` row positions
      after each contiguous test block.

    Embargo is asymmetric: only rows after a test boundary are dropped.
    ``embargo == 0``, ``embargo_observations == 0``, and a fractional mode
    that rounds to zero are identities.

    Args:
        train_idx: positional indices of training rows.
        test_idx: positional indices of test rows.
        prediction_times: prediction times for all rows.
        evaluation_times: evaluation times for all rows.
        embargo: post-test embargo duration.
        embargo_observations: number of row positions to drop after each
            contiguous test block.
        embargo_fraction: fraction of the full dataset to drop after each
            contiguous test block. Must be between 0 and 1 inclusive; the
            observation count is rounded down.

    Returns:
        The subset of ``train_idx`` outside the post-test embargo windows.
        Input ordering and dtype are preserved.

    Examples:
        >>> import numpy as np
        >>> import pandas as pd
        >>> from purgedcv import apply_embargo
        >>> pred = pd.Series(pd.date_range("2024-01-01", periods=20, freq="D"))
        >>> evalu = pred + pd.Timedelta(days=1)
        >>> train_idx = np.array([11, 12, 13, 14])
        >>> test_idx = np.arange(5, 10)
        >>> apply_embargo(train_idx, test_idx, pred, evalu, pd.Timedelta(days=1))
        array([12, 13, 14])
    """
    duration, observations, fraction = _validate_embargo_modes(
        embargo, embargo_observations, embargo_fraction
    )
    prediction_times, evaluation_times = _coerce_and_validate_times(
        prediction_times, evaluation_times, require_monotonic=False
    )
    n_samples = len(prediction_times)
    train_idx = _validate_positional_indices("train_idx", train_idx, n_samples=n_samples)
    test_idx = _validate_positional_indices("test_idx", test_idx, n_samples=n_samples)
    return _embargo_indices(
        train_idx,
        test_idx,
        prediction_times,
        evaluation_times,
        duration=duration,
        observations=observations,
        fraction=fraction,
    )


def _embargo_indices(
    train_idx: NDArrayAny,
    test_idx: NDArrayAny,
    prediction_times: NDArrayAny,
    evaluation_times: NDArrayAny,
    *,
    duration: pd.Timedelta | None,
    observations: int | None,
    fraction: float | None,
) -> NDArrayAny:
    """Embargo core for inputs that [`apply_embargo`][purgedcv.apply_embargo] already validated.

    Exactly one of ``duration``, ``observations`` and ``fraction`` may be
    set, or none of them. The splitters call this once per fold.
    """
    n_samples = len(prediction_times)
    if len(train_idx) == 0 or len(test_idx) == 0:
        return np.asarray(train_idx)
    if duration is None and observations is None and fraction is None:
        return np.asarray(train_idx)

    if fraction is not None:
        observations = _fraction_embargo_rows(n_samples, fraction)
    if observations is not None:
        in_embargo = _positional_embargo_mask(train_idx, test_idx, observations)
        kept: NDArrayAny = train_idx[~in_embargo]
        return kept

    if duration == pd.Timedelta(0):
        return np.asarray(train_idx)
    if duration is None:  # pragma: no cover - exhaustive mode validation above
        raise RuntimeError("embargo mode was not resolved")

    train_pred = prediction_times[train_idx]
    embargo_starts = evaluation_times[test_idx]
    embargo_ends = _embargo_window_ends(embargo_starts, duration)
    in_embargo = points_in_any_closed_interval(train_pred, embargo_starts, embargo_ends)
    kept_by_time: NDArrayAny = train_idx[~in_embargo]
    return kept_by_time


def _fraction_embargo_rows(n_samples: int, fraction: float) -> int:
    """Return ``floor(n_samples * fraction)``, the documented row count.

    The binary product can land just below a whole number
    (``100 * 0.29 == 28.999999999999996``), and a plain floor would then
    embargo one row fewer than the user asked for.
    """
    product = n_samples * fraction
    above = math.ceil(product)
    # The rounding error of the product is a few ulps, so only a product
    # that close below a whole number counts as that number.
    if above - product <= _FLOAT_NOISE_ULPS * math.ulp(product):
        return above
    return math.floor(product)


def _embargo_window_ends(starts: NDArrayAny, duration: pd.Timedelta) -> NDArrayAny:
    """Return ``starts + duration``, capped at the latest time the dtype can hold.

    A window that would run past that time ends there instead of raising:
    no prediction time can lie beyond it anyway.
    """
    try:
        ends: NDArrayAny = starts + duration
        return ends
    except _OVERFLOW_ERRORS:
        return _capped_window_ends(starts, duration)


def _capped_window_ends(starts: NDArrayAny, duration: pd.Timedelta) -> NDArrayAny:
    """Add ``duration`` in the integer ticks of the dtype of ``starts``, capped at its maximum.

    The sum stays in the unit of ``starts``: subtracting a nanosecond
    ``pd.Timedelta`` from the latest ``datetime64[s]`` time would cast it to
    nanoseconds first, and that cast overflows. Working on native-endian
    ticks also keeps a big-endian dtype from reading the cap as 1969.
    The dtype kind stays the same, so timedelta times get timedelta ends.
    """
    unit, count = np.datetime_data(starts.dtype)
    if starts.dtype.kind == "M" and unit in ("Y", "M"):
        # Months and years have no fixed tick length, so add in whole days.
        starts = starts.astype("M8[D]")
        unit, count = "D", 1
    native = np.dtype(f"{starts.dtype.kind}8[{count}{unit}]")
    ticks = starts.astype(native).view(np.int64)
    # Round the duration up to whole ticks: prediction times can be finer
    # than this dtype, and a shorter window would keep a row inside it.
    remaining = -(-_duration_attoseconds(duration) // (_ATTOSECONDS_PER_UNIT[unit] * count))
    while remaining > 0 and (ticks < _INT64_MAX).any():
        step = min(remaining, _INT64_MAX)
        ticks = np.where(ticks <= _INT64_MAX - step, ticks + step, _INT64_MAX)
        remaining -= step
    capped: NDArrayAny = ticks.view(native)
    return capped


def _duration_attoseconds(duration: pd.Timedelta) -> int:
    """Return ``duration`` as an exact count of attoseconds."""
    step = duration.to_timedelta64()
    unit, count = np.datetime_data(step.dtype)
    return int(step.view(np.int64)) * _ATTOSECONDS_PER_UNIT[unit] * count
