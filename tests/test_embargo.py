"""Unit tests for purgedcv._embargo (Domain D3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from purgedcv._embargo import _capped_window_ends, _fraction_embargo_rows, apply_embargo
from purgedcv._typing import NDArrayAny


def _make_horizon_dataset(horizon_days: int = 1, n: int = 20) -> tuple[pd.Series, pd.Series]:
    pred = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))
    evalu = pred + pd.Timedelta(days=horizon_days)
    return pred, evalu


class TestApplyEmbargo:
    def test_zero_embargo_is_identity(self) -> None:
        pred, evalu = _make_horizon_dataset()
        train_idx = np.arange(20)
        test_idx = np.arange(5, 10)
        result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(0))
        np.testing.assert_array_equal(result, train_idx)

    def test_rejects_negative_embargo(self) -> None:
        pred, evalu = _make_horizon_dataset()
        with pytest.raises(ValueError, match="non-negative"):
            apply_embargo(
                np.arange(20),
                np.arange(5, 10),
                pred,
                evalu,
                embargo=pd.Timedelta(days=-1),
            )

    def test_rejects_missing_embargo(self) -> None:
        pred, evalu = _make_horizon_dataset()
        with pytest.raises(ValueError, match="non-missing"):
            apply_embargo(
                np.arange(20),
                np.arange(5, 10),
                pred,
                evalu,
                embargo=pd.NaT,  # type: ignore[arg-type]
            )

    def test_drops_first_post_test_sample(self) -> None:
        """Closed window [eval_max, eval_max+embargo]. Test ends Jan 11
        (evalu[9]=Jan 11). embargo=1D -> cutoff Jan 12. Train row 11 has
        pred=Jan 12 -> in [Jan 11, Jan 12] -> dropped. Rows 12..14 (pred
        Jan 13..Jan 15) are past cutoff -> kept."""
        pred, evalu = _make_horizon_dataset()
        train_idx = np.arange(11, 15)
        test_idx = np.arange(5, 10)
        result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(days=1))
        np.testing.assert_array_equal(result, np.array([12, 13, 14]))

    def test_oversized_embargo_drops_all_post_test(self) -> None:
        pred, evalu = _make_horizon_dataset()
        train_idx = np.arange(11, 20)
        test_idx = np.arange(5, 10)
        result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(days=1000))
        assert result.size == 0

    def test_pre_test_train_never_dropped(self) -> None:
        """Embargo is asymmetric: rows with pred < eval_max are kept."""
        pred, evalu = _make_horizon_dataset()
        train_idx = np.array([0, 1, 2])
        test_idx = np.arange(10, 15)
        result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(days=1000))
        np.testing.assert_array_equal(result, train_idx)

    def test_preserves_dtype_and_order(self) -> None:
        pred, evalu = _make_horizon_dataset()
        train_idx = np.array([19, 18, 0], dtype=np.int64)
        test_idx = np.arange(5, 10)
        result = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(days=2))
        # All three rows survive (rows 18,19 are past cutoff Jan 13; row 0 is pre-test).
        np.testing.assert_array_equal(result, train_idx)
        assert result.dtype == np.int64

    def test_empty_train(self) -> None:
        pred, evalu = _make_horizon_dataset()
        result = apply_embargo(
            np.array([], dtype=int),
            np.arange(5, 10),
            pred,
            evalu,
            embargo=pd.Timedelta(days=1),
        )
        assert result.size == 0

    def test_empty_test_returns_input(self) -> None:
        pred, evalu = _make_horizon_dataset()
        train = np.arange(0, 10)
        result = apply_embargo(
            train, np.array([], dtype=int), pred, evalu, embargo=pd.Timedelta(days=1)
        )
        np.testing.assert_array_equal(result, train)

    def test_empty_python_lists_are_accepted(self) -> None:
        pred, evalu = _make_horizon_dataset()
        result = apply_embargo([], [], pred, evalu, embargo=pd.Timedelta(days=1))  # type: ignore[arg-type]
        assert result.size == 0
        assert result.dtype == np.int64

    @pytest.mark.parametrize(
        "test_idx",
        [
            np.array([-1]),
            np.array([20]),
            np.array([1.5]),
            np.array([[1, 2]]),
            np.array([False]),
            np.array([1, 1]),
        ],
    )
    def test_rejects_invalid_positional_indices(self, test_idx: NDArrayAny) -> None:
        pred, evalu = _make_horizon_dataset()
        with pytest.raises((TypeError, ValueError)):
            apply_embargo(np.array([0]), test_idx, pred, evalu, embargo=pd.Timedelta(days=1))

    def test_rejects_malformed_times_on_direct_call(self) -> None:
        pred = pd.Series(["2024-01-01", "2024-01-02"])
        evalu = pd.Series(["2024-01-02", "2024-01-03"])
        with pytest.raises(ValueError, match="datetime-like"):
            apply_embargo(np.array([0]), np.array([1]), pred, evalu, embargo=pd.Timedelta(days=1))

    def test_embargoed_train_passes_diagnostic(self) -> None:
        """Output of apply_embargo must satisfy assert_embargo_respected."""
        from purgedcv.diagnostics import assert_embargo_respected

        pred, evalu = _make_horizon_dataset()
        train_idx = np.arange(0, 20)
        test_idx = np.arange(5, 10)
        emb = pd.Timedelta(days=3)
        embargoed = apply_embargo(train_idx, test_idx, pred, evalu, embargo=emb)
        assert_embargo_respected(embargoed, test_idx, pred, evalu, embargo=emb)

    def test_disjoint_test_blocks_embargo_each_local_post_test_window(self) -> None:
        """Embargo must apply after every non-contiguous test block, not
        only after the final test row."""
        pred, evalu = _make_horizon_dataset(horizon_days=1, n=12)
        train_idx = np.array([3, 4, 5, 6, 7, 8])
        test_idx = np.array([0, 1, 2, 9, 10, 11])

        result = apply_embargo(
            train_idx,
            test_idx,
            pred,
            evalu,
            embargo=pd.Timedelta(days=1),
        )

        # Test rows 0..2 embargo prediction times through Jan 5, so rows
        # 3 and 4 are removed even though they are far before the final
        # test block.
        expected = np.array([5, 6, 7, 8])
        np.testing.assert_array_equal(result, expected)


class TestApplyPositionalEmbargo:
    def test_observation_count_drops_exact_post_test_rows(self) -> None:
        pred, evalu = _make_horizon_dataset()
        train_idx = np.concatenate([np.arange(0, 5), np.arange(10, 20)])

        result = apply_embargo(
            train_idx,
            np.arange(5, 10),
            pred,
            evalu,
            embargo_observations=3,
        )

        np.testing.assert_array_equal(result, np.concatenate([np.arange(0, 5), np.arange(13, 20)]))

    def test_fraction_uses_full_dataset_size_and_rounds_down(self) -> None:
        pred, evalu = _make_horizon_dataset(n=20)
        train_idx = np.concatenate([np.arange(0, 5), np.arange(10, 20)])

        result = apply_embargo(
            train_idx,
            np.arange(5, 10),
            pred,
            evalu,
            embargo_fraction=0.19,
        )

        # floor(20 * 0.19) == 3
        np.testing.assert_array_equal(result, np.concatenate([np.arange(0, 5), np.arange(13, 20)]))

    def test_disjoint_test_blocks_each_get_a_positional_window(self) -> None:
        pred, evalu = _make_horizon_dataset(n=15)
        train_idx = np.array([3, 4, 5, 6, 7, 8, 12, 13, 14])
        test_idx = np.array([0, 1, 2, 9, 10, 11])

        result = apply_embargo(
            train_idx,
            test_idx,
            pred,
            evalu,
            embargo_observations=2,
        )

        np.testing.assert_array_equal(result, np.array([5, 6, 7, 8, 14]))

    def test_preserves_unsorted_train_order_and_dtype(self) -> None:
        pred, evalu = _make_horizon_dataset()
        train_idx = np.array([15, 11, 2, 10, 14], dtype=np.int32)

        result = apply_embargo(
            train_idx,
            np.arange(5, 10),
            pred,
            evalu,
            embargo_observations=2,
        )

        np.testing.assert_array_equal(result, np.array([15, 2, 14], dtype=np.int32))
        assert result.dtype == np.int32

    @pytest.mark.parametrize(
        ("kwargs", "error", "message"),
        [
            ({"embargo_observations": -1}, ValueError, "at least 0"),
            ({"embargo_observations": 1.5}, TypeError, "integer"),
            ({"embargo_observations": True}, TypeError, "integer"),
            ({"embargo_fraction": -0.01}, ValueError, r"\[0, 1\]"),
            ({"embargo_fraction": 1.01}, ValueError, r"\[0, 1\]"),
            ({"embargo_fraction": float("nan")}, ValueError, r"\[0, 1\]"),
            ({"embargo_fraction": "0.1"}, TypeError, "real number"),
            ({"embargo_fraction": True}, TypeError, "real number"),
        ],
    )
    def test_rejects_invalid_positional_configuration(
        self,
        kwargs: dict[str, object],
        error: type[Exception],
        message: str,
    ) -> None:
        pred, evalu = _make_horizon_dataset()
        with pytest.raises(error, match=message):
            apply_embargo(
                np.arange(10, 20),
                np.arange(5, 10),
                pred,
                evalu,
                **kwargs,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"embargo": "1D", "embargo_observations": 1},
            {"embargo": "1D", "embargo_fraction": 0.1},
            {"embargo_observations": 1, "embargo_fraction": 0.1},
        ],
    )
    def test_embargo_modes_are_mutually_exclusive(self, kwargs: dict[str, object]) -> None:
        pred, evalu = _make_horizon_dataset()
        with pytest.raises(ValueError, match="mutually exclusive"):
            apply_embargo(
                np.arange(10, 20),
                np.arange(5, 10),
                pred,
                evalu,
                **kwargs,  # type: ignore[arg-type]
            )


def test_apply_embargo_numpy_matches_pandas() -> None:
    from purgedcv import apply_embargo

    pred_pd = pd.Series(pd.date_range("2024-01-01", periods=20, freq="D"))
    evalu_pd = pred_pd + pd.Timedelta(days=1)
    train_idx = np.array([11, 12, 13, 14])
    test_idx = np.arange(5, 10)
    out_pd = apply_embargo(train_idx, test_idx, pred_pd, evalu_pd, pd.Timedelta(days=1))
    out_np = apply_embargo(
        train_idx, test_idx, pred_pd.to_numpy(), evalu_pd.to_numpy(), pd.Timedelta(days=1)
    )
    np.testing.assert_array_equal(out_pd, out_np)


@pytest.mark.parametrize(
    ("n", "fraction", "expected_rows"), [(100, 0.29, 29), (100, 0.57, 57), (20, 0.19, 3)]
)
def test_fraction_floor_ignores_float_noise(n: int, fraction: float, expected_rows: int) -> None:
    """``100 * 0.29 == 28.999999999999996`` and ``100 * 0.57 == 56.99999999999999``.

    The documented floor is still 29 and 57.
    """
    pred, evalu = _make_horizon_dataset(horizon_days=0, n=n)
    result = apply_embargo(np.arange(1, n), np.array([0]), pred, evalu, embargo_fraction=fraction)
    assert result[0] == 1 + expected_rows


def test_duration_window_past_latest_timestamp_is_capped() -> None:
    """A window that runs past ``pd.Timestamp.max`` ends there, without OverflowError."""
    times = pd.Series([pd.Timestamp.max - pd.Timedelta(days=d) for d in (2, 1, 0)])
    result = apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="3D")
    assert result.size == 0
    kept = apply_embargo(np.array([0, 1]), np.array([2]), times, times, embargo="3D")
    np.testing.assert_array_equal(kept, [0, 1])


def test_capped_windows_keep_windows_that_fit() -> None:
    """Only the window that overflows is capped; an earlier test row keeps its own end."""
    days = (10, 9, 5, 1, 0)
    times = pd.Series([pd.Timestamp.max - pd.Timedelta(days=d) for d in days])
    kept = apply_embargo(np.array([1, 2, 3]), np.array([0, 4]), times, times, embargo="3D")
    np.testing.assert_array_equal(kept, [2, 3])


@pytest.mark.parametrize(
    ("n", "fraction", "expected_rows"),
    [(1_000_000, 0.5 - 1e-10, 499_999), (2_000_000_003, 0.5, 1_000_000_001)],
)
def test_fraction_floor_of_large_products(n: int, fraction: float, expected_rows: int) -> None:
    """A product well above float noise below a whole number keeps its floor."""
    assert _fraction_embargo_rows(n, fraction) == expected_rows


@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_capped_windows_in_coarse_units(unit: str) -> None:
    """Near the int64 limit of a coarse unit, pandas cannot cast to nanoseconds.

    The window ends in the unit of the input instead of raising
    ``OutOfBoundsDatetime``.
    """
    latest = np.iinfo(np.int64).max
    times = np.array([latest - 10, latest - 5, latest - 1], dtype=f"datetime64[{unit}]")
    assert apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="3D").size == 0
    kept = apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="1ns")
    np.testing.assert_array_equal(kept, [1, 2])
    kept = apply_embargo(np.array([0, 1]), np.array([2]), times, times, embargo="3D")
    np.testing.assert_array_equal(kept, [0, 1])


def test_capped_windows_for_big_endian_times() -> None:
    """A big-endian dtype must not read the capped end as a date in 1969."""
    native = pd.Series([pd.Timestamp.max - pd.Timedelta(days=d) for d in (2, 1, 0)]).to_numpy()
    times = native.astype(">M8[ns]")
    assert apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="3D").size == 0


@pytest.mark.parametrize("dtype", ["m8[ns]", ">m8[ns]", "m8[s]"])
def test_capped_windows_for_timedelta_times(dtype: str) -> None:
    """Timedelta times near the int64 limit get timedelta window ends, not a type error."""
    latest = np.iinfo(np.int64).max
    times = np.array([latest - 30, latest - 20, latest - 10, latest - 5]).astype("m8[ns]")
    times = times.astype(dtype) if dtype.endswith("[ns]") else times.view(dtype)
    kept = apply_embargo(np.array([0, 2, 3]), np.array([1]), times, times, embargo="1D")
    np.testing.assert_array_equal(kept, [0])


def test_ordinary_timedelta_times_match_the_plain_window() -> None:
    """Away from the limit, the capped ends equal ``starts + duration``."""
    starts = pd.to_timedelta(np.arange(5), unit="D").to_numpy()
    duration = pd.Timedelta("36h")
    capped = _capped_window_ends(starts, duration)
    assert capped.dtype == starts.dtype
    np.testing.assert_array_equal(capped, starts + duration)
    times = pd.Series(pd.to_timedelta(np.arange(6), unit="D"))
    kept = apply_embargo(np.array([0, 2, 3, 4, 5]), np.array([1]), times, times, embargo="36h")
    np.testing.assert_array_equal(kept, [0, 3, 4, 5])


def test_nanosecond_embargo_on_earliest_second_times_rounds_up() -> None:
    """A sub-second embargo on very early second times ends one second later.

    pandas 3.1 raises for these times, so the window end is computed in
    seconds. Rounding the embargo up embargoes row 1, which is safe.
    """
    earliest = -(2**62)
    times = np.array([earliest, earliest + 1, earliest + 2], dtype="datetime64[s]")
    kept = apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="1ns")
    np.testing.assert_array_equal(kept, [2])
    assert apply_embargo(np.array([1, 2]), np.array([0]), times, times, embargo="2s").size == 0


def test_capped_window_keeps_no_finer_prediction_time_inside_the_embargo() -> None:
    """Row 2 at 2.4 s lies inside the 1.5 s embargo after the test end at 1 s."""
    evaluation = np.array(
        [
            "1500-01-01T00:00:00",
            "1500-01-01T00:00:01",
            "1500-01-01T00:00:03",
            "1500-01-01T00:00:04",
        ],
        dtype="datetime64[s]",
    )
    prediction = np.array(
        [
            "1500-01-01T00:00:00.000",
            "1500-01-01T00:00:00.500",
            "1500-01-01T00:00:02.400",
            "1500-01-01T00:00:03.500",
        ],
        dtype="datetime64[ms]",
    )
    embargo = pd.Timedelta("1.5s").as_unit("ns")
    kept = apply_embargo(np.array([2, 3]), np.array([1]), prediction, evaluation, embargo=embargo)
    np.testing.assert_array_equal(kept, [3])


def test_capped_window_ends_add_whole_days_to_month_times() -> None:
    """Month and year times have no fixed tick, so the cap works in days."""
    months = np.array(["2020-01", "2020-02"], dtype="datetime64[M]")
    ends = _capped_window_ends(months, pd.Timedelta("40D"))
    np.testing.assert_array_equal(ends, np.array(["2020-02-10", "2020-03-12"], dtype="M8[D]"))


@pytest.mark.parametrize("unit", ["M", "Y"])
def test_duration_embargo_on_month_and_year_times_matches_day_times(unit: str) -> None:
    """``datetime64[M]`` and ``[Y]`` times embargo the same rows as the same days."""
    prediction = np.arange(24).astype(f"M8[{unit}]")
    evaluation = prediction + np.array(1, dtype=f"m8[{unit}]")
    train, test = np.arange(12, 24), np.arange(6, 12)
    kept = apply_embargo(train, test, prediction, evaluation, embargo="40D")
    as_days = apply_embargo(
        train, test, prediction.astype("M8[D]"), evaluation.astype("M8[D]"), embargo="40D"
    )
    np.testing.assert_array_equal(kept, as_days)
    assert kept.size < train.size
