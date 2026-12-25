"""Unit tests for per-path backtest metrics (D6 helper)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from purgedcv import default_backtest_metrics, path_metrics


class TestDefaultBacktestMetrics:
    def test_known_values(self) -> None:
        m = default_backtest_metrics(np.array([0.01, -0.02, 0.03, 0.0]))
        assert m["total_return"] == pytest.approx(0.02)
        # equity = [0.01, -0.01, 0.02, 0.02]; trough at -0.01 from peak 0.01.
        assert m["max_drawdown"] == pytest.approx(0.02)
        assert m["calmar"] == pytest.approx(0.02 / 0.02)

    def test_sharpe_matches_mean_over_std(self) -> None:
        r = np.array([0.01, 0.02, -0.01, 0.03])
        m = default_backtest_metrics(r)
        assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1))

    def test_annualisation_scales_sharpe(self) -> None:
        r = np.array([0.01, 0.02, -0.01, 0.03, 0.005, -0.002])
        per_bar = default_backtest_metrics(r)["sharpe"]
        annual = default_backtest_metrics(r, bars_per_year=252)["sharpe"]
        assert annual == pytest.approx(per_bar * np.sqrt(252))

    def test_nan_entries_dropped(self) -> None:
        clean = default_backtest_metrics(np.array([0.01, 0.02, 0.03]))
        withnan = default_backtest_metrics(np.array([0.01, np.nan, 0.02, 0.03]))
        # Dropping the NaN leaves [0.01, 0.02, 0.03]; same as clean's tail.
        assert withnan["total_return"] == pytest.approx(0.06)
        assert clean["total_return"] == pytest.approx(0.06)

    def test_too_few_finite_values_is_all_nan(self) -> None:
        m = default_backtest_metrics(np.array([np.nan, 0.01]))
        assert all(np.isnan(v) for v in m.values())

    def test_monotone_increasing_path_has_no_drawdown(self) -> None:
        m = default_backtest_metrics(np.array([0.01, 0.01, 0.01, 0.01]))
        assert m["max_drawdown"] == 0.0
        assert np.isnan(m["calmar"])  # division by zero drawdown -> nan

    def test_drawdown_counts_opening_loss(self) -> None:
        """A path that opens with a loss has a drawdown from the pre-trade
        zero peak; without seeding equity at 0 it would report none."""
        m = default_backtest_metrics(np.array([-0.1, 0.05]))
        assert m["max_drawdown"] == pytest.approx(0.1)

    def test_all_loss_path_drawdown_is_total_loss(self) -> None:
        m = default_backtest_metrics(np.array([-0.02, -0.03]))
        assert m["max_drawdown"] == pytest.approx(0.05)
        assert m["total_return"] == pytest.approx(-0.05)

    def test_rejects_non_positive_bars_per_year(self) -> None:
        for bad in (-252, 0):
            with pytest.raises(ValueError, match="bars_per_year"):
                default_backtest_metrics(np.array([0.01, -0.02, 0.03]), bars_per_year=bad)

    def test_rejects_non_finite_bars_per_year(self) -> None:
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError, match="bars_per_year"):
                default_backtest_metrics(
                    np.array([0.01, -0.02, 0.03]),
                    bars_per_year=bad,  # type: ignore[arg-type]
                )

    def test_rejects_bool_bars_per_year(self) -> None:
        with pytest.raises(ValueError, match="bool"):
            default_backtest_metrics(np.array([0.01, -0.02, 0.03]), bars_per_year=True)

    def test_rejects_non_scalar_bars_per_year(self) -> None:
        """A string or an array must raise the package message, not a leaked
        numpy TypeError or ambiguous-truth ValueError."""
        path = np.array([0.01, -0.02, 0.03])
        for bad in ("252", np.array([252, 253]), np.array([252])):
            with pytest.raises(ValueError, match="bars_per_year must be a positive finite number"):
                default_backtest_metrics(path, bars_per_year=bad)  # type: ignore[arg-type]


class TestPathMetrics:
    def test_dataframe_shape_and_columns(self) -> None:
        paths = np.array([[0.01, -0.02, 0.03, 0.0], [0.0, 0.01, 0.01, 0.01]])
        df = path_metrics(paths)
        assert isinstance(df, pd.DataFrame)
        assert df.shape == (2, 4)
        assert list(df.columns) == ["sharpe", "calmar", "max_drawdown", "total_return"]
        assert df.index.name == "path"

    def test_rows_match_elementwise_default(self) -> None:
        rng = np.random.default_rng(0)
        paths = rng.standard_normal((5, 50)) * 0.01
        df = path_metrics(paths, bars_per_year=252)
        for i in range(paths.shape[0]):
            expected = default_backtest_metrics(paths[i], bars_per_year=252)
            assert df.iloc[i]["sharpe"] == pytest.approx(expected["sharpe"])
            assert df.iloc[i]["total_return"] == pytest.approx(expected["total_return"])

    def test_custom_metric_fn(self) -> None:
        paths = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        df = path_metrics(paths, metric_fn=lambda p: {"mean": float(np.mean(p))})
        assert list(df.columns) == ["mean"]
        assert df["mean"].tolist() == [2.0, 5.0]

    def test_rejects_non_2d(self) -> None:
        with pytest.raises(ValueError, match="2-D"):
            path_metrics(np.zeros(10))

    def test_handles_nan_rows_from_collapsed_folds(self) -> None:
        """A path that is entirely NaN (a fold that never fit) yields NaN
        metrics rather than raising."""
        paths = np.array([[0.01, 0.02, 0.03], [np.nan, np.nan, np.nan]])
        df = path_metrics(paths)
        assert np.isnan(df.iloc[1]["sharpe"])
        assert not np.isnan(df.iloc[0]["sharpe"])


def test_flat_path_reports_positive_zero_drawdown() -> None:
    m = default_backtest_metrics(np.array([0.01, 0.02]))
    assert m["max_drawdown"] == 0.0
    assert not np.signbit(m["max_drawdown"])


def test_constant_path_has_nan_sharpe() -> None:
    """A float std of about 1e-17 must not turn into a Sharpe ratio near 1e16."""
    assert np.isnan(default_backtest_metrics(np.full(3, 0.1))["sharpe"])
    assert np.isnan(default_backtest_metrics(np.zeros(5))["sharpe"])


@pytest.mark.parametrize("shape", [(1, 4), (4, 1)])
def test_single_row_or_column_is_one_path(shape: tuple[int, int]) -> None:
    path = np.array([0.01, -0.02, 0.03, 0.0])
    assert default_backtest_metrics(path.reshape(shape)) == default_backtest_metrics(path)


def test_rejects_matrix_of_paths() -> None:
    """Flattening ``(n_paths, n_obs)`` would score several paths as one."""
    with pytest.raises(ValueError, match=r"1-D series, got shape \(2, 2\)"):
        default_backtest_metrics(np.array([[0.01, 0.02], [-0.03, 0.01]]))


def test_tiny_real_spread_has_a_sharpe_ratio() -> None:
    """A spread of 1e-10 is far above float noise, so the path is not constant."""
    sharpe = default_backtest_metrics(np.array([1.0, 1.0 + 1e-10]))["sharpe"]
    assert np.isfinite(sharpe) and sharpe > 0
