"""Internal: per-path summary statistics for CPCV backtest paths (Domain D6).

[`reconstruct_paths`][purgedcv.reconstruct_paths] (and
[`CombinatorialPurgedCV.backtest_paths`][purgedcv.CombinatorialPurgedCV.backtest_paths]) return an
``(n_paths, n_samples)`` matrix. The next step is almost always the same:
reduce each path to a handful of summary numbers (Sharpe, Calmar, drawdown,
total return). [`path_metrics`][purgedcv.path_metrics] does that in one call and hands back a
tidy DataFrame so the whole path distribution can be described at once.

Each row of the input is treated as a per-period **return** (or PnL) series.
The default metric assumes additive returns; pass your own ``metric_fn`` for
a different convention (for example log vs simple compounding).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial

import numpy as np
import pandas as pd

from ._typing import NDArrayAny
from ._validation import _single_path_1d, _validate_bars_per_year

PathMetricFn = Callable[[NDArrayAny], Mapping[str, float]]
"""A path metric: maps one path's 1-D return series to a name -> value mapping.

Pass this callback as ``metric_fn`` to [`path_metrics`][purgedcv.path_metrics].
Each mapping key becomes a column in the result. The default callback is
[`default_backtest_metrics`][purgedcv.default_backtest_metrics]; supply your
own to choose different statistics or a different return convention.
"""


def default_backtest_metrics(
    path: NDArrayAny,
    *,
    bars_per_year: int | None = None,
) -> dict[str, float]:
    """Summarise one path of per-period returns.

    Non-finite entries (for example NaN from a fold that could not be fit)
    are dropped before the statistics are computed. A path with fewer than
    two finite returns yields all-NaN metrics. A constant path has no
    variance, so its Sharpe ratio is NaN.

    Returns are treated as **additive** (equity curve = cumulative sum), the
    convention for log returns. For simple returns supply a custom metric.

    Args:
        path: 1-D per-period return series. A ``(1, n)`` or ``(n, 1)``
            array is flattened.
        bars_per_year: If given, the Sharpe ratio is annualised by
            ``sqrt(bars_per_year)`` and Calmar uses the annualised mean
            return. If ``None``, Sharpe is per-bar and Calmar uses the
            total return.

    Returns:
        Dict with ``sharpe``, ``calmar``, ``max_drawdown``, and
        ``total_return``. ``max_drawdown`` is a **positive magnitude**, not a
        signed value: ``0.30`` means a 30% peak-to-trough drawdown (not
        ``-0.30``). So the *worst* path is the one with the **largest**
        ``max_drawdown``; sort descending, not ascending.

    Raises:
        ValueError: if ``path`` is a matrix of several paths. Use
            [`path_metrics`][purgedcv.path_metrics] for that.

    Examples:
        >>> import numpy as np
        >>> from purgedcv import default_backtest_metrics
        >>> m = default_backtest_metrics(np.array([0.01, -0.02, 0.03, 0.0]))
        >>> round(m["total_return"], 4)
        0.02
        >>> round(m["max_drawdown"], 4)
        0.02
    """
    _validate_bars_per_year(bars_per_year)
    arr = _single_path_1d("path", path)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return {
            "sharpe": float("nan"),
            "calmar": float("nan"),
            "max_drawdown": float("nan"),
            "total_return": float("nan"),
        }
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    # A constant path still shows a float std of about 1e-17 times its mean,
    # which would give a Sharpe ratio near 1e16 instead of NaN.
    is_constant = bool(np.all(arr == arr[0]))
    sharpe = mean / std if std > 0 and not is_constant else float("nan")
    if bars_per_year is not None and np.isfinite(sharpe):
        sharpe *= float(np.sqrt(bars_per_year))

    total_return = float(arr.sum())
    # Seed the equity curve with a 0 starting point so the running peak
    # begins at the pre-trade level. Without it a path that opens with a
    # loss measures drawdown from its own first (already negative) point
    # and reports no drawdown at all.
    equity = np.concatenate([[0.0], np.cumsum(arr)])
    peak = np.maximum.accumulate(equity)
    # peak - equity is never negative, so the maximum is +0.0, never -0.0.
    max_drawdown = float((peak - equity).max())

    if max_drawdown > 0:
        numerator = mean * bars_per_year if bars_per_year is not None else total_return
        calmar = float(numerator) / max_drawdown
    else:
        calmar = float("nan")

    return {
        "sharpe": float(sharpe),
        "calmar": float(calmar),
        "max_drawdown": max_drawdown,
        "total_return": total_return,
    }


def path_metrics(
    paths: NDArrayAny,
    metric_fn: PathMetricFn | None = None,
    *,
    bars_per_year: int | None = None,
) -> pd.DataFrame:
    """Reduce an ``(n_paths, n_samples)`` matrix to per-path metrics.

    Applies ``metric_fn`` to each row and stacks the results into a
    DataFrame with one row per path and one column per metric.

    Args:
        paths: ``(n_paths, n_samples)`` array, as returned by
            [`reconstruct_paths`][purgedcv.reconstruct_paths] or
            [`CombinatorialPurgedCV.backtest_paths`][purgedcv.CombinatorialPurgedCV.backtest_paths]. Each row is one
            path's per-period return series.
        metric_fn: Maps a 1-D path to a name -> value mapping. Defaults to
            [`default_backtest_metrics`][purgedcv.default_backtest_metrics]. A custom function lets you
            choose your own statistics and return convention.
        bars_per_year: Forwarded to [`default_backtest_metrics`][purgedcv.default_backtest_metrics] for
            annualisation. Ignored when a custom ``metric_fn`` is given
            (bind any such option into the function yourself).

    Returns:
        DataFrame indexed ``0 .. n_paths - 1`` (index name ``"path"``) with
        one column per metric. With the default ``metric_fn`` the
        ``max_drawdown`` column is a **positive magnitude** (``0.30`` = a 30%
        drawdown), so the worst path is ``df["max_drawdown"].idxmax()``, not
        ``idxmin()``; see [`default_backtest_metrics`][purgedcv.default_backtest_metrics].

    Raises:
        ValueError: if ``paths`` is not 2-D.

    Examples:
        >>> import numpy as np
        >>> from purgedcv import path_metrics
        >>> paths = np.array([[0.01, -0.02, 0.03, 0.0], [0.0, 0.01, 0.01, 0.01]])
        >>> df = path_metrics(paths)
        >>> list(df.columns)
        ['sharpe', 'calmar', 'max_drawdown', 'total_return']
        >>> df.shape
        (2, 4)
    """
    arr = np.asarray(paths, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"paths must be a 2-D (n_paths, n_samples) array, got {arr.ndim}-D.")
    fn: PathMetricFn = (
        partial(default_backtest_metrics, bars_per_year=bars_per_year)
        if metric_fn is None
        else metric_fn
    )
    rows = [dict(fn(arr[i])) for i in range(arr.shape[0])]
    index = pd.RangeIndex(arr.shape[0], name="path")
    frame: pd.DataFrame = pd.DataFrame(rows, index=index)
    return frame
