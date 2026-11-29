"""End-to-end tests verifying purged-cross-validation splitters integrate with sklearn.

These tests are THE proof that the Q1 API decision (constructor-bound
times) works correctly with sklearn's CV entrypoints. If sklearn changes
its API in a way that breaks our splitters, these tests catch it.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from purgedcv import (
    BaseTemporalSplitter,
    CombinatorialPurgedCV,
    PurgedGroupKFold,
    PurgedKFold,
    WalkForwardSplit,
)
from purgedcv._typing import NDArrayAny


def _make_dataset(
    n: int = 60, horizon_days: int = 1
) -> tuple[NDArrayAny, NDArrayAny, pd.Series, pd.Series]:
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((n, 4))  # noqa: N806
    y = X @ rng.standard_normal(4) + rng.standard_normal(n) * 0.1
    pred = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))
    evalu = pred + pd.Timedelta(days=horizon_days)
    return X, y, pred, evalu


def _contiguous_groups(n: int, n_groups: int = 8) -> NDArrayAny:
    """Group labels in contiguous time blocks, for example one per patient."""
    return np.repeat(np.arange(n_groups), -(-n // n_groups))[:n]


@pytest.mark.e2e
@pytest.mark.parametrize(
    "make_cv",
    [
        lambda pred, evalu: WalkForwardSplit(
            n_splits=4,
            test_size=5,
            purge_horizon="1D",
            embargo="1D",
            prediction_times=pred,
            evaluation_times=evalu,
        ),
        lambda pred, evalu: PurgedKFold(
            n_splits=4,
            purge_horizon="1D",
            embargo="1D",
            prediction_times=pred,
            evaluation_times=evalu,
        ),
        lambda pred, evalu: PurgedGroupKFold(
            n_splits=4,
            purge_horizon="1D",
            embargo="1D",
            prediction_times=pred,
            evaluation_times=evalu,
            groups=_contiguous_groups(len(pred)),
        ),
    ],
    ids=["WalkForwardSplit", "PurgedKFold", "PurgedGroupKFold"],
)
def test_cross_val_score_accepts_splitter(
    make_cv: Callable[[pd.Series, pd.Series], BaseTemporalSplitter],
) -> None:
    """WalkForwardSplit, PurgedKFold and PurgedGroupKFold must produce one
    finite score per fold under cross_val_score (no fold collapse expected)."""
    X, y, pred, evalu = _make_dataset()  # noqa: N806
    cv = make_cv(pred, evalu)
    scores = cross_val_score(
        DummyRegressor(strategy="mean"),
        X=X,
        y=y,
        cv=cv,
        scoring="neg_mean_squared_error",
    )
    assert len(scores) == cv.get_n_splits()
    assert np.all(np.isfinite(scores))


@pytest.mark.e2e
def test_cross_val_score_accepts_cpcv_without_non_adjacent_fold_collapse() -> None:
    """CPCV non-adjacent test groups purge local windows, not one convex hull,
    so every fold keeps enough train rows for sklearn scoring."""
    from math import comb

    X, y, pred, evalu = _make_dataset()  # noqa: N806
    cv = CombinatorialPurgedCV(
        n_splits=4,
        n_test_groups=2,
        purge_horizon="1D",
        embargo="1D",
        prediction_times=pred,
        evaluation_times=evalu,
    )
    scores = cross_val_score(
        DummyRegressor(strategy="mean"),
        X=X,
        y=y,
        cv=cv,
        scoring="neg_mean_squared_error",
        error_score=np.nan,
    )
    assert len(scores) == comb(4, 2) == 6
    assert np.all(np.isfinite(scores))


@pytest.mark.e2e
@pytest.mark.parametrize("grouped", [False, True], ids=["PurgedKFold", "PurgedGroupKFold"])
def test_grid_search_cv_accepts_splitter(grouped: bool) -> None:
    X, y, pred, evalu = _make_dataset(n=80)  # noqa: N806
    cv: BaseTemporalSplitter
    if grouped:
        cv = PurgedGroupKFold(
            n_splits=4,
            purge_horizon="1D",
            embargo="1D",
            prediction_times=pred,
            evaluation_times=evalu,
            groups=_contiguous_groups(len(pred)),
        )
    else:
        cv = PurgedKFold(
            n_splits=4,
            purge_horizon="1D",
            embargo="1D",
            prediction_times=pred,
            evaluation_times=evalu,
        )
    search = GridSearchCV(
        Ridge(),
        param_grid={"alpha": [0.1, 1.0, 10.0]},
        cv=cv,
        scoring="neg_mean_squared_error",
    )
    search.fit(X, y)
    assert search.n_splits_ == 4
    assert len(search.cv_results_["params"]) == 3


@pytest.mark.e2e
def test_pipeline_inside_cross_val_score() -> None:
    X, y, pred, evalu = _make_dataset()  # noqa: N806
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    cv = WalkForwardSplit(
        n_splits=4,
        test_size=5,
        prediction_times=pred,
        evaluation_times=evalu,
    )
    scores = cross_val_score(pipeline, X=X, y=y, cv=cv)
    assert len(scores) == 4
    assert np.all(np.isfinite(scores))
