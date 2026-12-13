"""Check entity holdout and time overlap separately, then match test participants."""

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def count(folds, groups, starts, ends):
    """Count shared IDs and training rows intersecting any test window per fold."""
    identities, overlaps, sizes = [], [], []
    for train, test in folds:
        identities.append(len(set(groups[train]) & set(groups[test])))
        overlaps.append(
            sum(any(starts[i] < ends[j] and starts[j] < ends[i] for j in test) for i in train)
        )
        sizes.append(len(train))
    return f"shared IDs {identities}, overlapping rows {overlaps}, training sizes {sizes}"


def check_external(groups, starts, ends):
    from purgedcv import GroupLeakageError, TemporalLeakageError
    from purgedcv.diagnostics import assert_groups_disjoint, assert_no_temporal_leakage

    test = np.array([0])
    for rows, expected in [
        ([1], (False, True)),
        ([10], (True, False)),
        ([3], (False, False)),
        ([1, 10, 3], (True, True)),
    ]:
        train = np.array(rows)
        shared = overlap = False
        try:
            assert_groups_disjoint(train, test, groups)
        except GroupLeakageError:
            shared = True
        try:
            assert_no_temporal_leakage(train, test, starts, ends)
        except TemporalLeakageError:
            overlap = True
        np.testing.assert_equal((shared, overlap), expected)
        print(f"external train {rows}, test [0], shared ID {shared}, overlap {overlap}")


def adapter(backend, times):
    """Return the standalone splitter and an optional filter for externally chosen IDs."""
    if backend == "quantowl":
        from quantowl.cv import PurgedKFold

        starts = times.index
        bars = pd.Series(starts[starts.searchsorted(times) - 1], index=starts)
        return PurgedKFold(n_splits=3, t1=bars), None

    if backend == "risklabai":
        from RiskLabAI.backtest.validation.purged_kfold import PurgedKFold

        def risk_filter(train, test):
            allowed = PurgedKFold.filtered_training_indices_with_embargo(times, times.iloc[test])
            return train[times.index[train].isin(allowed.index)]

        return PurgedKFold(n_splits=3, times=times), risk_filter

    from mlfinpy.cross_validation.cross_validation import PurgedKFold, ml_get_train_times

    def mlfinpy_filter(train, test):
        allowed = ml_get_train_times(times.iloc[train], times.iloc[test])
        return train[times.index[train].isin(allowed.index)]

    return PurgedKFold(n_splits=3, samples_info_sets=times), mlfinpy_filter


def compare(backend):
    starts = pd.date_range("2020-01-01", periods=60)
    ends = starts + pd.Timedelta(hours=36)
    times = pd.Series(ends, index=starts)
    x = pd.DataFrame({"row": np.arange(len(starts))}, index=starts)
    groups = np.concatenate([np.tile(np.arange(i, i + 10), 2) for i in (0, 10, 20)])
    # Move visits across two block boundaries while preserving two visits per ID.
    groups[[16, 24, 36, 44]] = groups[[24, 16, 44, 36]]

    if backend == "core":
        from purgedcv import PurgedGroupKFold

        grouped = PurgedGroupKFold(
            n_splits=3, prediction_times=starts, evaluation_times=ends, groups=groups
        )
        actual = list(grouped.split(x))
        print("purgedcv", count(actual, groups, starts, ends))
        print("GroupKFold", count(GroupKFold(3).split(x, groups=groups), groups, starts, ends))
        check_external(groups, starts, ends)
    else:
        splitter, retained = adapter(backend, times)
        folds = list(splitter.split(x, groups=groups))
        print(backend, count(folds, groups, starts, ends))
        unique = splitter.split(x, groups=np.arange(len(x)))
        for (a, b), (c, d) in zip(folds, unique, strict=True):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)
        if retained is None:
            return
        actual = []
        for ids in np.array_split(pd.unique(groups), 3):
            test_mask = np.isin(groups, ids)
            test = np.flatnonzero(test_mask)
            actual.append((retained(np.flatnonzero(~test_mask), test), test))
        print(backend + " filter", count(actual, groups, starts, ends))

    # Daily starts and 36-hour windows imply overlap exactly one row either side.
    for (train, test), ids in zip(actual, np.array_split(pd.unique(groups), 3), strict=True):
        expected = np.flatnonzero(np.isin(groups, ids))
        distance = np.abs(np.arange(len(x))[:, None] - expected).min(axis=1)
        np.testing.assert_array_equal(test, expected)
        np.testing.assert_array_equal(train, np.flatnonzero(distance > 1))
    print("Matched participant blocks: exact indices verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend", nargs="?", default="core", choices=["core", "quantowl", "risklabai", "mlfinpy"]
    )
    compare(parser.parse_args().backend)
