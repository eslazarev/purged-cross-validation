"""Compare returned indices with a direct interval calculation. No model fitting."""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

BTC = Path(__file__).with_name("btc_horizons.txt")


def btc_horizons(path):
    """Days to first 5% move in daily closes, capped at 20, from the prior close."""
    frame = pd.read_csv(path)
    dates = pd.date_range("2021-01-01", periods=1001)
    if not dates.equals(pd.DatetimeIndex(frame["Open time"])):
        raise ValueError("Expected Binance BTCUSDT daily bars from 2021-01-01 to 2023-09-28")
    prices = frame["Close"].to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(prices, 21)[:980]
    hit = np.abs(windows[:, 1:] / windows[:, :1] - 1) >= 0.05
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 20)


def scenarios(seeds):
    dates = pd.date_range("2020-01-01", periods=1000)
    yield "fixed", dates, dates + pd.Timedelta(hours=132)
    yield "touch", dates, dates + pd.Timedelta(days=5)
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        delay = pd.to_timedelta(rng.integers(1, 21, len(dates)) * 24 + 12, unit="h")
        yield "variable", dates, dates + delay
        steps = rng.integers(1, 4, len(dates)).cumsum()
        irregular = dates[0] + pd.to_timedelta(steps, unit="D")
        yield "irregular", irregular, irregular + delay
    days = np.loadtxt(BTC, dtype=int).ravel()
    starts = pd.date_range("2021-01-02", periods=len(days))
    yield "BTC", starts, starts + pd.to_timedelta(days, unit="D") - pd.Timedelta(milliseconds=1)


def reference(starts, ends, mode):
    """Map each test set to the training mask allowed by half-open label windows."""
    p, e = starts.to_numpy(), ends.to_numpy()
    rows = np.arange(len(p))
    if mode == "walk":
        return {tuple(b): e <= p[b[0]] for b in np.array_split(rows, 10)[5:]}
    masks = {}
    for pair in combinations(np.array_split(rows, 5), 2):
        b = np.concatenate(pair)
        overlaps = (p[:, None] < e[b]) & (e[:, None] > p[b])
        masks[tuple(b)] = ~overlaps.any(axis=1)
    return masks


def score(folds, expected):
    """Count row-fold occurrences. Reject missing, repeated or mismatched test folds."""
    remaining = expected.copy()
    invalid = omitted = 0
    for train, test in folds:
        key = tuple(np.sort(np.asarray(test).ravel()))
        allowed = remaining.pop(key)
        used = np.zeros(len(allowed), dtype=bool)
        train = np.asarray(train)
        if (train < 0).any() or (train >= len(allowed)).any() or np.intersect1d(train, key).size:
            raise ValueError("Invalid training indices")
        used[train] = True
        if used.sum() != len(train):
            raise ValueError("Duplicate training indices")
        invalid += int((used & ~allowed).sum())
        omitted += int((allowed & ~used).sum())
    if remaining:
        raise ValueError("Missing folds")
    return invalid, omitted


def splitters(backend, starts, ends):
    x = pd.DataFrame({"row": np.arange(len(starts))}, index=starts)
    pred = pd.Series(starts, index=starts)
    labels = pd.Series(ends, index=starts)
    if backend == "core":
        from purgedcv import CombinatorialPurgedCV, WalkForwardSplit

        times = dict(prediction_times=pred, evaluation_times=labels)
        for gap in (5, 10, 20):
            cv = TimeSeriesSplit(5, test_size=len(x) // 10, gap=gap)
            yield "walk", f"sklearn-{gap}", cv.split(x)
        yield "walk", "purgedcv", WalkForwardSplit(5, len(x) // 10, **times).split(x)
        yield "cpcv", "purgedcv", CombinatorialPurgedCV(5, 2, **times).split(x)
    elif backend == "skfolio":
        from skfolio.model_selection import CombinatorialPurgedCV

        for size in (5, 10, 20):
            cv = CombinatorialPurgedCV(n_folds=5, n_test_folds=2, purged_size=size)
            yield "cpcv", f"skfolio-{size}", cv.split(x)
    elif backend == "quantowl":
        from quantowl.cv import CombinatorialPurgedCV

        bars = pd.Series(starts[starts.searchsorted(ends) - 1], index=starts)
        for kind, times in [("timestamps", labels), ("last-bar", bars)]:
            yield "cpcv", f"quantowl-{kind}", CombinatorialPurgedCV(5, 2, t1=times).split(x)
    else:
        from timeseriescv.cross_validation import CombPurgedKFoldCV, PurgedWalkForwardCV

        for mode, cv in [
            ("walk", PurgedWalkForwardCV(n_splits=10, min_train_splits=5)),
            ("cpcv", CombPurgedKFoldCV(n_splits=5, n_test_splits=2)),
        ]:
            yield mode, backend, cv.split(x, pred_times=pred, eval_times=labels)


def compare(backend, seeds):
    rows = []
    for case, starts, ends in scenarios(seeds):
        if case == "BTC" and backend == "core":
            reversals = np.count_nonzero(ends[1:] < ends[:-1])
            print(
                f"BTC: later prediction resolved first in {reversals} of {len(ends) - 1} adjacent pairs",
                file=sys.stderr,
            )
        masks = {}
        for mode, model, folds in splitters(backend, starts, ends):
            if mode not in masks:
                masks[mode] = reference(starts, ends, mode)
            try:
                invalid, omitted = score(folds, masks[mode])
            except ValueError as exc:
                if backend != "timeseriescv-git" or str(exc) != "eval_times should be sorted":
                    raise
                invalid = omitted = np.nan
            rows.append((case, mode, model, invalid, omitted))
    results = pd.DataFrame(rows, columns=["case", "mode", "model", "invalid", "omitted"])
    totals = results.groupby(["case", "mode", "model"])
    summary = totals[["invalid", "omitted"]].mean()
    summary["accepted"] = totals["invalid"].count()
    summary["runs"] = totals.size()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend",
        choices=["core", "skfolio", "timeseriescv", "timeseriescv-git", "quantowl"],
        default="core",
        nargs="?",
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument(
        "--check-results",
        action="store_true",
        help="Check pinned timeseriescv or QuantOwl BTC counts",
    )
    parser.add_argument(
        "--check-btc", type=Path, help="Verify the bundled horizons against a cached CSV"
    )
    args = parser.parse_args()
    if args.check_results and args.backend not in ("timeseriescv", "quantowl"):
        parser.error("--check-results requires timeseriescv or quantowl")
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.check_btc:
        np.testing.assert_array_equal(btc_horizons(args.check_btc), np.loadtxt(BTC).ravel())
    summary = compare(args.backend, args.seeds)
    print(summary.to_csv(float_format="%.2f", na_rep="unsupported"), end="")
    if args.check_results:
        expected = {
            "timeseriescv": [("walk", "timeseriescv", 0, 0)],
            "quantowl": [
                ("cpcv", "quantowl-timestamps", 0, 48),
                ("cpcv", "quantowl-last-bar", 0, 0),
            ],
        }
        for mode, model, invalid, omitted in expected[args.backend]:
            counts = summary.loc[("BTC", mode, model), ["invalid", "omitted"]]
            np.testing.assert_array_equal(counts, [invalid, omitted], err_msg=model)
