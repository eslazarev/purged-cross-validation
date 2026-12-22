"""Compare returned indices with a direct interval calculation. No model fitting."""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

BTC = Path(__file__).with_name("btc_horizons.txt")

# Sweep every possible BTC gap or purge width up to the 20-day outcome limit.
BTC_PURGE_WIDTHS = range(21)

# Invalid and omitted counts from docs/splitter-comparison.md with the run.sh pins.
# The minimum applies only to these BTC test blocks. A 19-row gap covers the 20-day horizon.
SKFOLIO_MIN_CLEAN_WIDTH = 14
EXPECTED_BTC = {
    "timeseriescv": [("walk", "timeseriescv", 0, 0), ("cpcv", "timeseriescv", 14, 181)],
    "skfolio": [
        ("cpcv", "skfolio-5", 42, 21),
        ("cpcv", "skfolio-10", 12, 111),
        ("cpcv", f"skfolio-{SKFOLIO_MIN_CLEAN_WIDTH - 1}", 3, 174),
        ("cpcv", f"skfolio-{SKFOLIO_MIN_CLEAN_WIDTH}", 0, 195),
        ("cpcv", "skfolio-19", 0, 315),
        ("cpcv", "skfolio-20", 0, 339),
    ],
    "quantowl": [
        ("cpcv", "quantowl-timestamps", 0, 48),
        ("cpcv", "quantowl-last-bar", 0, 0),
    ],
}

# One-based test block pairs with nonzero (invalid, omitted) counts in timeseriescv 0.2.
EXPECTED_BTC_TIMESERIESCV_ERRORS = {(2, 4): (0, 181), (2, 5): (7, 0), (3, 5): (7, 0)}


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
    counts = {}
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
        counts[key] = (int((used & ~allowed).sum()), int((allowed & ~used).sum()))
    if remaining:
        raise ValueError("Missing folds")
    return counts


def splitters(backend, starts, ends, purge_widths):
    x = pd.DataFrame({"row": np.arange(len(starts))}, index=starts)
    pred = pd.Series(starts, index=starts)
    labels = pd.Series(ends, index=starts)
    if backend == "core":
        from purgedcv import CombinatorialPurgedCV, WalkForwardSplit

        times = dict(prediction_times=pred, evaluation_times=labels)
        for gap in purge_widths:
            cv = TimeSeriesSplit(5, test_size=len(x) // 10, gap=gap)
            yield "walk", f"sklearn-{gap}", cv.split(x)
        yield "walk", "purgedcv", WalkForwardSplit(5, len(x) // 10, **times).split(x)
        yield "cpcv", "purgedcv", CombinatorialPurgedCV(5, 2, **times).split(x)
    elif backend == "skfolio":
        from skfolio.model_selection import CombinatorialPurgedCV

        for size in purge_widths:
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


def report_btc_reference(ends, masks):
    reversals = np.count_nonzero(ends[1:] < ends[:-1])
    print(
        f"BTC: later prediction resolved first in {reversals} of {len(ends) - 1} adjacent pairs",
        file=sys.stderr,
    )
    for mode, folds in masks.items():
        eligible = sum(np.count_nonzero(mask) for mask in folds.values())
        print(f"BTC {mode}: {eligible} eligible row-fold pairs", file=sys.stderr)


def report_btc_timeseriescv(counts):
    # Each CPCV test set contains two equal blocks in chronological order.
    errors = {}
    for test, (invalid, omitted) in sorted(counts.items()):
        width = len(test) // 2
        pair = (int(test[0] // width + 1), int(test[width] // width + 1))
        print(f"BTC timeseriescv {pair}: invalid={invalid} omitted={omitted}", file=sys.stderr)
        if invalid or omitted:
            errors[pair] = (invalid, omitted)
    return errors


def check_btc_counts(backend, summary, block_errors):
    if backend == "skfolio":
        # Every width below the observed minimum must leave overlaps.
        for width in range(SKFOLIO_MIN_CLEAN_WIDTH):
            invalid = summary.loc[("BTC", "cpcv", f"skfolio-{width}"), "invalid"]
            if not invalid > 0:
                raise AssertionError(f"Expected overlaps for skfolio-{width}, got {invalid}")
    for mode, model, invalid, omitted in EXPECTED_BTC[backend]:
        counts = summary.loc[("BTC", mode, model), ["invalid", "omitted"]]
        np.testing.assert_array_equal(counts, [invalid, omitted], err_msg=f"BTC {mode} {model}")
    if backend == "timeseriescv":
        np.testing.assert_equal(
            block_errors, EXPECTED_BTC_TIMESERIESCV_ERRORS, err_msg="BTC timeseriescv blocks"
        )


def compare(backend, seeds):
    """Return a summary DataFrame and BTC block errors. Send diagnostics to stderr."""
    rows = []
    block_errors = {}
    for case, starts, ends in scenarios(seeds):
        masks = {}
        purge_widths = BTC_PURGE_WIDTHS if case == "BTC" else (5, 10, 20)
        for mode, model, folds in splitters(backend, starts, ends, purge_widths):
            if mode not in masks:
                masks[mode] = reference(starts, ends, mode)
            try:
                counts = score(folds, masks[mode])
            except ValueError as exc:
                if backend != "timeseriescv-git" or str(exc) != "eval_times should be sorted":
                    raise
                invalid = omitted = np.nan
            else:
                if (case, model, mode) == ("BTC", "timeseriescv", "cpcv"):
                    block_errors = report_btc_timeseriescv(counts)
                invalid, omitted = np.sum(list(counts.values()), axis=0)
            rows.append((case, mode, model, invalid, omitted))
        # Only core prints the common reference counts, once per run.sh invocation.
        if case == "BTC" and backend == "core":
            report_btc_reference(ends, masks)
    results = pd.DataFrame(rows, columns=["case", "mode", "model", "invalid", "omitted"])
    totals = results.groupby(["case", "mode", "model"])
    summary = totals[["invalid", "omitted"]].mean()
    summary["accepted"] = totals["invalid"].count()
    summary["runs"] = totals.size()
    return summary, block_errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend",
        choices=["core", "skfolio", "timeseriescv", "timeseriescv-git", "quantowl"],
        default="core",
        nargs="?",
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument(
        "--check-btc-counts",
        action="store_true",
        help="Check BTC output counts for versions pinned in examples/validation/run.sh",
    )
    parser.add_argument(
        "--check-btc", type=Path, help="Verify the bundled horizons against a cached CSV"
    )
    args = parser.parse_args(argv)
    if args.check_btc_counts and args.backend not in EXPECTED_BTC:
        parser.error("--check-btc-counts requires one of: " + ", ".join(EXPECTED_BTC))
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    if args.check_btc:
        np.testing.assert_array_equal(btc_horizons(args.check_btc), np.loadtxt(BTC).ravel())
    summary, block_errors = compare(args.backend, args.seeds)
    print(summary.to_csv(float_format="%.2f", na_rep="unsupported"), end="", flush=True)
    if args.check_btc_counts:
        check_btc_counts(args.backend, summary, block_errors)
    if args.backend == "timeseriescv-git":
        for mode in ("walk", "cpcv"):
            if summary.loc[("BTC", mode, args.backend), "accepted"] != 0:
                raise AssertionError(
                    f"Expected the pinned timeseriescv revision to reject BTC {mode}"
                )


if __name__ == "__main__":
    main()
