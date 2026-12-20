# Which rows can go into training?

Suppose you make one prediction each morning. Monday's answer arrives on Friday.
Tuesday's arrives on Wednesday. On Thursday morning you can train on Tuesday's row,
even though Monday's row is still unavailable. A fixed gap at the end of the
training set cannot keep Tuesday and exclude Monday.

The first experiment checks that decision for every row. The second adds a
constraint on who can appear in each fold. Both compare indices without fitting a model.
They measure neither forecast accuracy nor runtime.

## Reproduce the checks

From the repository root, with purgedcv installed, run the two offline examples.

```bash
python examples/validation/windows.py
python examples/validation/groups.py
```

For the full comparison, install Git and [uv](https://docs.astral.sh/uv/).
The [runner](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/validation/run.sh)
uses Python 3.12 and downloads packages into isolated environments. It reads
purgedcv from the checkout. The results below use the library code from
[commit d96f1de](https://github.com/eslazarev/purged-cross-validation/commit/d96f1de1d5ffa01dab349a674e6795861b8a5e36).
Use the comparison scripts from the same checkout as this document.

```bash
sh examples/validation/run.sh
```

On Python 3.12, CI runs a shorter comparison after coverage and documentation.
To run it locally, use this command.

```bash
sh examples/validation/run.sh --check-btc-counts
```

This run uses one synthetic seed and the same BTC data as the full run.
It checks skfolio, timeseriescv 0.2 and QuantOwl against the BTC counts
below. It also runs the participant example with scikit-learn 1.9.1.
Only the full run checks the Git revision of timeseriescv and the
participant examples for QuantOwl, RiskLabAI and mlfinpy.
To include the shorter comparison in local pytest runs, set `PURGEDCV_CHECK_COMPARISONS=1`.

The runner pins the package versions. For skfolio, timeseriescv 0.2 and
QuantOwl, `windows.py` accepts `--check-btc-counts` to verify the output.
Use `--check-btc` with a CSV file to verify the input horizons.
The timeseriescv 0.2 run prints the counts for all ten block pairs to stderr.

## When does each answer become available?

[The window experiment](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/validation/windows.py)
uses intervals from prediction time up to, but excluding, answer time.
An answer available exactly at the test start is eligible. There is no extra embargo.

- **Walk-forward** uses five consecutive test blocks covering the second half of the series. Only earlier rows with known answers qualify.
- **Combinatorial purged cross-validation (CPCV)** tests each pair of five contiguous blocks. A training interval must avoid every test interval. A row between two test blocks can qualify.

The script matches test indices before scoring. It counts an **invalid** row if
the splitter keeps it despite a conflict. It counts an **omitted** row if the
splitter drops it despite eligibility. A row can count once in each fold.
Extra exclusions may reflect a deliberate safety margin.

### Synthetic controls

Each run uses 1,000 rows. With daily observations and a fixed 5.5-day horizon,
`TimeSeriesSplit(gap=5)` and `WalkForwardSplit` both match the reference.
The five-day control also checks what happens when label windows touch.

For variable horizons, the script samples 1.5 to 20.5 days in one-day increments.
The irregular series spaces observations one to three days apart.
Each cell gives **invalid / omitted**, summed across five folds and averaged over
NumPy seeds 0 through 29.

| Walk-forward method | Daily | Irregular |
| --- | ---: | ---: |
| scikit-learn 1.9.1, gap 5 | 30.03 / 2.27 | 7.23 / 6.20 |
| scikit-learn 1.9.1, gap 20 | 0 / 47.23 | 0 / 73.97 |
| timeseriescv 0.2 | 0 / 0 | 0 / 0 |
| purgedcv | 0 / 0 | 0 / 0 |

### A variable horizon on BTC/USDT

At each daily open, ask whether a closing price will move at least 5% from
the previous close within 20 days. The answer becomes available at the first
qualifying close or at the twentieth close. We assume no publication delay.
In 148 of 979 adjacent pairs, the later forecast resolves first.

The example includes the 980 derived horizons in days, starting January 2, 2021.
Each line contains 20 consecutive observations. To verify them, run the
[Binance notebook](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/ohlc_trading_signal.ipynb)
to cache daily spot bars from January 1, 2021 through September 28, 2023. Then run this check.

```bash
python examples/validation/windows.py --check-btc examples/data/btcusdt_1d_binance_spot_2021_2023.csv
```

For BTC, the script tries every gap and purge size from 0 through 20 rows.
It reports eligible row-fold pairs on stderr. A row counts once for each
split in which the reference rule allows it.

Across five walk-forward splits, 3,394 of 3,430 earlier row-fold pairs
qualify. Without a gap, training includes all 36 unavailable outcomes.
A gap of 19 puts the last training prediction 20 days before the first
test prediction. With one row per day and immediate reporting at the
close, this guarantees that even the longest outcome window has ended.
A gap of 19 drops 59 eligible pairs. A gap of 20 drops 64 (1.9%).

Across ten CPCV splits, 5,739 pairs qualify. A purge of 19 rows on each
side of a test block drops 315 eligible pairs (5.5%). A purge of 20
drops 339 (5.9%). In hindsight, 14 rows suffice for these particular
blocks and drop 195 pairs (3.4%). A different set of outcomes could
require a larger purge.

| CPCV implementation | Invalid | Omitted |
| --- | ---: | ---: |
| skfolio 1.16.3, purged_size 5 | 42 | 21 |
| skfolio 1.16.3, purged_size 10 | 12 | 111 |
| skfolio 1.16.3, purged_size 13 | 3 | 174 |
| skfolio 1.16.3, purged_size 14 | 0 | 195 |
| skfolio 1.16.3, purged_size 19 | 0 | 315 |
| skfolio 1.16.3, purged_size 20 | 0 | 339 |
| timeseriescv 0.2 | 14 | 181 |
| QuantOwl, close timestamps | 0 | 48 |
| QuantOwl, last included bar | 0 | 0 |
| purgedcv | 0 | 0 |

[QuantOwl](https://github.com/landtml/quantowl/blob/37a17de8f519e7c2dae3d609a3e078c4c83de22e/src/quantowl/cv/_cpcv.py#L254-L256)
maps end times to positions. Mapping each answer to the last bar that
started before it arrived aligns the two conventions on these data.

In timeseriescv 0.2, the embargo function uses the block end in the full
series as a slice position in the list of test indices. This can include
the second block when computing the first block's last outcome time.
For blocks 2 and 4 (numbered from 1), the filter then removes 181
eligible rows between the blocks. When the first allowed training index
reaches the series length, the function skips the filter altogether.
This leaves seven invalid rows for each of the pairs (2, 5) and (3, 5).

The [GitHub revision of timeseriescv](https://github.com/sam31415/timeseriescv/blob/cb04fb6ea7a0b2c15920ca253f882336fe336ba8/timeseriescv/cross_validation.py#L57-L60)
includes an [embargo fix](https://github.com/sam31415/timeseriescv/pull/8)
and requires sorted answer times. It rejects this BTC series. The runner marks
rejected inputs as unsupported and reports the number of accepted runs.
The 0.2 row refers only to the PyPI release.

## Can a participant appear on both sides?

[The group experiment](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/validation/groups.py)
assigns two visits to each of 30 participants. Visits start daily and each
label takes 36 hours to resolve. Each 20-day block repeats a sequence of
ten distinct participants twice. Each block starts with a new set of ten.
We swap the IDs on days 17 and 25, then on days 37 and 45 (day 1 is the first visit).

The three entries in each cell correspond to the three folds. These splitters
choose different test sets. The counts show which constraints each enforces.

| Splitter | Participant IDs on both sides | Training rows with time overlap |
| --- | --- | --- |
| scikit-learn 1.9.1 GroupKFold | 0, 0, 0 | 34, 35, 31 |
| QuantOwl PurgedKFold, last included bar | 2, 4, 2 | 0, 0, 0 |
| RiskLabAI 3.2.0 PurgedKFold | 2, 4, 2 | 0, 0, 0 |
| mlfinpy 0.1.2 PurgedKFold | 2, 4, 2 | 0, 1, 1 |
| purgedcv PurgedGroupKFold | 0, 0, 0 | 0, 0, 0 |

The three ordinary PurgedKFold implementations returned the same indices
when given unique IDs instead. Their temporal splits do not enforce participant holdout.
The two time overlaps in mlfinpy 0.1.2 each span 12 hours.
See the [six-row reproduction](https://github.com/baobach/mlfinpy/issues/11).

### Hold the test participants fixed

Assign participants to three blocks of ten in order of first appearance.
Remove each test participant's visits from the candidate training set.
With daily starts and 36-hour labels, only rows immediately next to a test
row can still overlap. This gives a direct check on every returned index.

The [RiskLabAI filter](https://github.com/RiskLabAI/RiskLabAI.py/blob/7d5aa11271c70d83a7069d5900d80bb08b29e481/src/RiskLabAI/backtest/validation/purged_kfold.py#L49)
and [mlfinpy filter](https://github.com/baobach/mlfinpy/blob/e1e4f0fec1a71f282601b24f6eee8fe7ab8cf7a0/mlfinpy/cross_validation/cross_validation.py#L19)
both reproduce the exact indices of `PurgedGroupKFold` after participant selection.
The training sets contain 36, 32 and 36 rows.

If you already have split indices, check them with
[`assert_groups_disjoint` and `assert_no_temporal_leakage`](api/diagnostics.md).
The example tests each violation alone, both together and a clean split.
When every participant covers the same dates, enforcing both rules can leave
no training rows. Choose the holdout according to the deployment question.
