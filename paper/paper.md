---
title: "purgedcv: Constructing and auditing cross-validation splits for delayed outcomes in Python"
tags:
  - Python
  - machine learning
  - cross-validation
  - time series
  - financial machine learning
  - backtesting
  - scikit-learn
authors:
  - name: Evgenii Lazarev
    orcid: "0009-0000-1398-7842"
    affiliation: 1
affiliations:
  - name: Independent Researcher
    index: 1
date: 13 December 2026
bibliography: paper.bib
---

# Summary

A laboratory collects samples on Monday and Tuesday. The first result
arrives on Friday and the second on Wednesday. Which samples can a
researcher use to train a model on Thursday? Sorting the samples by
collection date puts the unavailable result first. Cutting off the
training data at any one row cannot keep Tuesday and exclude Monday.

[`purgedcv`](https://doi.org/10.5281/zenodo.20312695) uses prediction
and outcome times to construct cross-validation splits in Python.
Researchers can also audit saved splits for overlapping outcome
windows and participants who appear in both sets.

# Statement of need

The research question determines the split [@roberts2017cv].
A study of future hospital admissions may include returning patients.
A study of transfer to new patients must exclude anyone in training
from the test set.

Both studies must consider how admissions share information.
Admissions a week apart can share events during 30 days of follow-up.
If those events determine both training and test outcomes, the model
evaluation can suffer from leakage [@kaufman2012].

# State of the field

Scikit-learn [@pedregosa2011sklearn] offers a gap measured in rows
through `TimeSeriesSplit` and holds out entire groups through
`GroupKFold`. A fixed gap works well when observations arrive regularly
and outcomes take the same time to resolve. In a control with 1,000
daily observations and a 5.5-day horizon, a gap of five rows reproduced
every eligible training set.

Purging removes training observations whose outcome windows overlap
test windows [@lopezdeprado2018afml]. Several packages implement this
idea. [timeseriescv 0.2](https://pypi.org/project/timeseriescv/0.2/)
accepts prediction and evaluation times. Its walk-forward splits match
the reference sets in our market example. A later
[revision](https://github.com/sam31415/timeseriescv/blob/cb04fb6ea7a0b2c15920ca253f882336fe336ba8/timeseriescv/cross_validation.py#L57-L60)
requires ordered evaluation times, which excludes the laboratory example.
For combinatorial splits, skfolio [@nicolini2025skfolio] accepts a purge
size in rows. [QuantOwl](https://github.com/landtml/quantowl/blob/37a17de8f519e7c2dae3d609a3e078c4c83de22e/src/quantowl/cv/_cpcv.py#L254-L256)
maps timestamps to row positions.

Researchers can combine a group splitter with an interval filter.
The contribution of `purgedcv` is a common interface for constructing
splits and auditing saved indices, including those from other packages.
The same overlap rule applies to disjoint test blocks and participant
holdouts even when outcomes arrive out of order.

# Software design

Each row covers $[p,e)$, from prediction time $p$ until the outcome
becomes available at $e$. In the laboratory, $p$ is sample collection
and $e$ is result reporting. For hospital admissions, coding or claims
delays can push $e$ past day 30. Use the time researchers can first
access the recorded outcome. An outcome available exactly at the first
test prediction qualifies for training.

`WalkForwardSplit` restricts training to earlier rows with outcomes
available by the first test prediction. Combinatorial purged
cross-validation (CPCV) uses several test blocks in each split.
CPCV excludes rows that overlap any test window. A row between
blocks qualifies if it starts at or after the last outcome from
earlier test blocks and ends by the next block's first prediction.
CPCV can train on later observations. Use walk-forward validation
to simulate chronological deployment.

Purging and diagnostics merge test intervals and use binary search
to check training rows. This avoids storing all training and test
pairs. To detect errors in this shared code, the comparison scripts
check every pair directly for CPCV.

`PurgedGroupKFold` orders groups by first appearance, holds out whole
groups and removes time conflicts. If all groups share a follow-up
period, purging can leave no training data. A study of new patients
observed concurrently may need only group holdout.

The splitters yield index pairs for scikit-learn's `cv` argument.
The diagnostics `assert_groups_disjoint` and `assert_no_temporal_leakage`
also accept archived indices. They check identities and intervals
without refitting a model. Neither detects features computed from
future measurements.

# Research impact statement

[pyOpenSci](https://github.com/pyOpenSci/software-submission/issues/348)
accepted `purgedcv` after peer review. An earlier preprint
[@lazarev2026preprint] studies overlapping prediction horizons.
To reproduce the index comparisons without fitting models, run
`sh examples/validation/run.sh` from the repository root at the same
revision as this manuscript.

At each of 980 daily opens starting January 2, 2021, we asked whether
the Binance BTC/USDT closing price would move at least 5% from the
previous close within 20 days. We assumed immediate reporting at the
first qualifying close or the twentieth close. In 148 of 979 adjacent
pairs, the later prediction resolved first.

Five consecutive 98-row walk-forward tests covered the second half of
the series. We counted each earlier row once per split. Of 3,430
row-fold pairs, 36 had unavailable outcomes and 3,394 qualified.
The table counts unavailable pairs retained (invalid) and eligible
pairs excluded (omitted).

A gap of 19 leaves the last training prediction 20 days before
the test starts. With daily observations and immediate reporting,
even the twentieth close is then available. A gap of 20 excludes
one more row per split, raising omissions from 59 to 64 (1.9%).

| Walk-forward method | Invalid | Omitted |
|:------------------------------------|--------:|--------:|
| scikit-learn 1.9.1, no gap          | 36 | 0 |
| scikit-learn 1.9.1, gap of 5 rows   | 19 | 8 |
| scikit-learn 1.9.1, gap of 10 rows  | 13 | 27 |
| scikit-learn 1.9.1, gap of 19 rows  | 0 | 59 |
| scikit-learn 1.9.1, gap of 20 rows  | 0 | 64 |
| timeseriescv 0.2                     | 0 | 0 |
| purgedcv 1.0.7                       | 0 | 0 |

For CPCV we tested all ten pairs of five consecutive 196-row blocks.
A training window that overlaps any test window is invalid.
With skfolio 1.16.3, purge sizes 5 and 10 retained 42 and 12 invalid
pairs. Size 19 omitted 315 of 5,739 eligible pairs (5.5%).
Size 20 omitted 339 (5.9%). A retrospective comparison of sizes
0 through 20 identified 14 as the smallest size with no overlaps
on these splits. It omitted 195 pairs (3.4%).

In timeseriescv 0.2, the embargo routine uses a full-series position
to slice the test indices. This can include the second block when
calculating the first block's cutoff, causing 181 omissions.
When the cutoff reaches the end of the data, the routine skips
the filter, retaining 14 invalid pairs. A [later fix](https://github.com/sam31415/timeseriescv/pull/8)
addresses the indexing issue.

QuantOwl omitted 48 eligible pairs with closing timestamps.
Mapping each close to the last included daily bar reproduced the
reference sets. `purgedcv` matched them directly.

We simulated one visit daily for 60 days. Each outcome took 36 hours.
In each 20-day block, ten new participants visited twice in the same
order. We then swapped participants on days 17 and 25, and 37 and 45.
In scikit-learn 1.9.1, `GroupKFold` held out ten participants per fold.
Of 40 training visits per fold, 34, 35 and 31 overlapped test windows.

`PurgedGroupKFold` held out different groups of ten in order of first
appearance. Removing overlaps left 36, 32 and 36 training visits.

For the same test groups, the filters in
[RiskLabAI 3.2.0](https://pypi.org/project/RiskLabAI/3.2.0/) and
[mlfinpy 0.1.2](https://pypi.org/project/mlfinpy/0.1.2/) reproduced
the exact indices from `PurgedGroupKFold`.

Two external projects illustrate different uses.
[FactorAtlas](https://github.com/karasumikura/FactorAtlas/blob/60833541f49d371510dace923411b302fdc89fee/core/cpcv_eval.py#L32-L55)
includes a copy of part of version 0.1.12 for combinatorial validation.
[AegisQuant](https://github.com/raghavbadhwar/AegisQuant/blob/0613dbcc12676264b3ea39e27762f6cf3543be7b/aegis/research_lab/purgedcv_adapter.py#L24-L45)
offers an optional adapter for `PurgedKFold`.

# AI usage disclosure

OpenAI ChatGPT and Codex (GPT-5 family) and Anthropic Claude (Claude 4
family) assisted with code review, refactoring, test development and
documentation. Claude Code 2.1.346 helped check the comparison.
Claude Code 2.1.353 reviewed the manuscript, scripts and output logs.
OpenAI Codex (GPT-6) assisted with the comparison scripts, manuscript
drafting, reference checks and reproduction of the results. Checks
included automated tests, reconstruction of the market horizons from
daily prices and comparisons against explicit eligibility rules.
The author is responsible for the analyses and conclusions.

# Acknowledgements

I thank the [pyOpenSci reviewers and editors](https://github.com/pyOpenSci/software-submission/issues/348)
and the project contributors for testing the software, reporting errors
and improving the examples. Chen-Yang Su contributed
[time zone validation](https://github.com/eslazarev/purged-cross-validation/pull/54)
and [reproduced the original comparisons](https://github.com/eslazarev/purged-cross-validation/pull/58#issuecomment-7879088823).

# References
