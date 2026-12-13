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

[`purgedcv`](https://doi.org/10.5281/zenodo.20312695) is a Python
package for researchers who need to make this decision repeatedly
during cross-validation. It records when a prediction is made and when
its outcome becomes available. Researchers can use these times to
construct training and test sets or to check the row indices saved
by another analysis. For repeated observations, they can also check
whether any participant appears in both sets.

# Statement of need

Cross-validation estimates how a model will perform under a particular
use of the data [@roberts2017cv]. Consider two studies of hospital
admissions. One asks how a model trained today would perform on future
admissions. The other asks how well the model transfers to patients
absent from the training data. A patient can return next week, so the
first study may allow repeated patients. The second must exclude them.

Both studies need to account for how researchers construct outcomes.
For example, two admissions a week apart can share much of the same
30-day follow-up period. Assigning the admissions to separate sets
can leave the same events in both outcomes. This is one route by which
information can leak into model evaluation [@kaufman2012]. Researchers
need to specify which constraints apply and check the resulting rows
before they interpret a model score.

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

A researcher can combine a group splitter with an interval filter.
We needed the same checks across splitters and on archived folds.
Extending the linked timeseriescv revision would require support for
out-of-order outcomes, participant holdout and an audit interface
separate from fold construction. In `purgedcv`, researchers can change
the splitting policy while keeping the audit and model fitting code.

# Software design

Each row covers $[p,e)$ from prediction to outcome availability.
An outcome available at the first test prediction can enter training.
For a laboratory sample, $e$ is the reporting time. Researchers must
supply this time because the collection date alone cannot establish it.

`WalkForwardSplit` restricts training to earlier rows with outcomes
available by the first test prediction. Combinatorial purged
cross-validation (CPCV) uses several test blocks in each split.
It excludes training intervals that intersect the union of the test
intervals. An observation between two test blocks can survive this
check. CPCV can also train on later observations, so a researcher
simulating deployment in chronological order should use walk-forward
validation.

Purging and diagnostics share a routine that merges test intervals
and checks each training row by binary search. Sorting once per split
avoids storing a matrix of all training and test pairs. A shared defect
could affect both operations, so the comparison scripts compute the
reference sets separately.

`PurgedGroupKFold` orders groups by first appearance, holds out whole
groups and removes time conflicts. If every group shares the same
follow-up period, these constraints can leave no training data.
A study of new patients observed concurrently may need only group
holdout. The research question determines which rule to apply.

The splitters yield index pairs for scikit-learn's `cv` argument.
The diagnostics `assert_groups_disjoint` and `assert_no_temporal_leakage`
also accept archived indices. They check identities and intervals
without refitting a model. Neither detects features computed from
future measurements.

# Research impact statement

An earlier preprint
[@lazarev2026preprint] describes validation with overlapping prediction
horizons. The accompanying
[comparison](https://github.com/eslazarev/purged-cross-validation/tree/fdb2b6d3a335532f5c2dbd9d91ec9499caec10ce/examples/validation)
tests a separate question. Given the same test rows and an explicit
eligibility rule, which training rows does each implementation return?
The scripts compare indices directly, without fitting a model.

At each of 980 daily opens starting January 2, 2021, we asked whether
the Binance BTC/USDT closing price would move at least 5% from the
previous close within 20 days. We assumed immediate reporting at the
first qualifying close or the twentieth close. In 148 of 979 adjacent
pairs, the later prediction resolved first.

Five consecutive test blocks of 98 rows covered the second half of the
series. For each split, we counted training rows with unavailable
outcomes (invalid) and eligible rows left out (omitted). We applied
no additional safety margin.

| Walk-forward method | Invalid | Omitted |
|:------------------------------------|--------:|--------:|
| scikit-learn 1.9.1, gap of 5 rows   | 19 | 8 |
| scikit-learn 1.9.1, gap of 10 rows  | 13 | 27 |
| scikit-learn 1.9.1, gap of 20 rows  | 0 | 64 |
| timeseriescv 0.2                     | 0 | 0 |
| purgedcv 1.0.6                       | 0 | 0 |

For CPCV, we tested all ten pairs of five contiguous blocks.
QuantOwl omitted 48 eligible rows when given the closing timestamps.
Mapping each close to the last included daily bar gave the same
training sets as `purgedcv` and the reference rule. This difference
shows why a comparison must specify how each package treats endpoints.

In a second experiment, 30 participants each made two visits.
Visits began daily and outcomes took 36 hours. Holding out ten
participants per split left 36, 32 and 36 training visits after purging.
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
documentation. Claude Code 2.1.346 assisted with checks of the comparison.
OpenAI Codex (GPT-6) assisted with the comparison scripts, manuscript
drafting, reference checks and reproduction of the results. Checks
included automated tests, reconstruction of the market horizons from
daily prices and comparisons against explicit eligibility rules.

<!-- Before submission, obtain the author's confirmation of tool versions,
human review, editing and validation of all outputs, and design decisions. -->

# Acknowledgements

I thank the [pyOpenSci reviewers and editors](https://github.com/pyOpenSci/software-submission/issues/348)
and the project contributors for testing the software, reporting errors
and improving the examples. Chen-Yang Su contributed
[time zone validation](https://github.com/eslazarev/purged-cross-validation/pull/54).

# References
