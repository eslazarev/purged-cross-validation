# API reference

Choose a topic for signatures, parameters, and examples rendered from the source docstrings. New to the package? Start with the [Quickstart](https://eslazarev.github.io/purged-cross-validation/quickstart/index.md).

| Topic                                                                                                           | What you will find                                 |
| --------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| [Splitters](https://eslazarev.github.io/purged-cross-validation/api/splitters/index.md)                         | Shared splitter parameters and concrete CV classes |
| [Purge and embargo](https://eslazarev.github.io/purged-cross-validation/api/primitives/index.md)                | Row-level training-index filters                   |
| [Backtest paths](https://eslazarev.github.io/purged-cross-validation/api/paths/index.md)                        | CPCV path reconstruction and return summaries      |
| [Statistical metrics](https://eslazarev.github.io/purged-cross-validation/api/metrics/index.md)                 | PSR, DSR, track-record lengths, and trial counts   |
| [Backtest overfitting and Optuna](https://eslazarev.github.io/purged-cross-validation/api/overfitting/index.md) | PBO results and optional search callbacks          |
| [Diagnostics and exceptions](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/index.md)      | Fold audits, leakage assertions, and exceptions    |
| [Time inputs and utilities](https://eslazarev.github.io/purged-cross-validation/api/time/index.md)              | Input aliases, horizon parsing, and validation     |

## Symbol index

Old `/api/#purgedcv...` links open the matching topic when JavaScript is enabled. Without JavaScript, follow the symbol links below. The runtime package version is available as `purgedcv.__version__`.

## Input type aliases

- [`TimesLike`](https://eslazarev.github.io/purged-cross-validation/api/time/#purgedcv.TimesLike)
- [`ArrayLike1D`](https://eslazarev.github.io/purged-cross-validation/api/time/#purgedcv.ArrayLike1D)
- [`HorizonLike`](https://eslazarev.github.io/purged-cross-validation/api/time/#purgedcv.HorizonLike)

## Splitters

- [`BaseTemporalSplitter`](https://eslazarev.github.io/purged-cross-validation/api/splitters/#purgedcv.BaseTemporalSplitter)
- [`WalkForwardSplit`](https://eslazarev.github.io/purged-cross-validation/api/splitters/#purgedcv.WalkForwardSplit)
- [`PurgedKFold`](https://eslazarev.github.io/purged-cross-validation/api/splitters/#purgedcv.PurgedKFold)
- [`PurgedGroupKFold`](https://eslazarev.github.io/purged-cross-validation/api/splitters/#purgedcv.PurgedGroupKFold)
- [`CombinatorialPurgedCV`](https://eslazarev.github.io/purged-cross-validation/api/splitters/#purgedcv.CombinatorialPurgedCV)
- [`CombinatoriallySymmetricCV`](https://eslazarev.github.io/purged-cross-validation/api/splitters/#purgedcv.CombinatoriallySymmetricCV)

## Backtest paths

- [`PathMetricFn`](https://eslazarev.github.io/purged-cross-validation/api/paths/#purgedcv.PathMetricFn)
- [`reconstruct_paths`](https://eslazarev.github.io/purged-cross-validation/api/paths/#purgedcv.reconstruct_paths)
- [`path_metrics`](https://eslazarev.github.io/purged-cross-validation/api/paths/#purgedcv.path_metrics)
- [`default_backtest_metrics`](https://eslazarev.github.io/purged-cross-validation/api/paths/#purgedcv.default_backtest_metrics)

## Row-level primitives

- [`purge`](https://eslazarev.github.io/purged-cross-validation/api/primitives/#purgedcv.purge)
- [`apply_embargo`](https://eslazarev.github.io/purged-cross-validation/api/primitives/#purgedcv.apply_embargo)

## Time and horizon utilities

- [`parse_horizon`](https://eslazarev.github.io/purged-cross-validation/api/time/#purgedcv.parse_horizon)
- [`horizons_overlap`](https://eslazarev.github.io/purged-cross-validation/api/time/#purgedcv.horizons_overlap)
- [`validate_times`](https://eslazarev.github.io/purged-cross-validation/api/time/#purgedcv.validate_times)

## Statistical metrics

- [`DSRDiagnostics`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.DSRDiagnostics)
- [`probabilistic_sharpe_ratio`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.probabilistic_sharpe_ratio)
- [`deflated_sharpe_ratio`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.deflated_sharpe_ratio)
- [`deflated_sharpe_ratio_full`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.deflated_sharpe_ratio_full)
- [`min_track_record_length`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.min_track_record_length)
- [`minimum_backtest_length`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.minimum_backtest_length)
- [`effective_n_trials`](https://eslazarev.github.io/purged-cross-validation/api/metrics/#purgedcv.effective_n_trials)

## Backtest overfitting

- [`PBOResult`](https://eslazarev.github.io/purged-cross-validation/api/overfitting/#purgedcv.PBOResult)
- [`PerformanceMetric`](https://eslazarev.github.io/purged-cross-validation/api/overfitting/#purgedcv.PerformanceMetric)
- [`probability_of_backtest_overfitting`](https://eslazarev.github.io/purged-cross-validation/api/overfitting/#purgedcv.probability_of_backtest_overfitting)

## Optuna integration

- [`optuna_integration.TrialSharpeRecorder`](https://eslazarev.github.io/purged-cross-validation/api/overfitting/#purgedcv.optuna_integration.TrialSharpeRecorder)

## Diagnostics

- [`audit_splitter`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.audit_splitter)
- [`diagnostics.compute_overlap_fraction`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.diagnostics.compute_overlap_fraction)
- [`diagnostics.assert_no_temporal_leakage`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.diagnostics.assert_no_temporal_leakage)
- [`diagnostics.assert_groups_disjoint`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.diagnostics.assert_groups_disjoint)
- [`diagnostics.assert_embargo_respected`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.diagnostics.assert_embargo_respected)

## Exceptions

- [`TemporalCVError`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.TemporalCVError)
- [`TemporalLeakageError`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.TemporalLeakageError)
- [`EmbargoViolationError`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.EmbargoViolationError)
- [`GroupLeakageError`](https://eslazarev.github.io/purged-cross-validation/api/diagnostics/#purgedcv.GroupLeakageError)
