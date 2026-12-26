# Changelog

All notable changes to `purged-cross-validation` are recorded here. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The 0.x series is the pre-1.0 development line. The library's feature
work was organised internally as Plans A–D (foundations → splitters →
backtest paths → metrics); the cumulative feature set delivered by each
Plan is listed under the published version it shipped in.

## [Unreleased]

### Added

- The BTC comparison reports how often a later prediction resolves first.
  It also reports eligible row-fold counts on stderr and tests gaps and
  purge sizes from 0 through 20 rows. The CSV columns stay the same.
- `windows.py --check-btc-counts` verifies the published skfolio,
  timeseriescv and QuantOwl results.
  The timeseriescv comparison reports counts for each BTC test block pair.
  CI checks these results and the GroupKFold counts on Python 3.12.
- Two [splitter comparisons](https://github.com/eslazarev/purged-cross-validation/blob/main/docs/splitter-comparison.md) check which training rows have known outcomes and whether participants cross fold boundaries.

### Fixed

- `min_track_record_length` raises `ValueError` instead of a bare
  `OverflowError` when `observed_sharpe` is so large that its square overflows.
  This also holds for `alpha >= 0.5`.
- The LCL example links to the benchmark summary and explains that the
  results cover 20 samples of 60 households each. The reproduction command
  includes the required `--raw-dir` argument.
- `WalkForwardSplit` now excludes training outcomes that arrive after the
  first test prediction even when the first test outcome is immediate.
  Sliding windows apply the size limit after this check.
- Mixing timezone-aware PyArrow timestamps with timezone-naive times now
  raises `ValueError` for regular, chunked, and dictionary-encoded arrays. Previously,
  `purge` could keep a training row that overlapped a test row.
- Python sequences of timezone-aware `datetime`/`Timestamp` objects are now
  normalized to UTC alongside pandas and polars inputs, even when offsets
  differ across a daylight saving transition.
- `tools/competitor_benchmark.py` no longer sets `purge_horizon` on top of
  `evaluation_times` for the three purgedcv splitters, which purged twice the
  label horizon. The purgedcv rows now keep more training rows, still with
  zero label overlap.
- The `check-yaml` pre-commit hook accepts the `!!python/name` tag in
  `mkdocs.yml`. Before, it rejected the file on every run.
- `horizons_overlap` returns `False` when either interval is empty, which is
  the rule that purge and the leakage diagnostics already apply. Before, it
  reported an overlap for a zero-length interval inside another interval.
  This is a behavior change for code that calls `horizons_overlap` directly.
  Purge, embargo and the folds do not change.
- `audit_splitter` parses `purge_horizon` the same way `split()` does.
  Before, it raised `UFuncTypeError` when you set `cv.purge_horizon` to a
  string such as `"2D"` or to `None` after construction. The docstring and
  the quickstart now state that the time-envelope columns are naive UTC
  values when the bound times are timezone-aware.
- `embargo_fraction` embargoes `floor(n_samples * fraction)` rows even when
  the float product lands just below a whole number. Before, 100 rows with
  `embargo_fraction=0.29` embargoed 28 rows, not 29. `apply_embargo`, the
  splitters and `assert_embargo_respected` use the same rule.
- A duration embargo that runs past the latest representable time now ends
  at that time, also for coarse units such as `datetime64[s]`, for
  big-endian times and for `timedelta64` times. Before, `apply_embargo` and `assert_embargo_respected`
  raised `OverflowError` near `pd.Timestamp.max`, and pandas 3.1 raised
  `OutOfBoundsDatetime` or `OutOfBoundsTimedelta`. Under pandas 3.1, a
  nanosecond embargo on `datetime64[s]` times before 1678 also raised
  `OutOfBoundsDatetime`.
- When such a window end is computed in the unit of `evaluation_times`, an
  embargo that is not a whole number of that unit now rounds up. Before, it
  rounded down, so a `prediction_times` row in a finer unit could stay in
  training inside the embargo.
- `parse_horizon` rejects a calendar unit after a count, such as `"1MS"`,
  `"2MS"` or `"1M"`, as calendar-ambiguous. Before, pandas read `"1MS"` as
  one millisecond, so `purge_horizon="1MS"` purged almost nothing.
  Lowercase `"1ms"` is still one millisecond.
- `parse_horizon(pd.NaT)` raises `ValueError`, like the string `"NaT"`.
  Before, a splitter or diagnostic given `purge_horizon=pd.NaT` raised
  `TypeError`. `float("nan")`, `pd.NA` and `np.datetime64("NaT")` raise
  the same `ValueError`, also as `embargo`.
- `min_track_record_length` rejects moments that make the PSR denominator
  non-positive for every `alpha`. Before, `alpha >= 0.5` returned `2.0`
  for such moments.
- `minimum_backtest_length` returns `inf` for a very small `target_sharpe`
  such as `1e-200` instead of raising `OverflowError`. An invalid
  `n_trials` in `minimum_backtest_length`, `deflated_sharpe_ratio` and
  `deflated_sharpe_ratio_full` now gives the same message as the
  splitters, `n_trials must be at least 1`.
- `effective_n_trials` raises a clear `ValueError` when the values are so
  large that their variance overflows. Before, it raised
  `cannot convert float NaN to integer`.
- `default_backtest_metrics`, `probabilistic_sharpe_ratio` and the deflated
  Sharpe functions reject a matrix of several paths. A `(1, n)` or `(n, 1)`
  array is still one path. Before, a matrix was flattened and scored as one
  joined path without an error.
- `default_backtest_metrics` reports `max_drawdown` as `0.0`, not `-0.0`,
  for a path with no drawdown. It reports a NaN Sharpe ratio for a constant
  path, that is a path whose values are all equal. Before, float noise in
  the standard deviation gave a Sharpe ratio near `1e16`.
- `deflated_sharpe_ratio` and `minimum_backtest_length` stay finite for a
  very large `n_trials`, such as `10**16` or `10**308`. Before, the
  benchmark became infinite and the call raised `ValueError` or
  `OverflowError`.
- `TrialSharpeRecorder` no longer aborts a multi-objective study when a
  trial has no Sharpe attribute, and it does not record a pruned trial's
  last intermediate report as a Sharpe ratio.

### Security

- The release job installs `build`, `twine` and `hatchling` from the
  hash-locked `tools/release-requirements.txt` and builds with
  `--no-isolation`, so no unhashed package reaches the wheel. Third-party
  actions are pinned to commit SHAs, and the release checkout does not keep
  the job credentials.

### Changed

- `validate_times`, the splitters, `purge`, `apply_embargo`, diagnostics, and
  `probability_of_backtest_overfitting` now reject mixing timezone-aware and
  timezone-naive timestamps. Calls where one of `prediction_times` and
  `evaluation_times` has a timezone and the other does not were accepted
  before and now raise `ValueError`. Those calls converted the aware side to
  UTC and compared it with the naive clock, which shifted label horizons by
  the UTC offset.
- CI and the contributor install command include the `optuna` extra, so the
  Optuna cookbook e2e test runs instead of being skipped.
- Splitters no longer re-validate their times and their purge and embargo
  settings inside every fold, and no longer repeat the index checks of
  `purge` and `apply_embargo` there. They check the settings once per
  `split()` call. Each fold still runs 3 index checks, on the test, candidate
  and final training indices. `PurgedKFold(10).split` on
  1,000,000 rows runs about 3 times faster. The folds are unchanged.

### Documentation

- New "Choosing a splitter" page: which splitter answers which validation
  question, panels grouped by date, and PBO, DSR and MinBTL after a search.
- New "Common mistakes" page with the errors purgedcv raises for unsorted
  rows, backward label shifts and length mismatches, plus the mistakes it
  cannot detect. One of them is grouping a date-sorted panel by asset, which
  leaves every fold with no training rows.
- The docs site now publishes `llms.txt` and `llms-full.txt` through
  `mkdocs-llmstxt`, which is added to the `docs` extra.
- An agent skill in `skills/purgedcv/SKILL.md`, installable as a Claude Code
  plugin from this repository. `AGENTS.md` covers agents that change the
  package itself. `context7.json` now indexes `docs/` and the skill, and
  `.devin/wiki.json` steers the DeepWiki page structure.
- An e2e test runs every example in the two new pages and the skill, checks
  that the quoted error messages match the package, and builds `llms.txt`.
- The `purge_horizon` parameter of every splitter is described as extra
  padding on top of the overlap purge that `evaluation_times` drives.
  `None` means zero padding, and overlapping labels are still purged.
- `PurgedGroupKFold` states that groups must not share a time range. On a
  panel where every asset covers the same dates, purge empties every training
  fold.

## [1.0.0] - 2026-11-16

First stable release. `purgedcv` passed pyOpenSci peer review
([pyOpenSci/software-submission#348](https://github.com/pyOpenSci/software-submission/issues/348)).
The public API is the same as in 0.1.12.

### Changed

- Development status classifier is now "Production/Stable".

### Documentation

- pyOpenSci peer-reviewed badge in the README.

## [0.1.12] - 2026-11-08

### Fixed

- `CombinatorialPurgedCV.backtest_paths` passes pandas and polars inputs to
  the estimator unchanged, taking fold rows by position. Pipelines whose
  `ColumnTransformer` selects columns by name now work. An unsorted or
  duplicated index is still fine, as before.
- `backtest_paths` and `reconstruct_paths` keep non-numeric predictions.
  String class labels come back as an object array instead of failing with
  "could not convert string to float". Numeric predictions still give a
  float array.
- Predictions that are not one value per row (multi-output models, for
  example) raise a `ValueError` that names the estimator and the shape,
  instead of a NumPy broadcasting error.

### Added

- FTSE 100 selection-regret example notebook, contributed in #29.
- `.github/CODEOWNERS`.

### Documentation

- The README puts installation right after the badges.

## [0.1.11] - 2026-10-16

### Changed

- Python 3.11 is now the minimum supported version. Python 3.10 reaches end
  of life this month. CI tests 3.11 through 3.15, and the package metadata,
  README badge, and install docs list the same range.

### Documentation

- Quickstart section 4 shows `reconstruct_paths` on a hand-written fit loop,
  `CombinatoriallySymmetricCV` with PBO, and `minimum_backtest_length`, all
  checked by the quickstart e2e test.
- The backtest overfitting audit notebook now compares the minimum backtest
  length with the in-sample and held-out spans of its Optuna champion. The
  README already claimed it did.
- The README lists all fifteen example notebooks, and a new Citation section
  gives the Zenodo DOI with BibTeX entries. `CITATION.cff` records the DOI.
- Released entries are grouped under versions 0.1.9 and 0.1.10 instead of
  remaining under `Unreleased`.

## [0.1.10] - 2026-10-01

### Documentation

- Add a Docs build badge and complete notebook setup instructions, including
  cloning the repository, creating an environment, and quoting extras for zsh.
- Document `with_times()` inputs and add an executable example showing new
  label horizons without modifying the original splitter.

### Fixed

- Include `textstat` in the development extra so the documented prose gate
  works after installing `.[dev,docs]`.

## [0.1.9] - 2026-10-01

### Documentation

- Related-software descriptions now focus on documented capabilities, with
  links to project sources. Removed unsupported quality judgments from the
  README, methodology guide, manuscripts, and an earlier benchmark entry.
- The API reference now has an overview and seven topic pages. Existing
  symbol bookmarks on `/api/` forward to the new pages when JavaScript is
  enabled; the overview also lists direct links for readers without it.

### Fixed

- Package author metadata now includes the contact email listed in
  `CITATION.cff`.
- Quickstart examples now pass a timedelta to standalone `purge` and a
  return series to DSR. The DSR example uses separate synthetic trials,
  rather than treating CPCV prediction paths as independent strategies.
  Every numbered section is executed directly from Markdown in an e2e test.
- Released entries are grouped under versions 0.1.4 through 0.1.8 instead
  of remaining under `Unreleased`.

## [0.1.8] - 2026-09-26

### Fixed

- Publication no longer gets skipped after the PR-only version job is
  skipped on `main`. Tests and citation checks must still pass. A CI-only
  fix can recover an untagged prepared version without a second bump,
  provided its package files and citation metadata have not changed.
- Release metadata is now added to the working PR instead of a separate
  release PR. Publication uses a tested `main` commit, without
  pushing directly to protected `main`. Repeated PR updates keep the prepared
  version, and pending package changes from the old failed release are included.
- The API reference now displays descriptions for all five public input and
  callback type aliases, and documents the shared splitter parameters under
  `BaseTemporalSplitter`.

## [0.1.7] - 2026-09-26

### Fixed

- API docstrings now use MkDocs-compatible cross-references and a supported
  note block, so readers see working links instead of literal Sphinx tags.

## [0.1.6] - 2026-09-04

### Added

- Public `PBOResult` and `DSRDiagnostics` result dataclasses, plus the
  `HorizonLike`, `PathMetricFn`, and `PerformanceMetric` callback/input type
  aliases, are now importable directly from `purgedcv` for typed downstream
  code without reaching into private modules.

## [0.1.5] - 2026-08-30

### Added

- New public `audit_splitter(cv, X)` diagnostic returns one DataFrame row per
  fold with candidate and final train sizes, purge/embargo/finalization
  removal counts, indices added during custom finalization,
  `candidate_overlap_fraction` and `final_overlap_fraction`, train/test time
  envelopes with contiguous-block counts, train non-emptiness, and
  group-disjointness status. It consumes the splitters' real
  candidate → purged → embargoed stages instead of inferring removal counts
  from final indices; leakage is reported rather than raised. Subclasses that
  override `split()` are rejected because their returned folds can diverge
  from that auditable pipeline, and custom final indices are validated for
  positional correctness and uniqueness.

## [0.1.4] - 2026-08-22

### Added

- Embargo can now be expressed in three mutually exclusive ways throughout
  the splitter, PBO, row-level, and diagnostics APIs: a wall-clock duration
  (`embargo`), a fixed number of post-test rows (`embargo_observations`), or a
  fraction of the full dataset (`embargo_fraction`). Fractional embargo uses
  `floor(n_samples * embargo_fraction)` observations. Positional modes apply
  independently after every contiguous test block, including non-adjacent
  CPCV groups, and preserve the established duration-based behavior.

## [0.1.3] - 2026-08-01

### Added

- Time inputs are now framework-agnostic. `prediction_times` and
  `evaluation_times` on every splitter, together with `purge`, `apply_embargo`,
  `validate_times`, and the `diagnostics` functions, accept pandas
  `Series`/`DatetimeIndex`, NumPy `datetime64`/`timedelta64` arrays, Python
  lists of datetime/Timestamp/timedelta values, and polars `Series`. Inputs are
  coerced to a 1-D NumPy array once at the public boundary; polars is
  duck-typed through `.to_numpy()` and never imported, so it stays out of the
  runtime dependencies. tz-aware pandas input is normalized to UTC. `groups`
  accepts the same containers but holds arbitrary 1-D labels, not timestamps.
  The pandas input path is unchanged; the widened public signatures use the new
  exported `TimesLike` (times) and `ArrayLike1D` (labels) type aliases.

## [0.1.2] - 2026-06-13

### Documentation

- Quickstart now shows how to pass `sample_weight` through the splitters.
  Because the splitters stay drop-in to scikit-learn and ship no scorer of
  their own, weights travel via sklearn metadata routing
  (`enable_metadata_routing`, `set_fit_request`/`set_score_request`); the
  section covers both train-time-only weighting and weighting the score
  through a custom scorer, and the `UnsetMetadataPassedError` it raises if
  the scorer neither requests nor declines the weight.
- `path_metrics` docstring states the `max_drawdown` sign convention at the
  point of use (positive magnitude; worst path is `idxmax`, not `idxmin`),
  matching the note already in `default_backtest_metrics`.

## [0.1.1] - 2026-06-05

### Added

- `minimum_backtest_length` (MinBTL): the backtest length, in years, below
  which a reported annualised Sharpe is within what selecting the best of
  `n_trials` independent backtests produces by chance under the null. It is
  the inverse of the Deflated Sharpe Ratio deflation, reusing the same
  Bailey-Lopez de Prado expected-maximum bracket term, and finishes the
  AFML Chapter 11 selection-bias toolset (PSR, DSR, PBO, MinTRL) in-package.
  Implements Bailey, Borwein, Lopez de Prado & Zhu (2014), "Pseudo-mathematics
  and financial charlatanism".

## [0.1.0] - 2026-06-05

First minor release. The version bump from the `0.0.x` line signals that
the public API in `purgedcv/__init__.py` is now considered usable and is
maintained deliberately: the splitters, backtest-path reconstruction, and
the Sharpe-ratio metric family are stable enough to build on. Breaking
changes will still happen before `1.0.0`, but they will be noted here
rather than slipped into a patch release.

### Added

- `probability_of_backtest_overfitting` (PBO): estimates how often the
  configuration chosen as best in-sample lands below the median
  out-of-sample, using Combinatorially Symmetric Cross-Validation (CSCV).
  Returns a frozen `PBOResult` dataclass (read fields by attribute):
  the PBO value, the per-combination logits, the IS-versus-OOS
  performance-degradation slope, and the IS/OOS performance pairs. When
  prediction and evaluation times are supplied it cleans every IS/OOS
  boundary with the existing purge and embargo machinery. Implements
  Bailey, Borwein, Lopez de Prado & Salehipour (2017) and AFML Chapter 11.
- `CombinatoriallySymmetricCV`: the CSCV splitter that PBO is built on,
  exposed directly. It is `CombinatorialPurgedCV` with
  `n_test_groups = n_splits // 2` (even `n_splits` required).
- `deflated_sharpe_ratio_full`: returns a frozen `DSRDiagnostics` dataclass
  with the Deflated Sharpe probability alongside the quantities that explain
  it (observed Sharpe, deflated benchmark `sr_star`, the standardized
  expected-maximum multiplier `expected_max_z`, `var_sharpe`, `n_trials`,
  track-record length, skew, and kurtosis). The scalar
  `deflated_sharpe_ratio` keeps its scalar return. Both gained an optional
  `bars_per_year`: `var_sharpe` is per-observation by default, and passing
  `bars_per_year` converts an annualised Sharpe variance to per-observation
  internally. This closes the unit trap where `path_metrics(...,
  bars_per_year=...)` returns an annualised Sharpe whose variance does not
  match the per-observation contract DSR requires.
- `path_metrics` and `default_backtest_metrics`: reduce an
  `(n_paths, n_samples)` CPCV path matrix to a per-path DataFrame of
  Sharpe, Calmar, max drawdown, and total return in one call.
- `CombinatorialPurgedCV.reconstruct_paths(fold_predictions)`: an
  instance method that assembles per-fold predictions into backtest paths
  without the caller restating `n_splits`, `n_test_groups`, or
  `n_samples`. Complements the existing free `reconstruct_paths` function.
- `purgedcv.optuna_integration.TrialSharpeRecorder`: an Optuna study
  callback that collects per-trial Sharpe ratios and reports the
  `var_sharpe` and trial count that `deflated_sharpe_ratio` needs, plus
  `n_effective()` for the autocorrelation-adjusted count. Importing the
  module does not require Optuna; the `optuna` optional extra
  (`pip install purgedcv[optuna]`) installs it for the surrounding
  optimisation loop.
- `effective_n_trials`: estimates the number of *independent* trials behind
  a correlated search (TPE, CMA-ES) from the integrated autocorrelation time
  of the trial-performance series. Pass it to `deflated_sharpe_ratio` so a
  6000-trial TPE run is not deflated as if all 6000 were independent, which
  otherwise crushes DSR to zero. Documented as a heuristic.
- New example `examples/optuna_dsr_cookbook.py`: the canonical end-to-end
  Optuna + Deflated Sharpe pattern (record per-trial Sharpe, deflate by the
  effective trial count, convert annualised `var_sharpe` via `bars_per_year`)
  that most users will write.
- New example notebook `examples/backtest_overfitting_audit.ipynb`: a seeded
  Optuna TPE search over a Ridge strategy on real BTC/USDT daily data, audited
  end to end with PBO, `effective_n_trials`, `deflated_sharpe_ratio_full`
  (with `bars_per_year`), and `CombinatorialPurgedCV.backtest_paths` plus
  `path_metrics`. The search reaches an in-sample Sharpe of +2.5; the audit
  shows PBO 0.55, the 400 TPE trials worth about 25 independent bets, and a
  modest deflated Sharpe, while the per-path spread confirms the model family
  does carry real structure on this trending window.
- `optuna` added to the `examples` optional-dependency extra so the gallery
  runs with `pip install purgedcv[examples]`.
- Python 3.13 and 3.14 are now part of the CI test matrix and listed
  among the supported versions.
- New example notebook `examples/selection_regret_lcl.ipynb`: on UK
  Low Carbon London smart-meter data, `PurgedGroupKFold` picks a model
  that deploys with 5 to 12% lower MAE on 12 truly unseen households
  than naive shuffled `KFold` does. Holds across 5 random seeds.
  Companion to `synthetic_leakage_proof.ipynb`: same library, opposite
  framing (negative proof of fabricated skill there; positive
  demonstration of selection regret here).
- New example notebook `examples/selection_regret_crypto.ipynb`: same
  selection-regret protocol on daily BTC/USDT 2021-2023. The naive
  selector picks a deep RandomForest with apparent CV MAE 0.057; on
  180 truly held-out bars it deploys at R² = -1.64 and Sharpe = -0.77.
  `PurgedKFold` picks Ridge with `alpha=100` (R² = +0.01, Sharpe =
  -0.26 on the same bars). Both strategies lose money over the
  sideways-down deployment window, but the naive pick loses three to
  five times more per unit of risk. The library's value on a no-edge
  market is loss avoidance rather than gain.

### Changed

- `min_track_record_length` now returns `math.inf` instead of raising when
  `observed_sharpe <= target_sharpe`: no finite track record can establish
  a gap that is not there, and infinity is the well-defined answer. The
  return type is now `float` (wrap in `int(...)` for a count when finite).
  Other input validation (`alpha` range, non-finite inputs) still raises.
- `validate_times` now requires a datetime-like or timedelta-like dtype
  for `prediction_times` and `evaluation_times`. Numeric, string, and
  object-dtype series are rejected; convert with `pd.to_datetime` first.
- `parse_horizon` rejects `NaT` and other missing horizons.
- The splitter constructors and `assert_groups_disjoint` reject missing
  (`NaN`) group labels instead of grouping on `NaN`.
- `purge` and `apply_embargo` validate the horizon before the
  empty-index short-circuit, so a bad horizon fails fast even when the
  train or test set is empty.
- The automated release job now runs only when a merge changes the
  shipped package (`src/` or `pyproject.toml`); documentation, CI,
  tooling, test, and example changes no longer publish a release. This
  generalises the documentation-only skip rule introduced in 0.0.9.

### Fixed

- `deflated_sharpe_ratio` returned `1.0` for every input when
  `n_trials=1`. The single-trial branch set the deflated benchmark SR\*
  to `-inf`; it now uses SR\* = 0, so DSR reduces to
  `probabilistic_sharpe_ratio(returns, 0.0)`. A losing strategy is no
  longer reported as certain skill. Covered by a regression test.
- `WalkForwardSplit(window="sliding", train_size=0)` silently used the
  entire history as the train window, because `arr[-0:]` selects the
  whole array. `train_size` is now validated as a positive integer.
- `purge` and `apply_embargo` silently accepted negative or `NaT`
  horizons; they now raise `ValueError`.
- `reconstruct_paths` accepted `fold_test_indices` that did not match
  the canonical CPCV group layout and produced a wrong path matrix; it
  now verifies the layout and rejects mismatches.
- `CombinatorialPurgedCV` accepted `n_splits > n_samples`, which builds
  empty group blocks; this is now rejected at construction.
- The metrics functions accepted non-finite inputs (infinite or `NaN`
  returns, `benchmark_skill`, `var_sharpe`, and the scalar arguments of
  `min_track_record_length`) and non-integer `n_trials`, producing
  meaningless probabilities. They now raise. `min_track_record_length`
  with `alpha >= 0.5` no longer returns an inflated length.
- The splitter integer parameters (`n_splits`, `test_size`,
  `train_size`, `n_test_groups`) are validated at construction; floats
  and booleans are rejected with `TypeError`.

## [0.0.9] - 2026-05-22

No library code changed in this release; the published wheel is
identical to v0.0.7. The release carried CI and example tooling only.

### Added

- The CI workflow detects whether a push touched files outside the
  documentation surface and skips the automated release job for
  documentation-only merges to `main`, so editing documentation no
  longer publishes a PyPI release or bumps the version.

### Fixed

- Import ordering in `examples/synthetic_leakage_proof.ipynb`
  (ruff `I001`).

## [0.0.8] - 2026-05-21

Intermediate empty auto-release patch. No library, CI, or documentation
changes.

## [0.0.7] - 2026-05-20

This project publishes a patch release automatically on every push to
`main`. Versions 0.0.5 and 0.0.6 were intermediate same-day auto-release
patches; this entry records the work delivered across 0.0.5 through
0.0.7.

### Added

- JOSS submission paper at `docs/paper.md` (`docs/paper.bib`) with the
  real ORCID baked in.
- Hosted documentation site at
  <https://eslazarev.github.io/purged-cross-validation/> using
  MkDocs Material + mkdocstrings, deployed by
  `.github/workflows/docs.yml`. The PR check in `ci.yml` runs
  `mkdocs build --strict`.
- Community files required for JOSS verification: `CITATION.cff`,
  `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1),
  `.zenodo.json`, issue and pull-request templates.
- Full-population UK Low Carbon London benchmark
  (`tools/lcl_full_benchmark.py`) — chunked enumeration over the raw
  ~8 GB corpus, K seeded subsamples of N households, mean ±95% t-interval.
  Real result (K=20, N=60, seed=0, 4,284 eligible households): temporal
  leak 1.60% (95% CI 1.27 – 1.94%), household leak 6.03% (95% CI
  4.93 – 7.12%). End-to-end test `test_e2e_lcl_full_benchmark.py`.
- Controlled cross-validation benchmark (`tools/competitor_benchmark.py`)
  recording model scores and label overlap on a shared synthetic task.
  Results describe the tested split configurations. Runs that cannot complete
  record the exception rather than an estimated score; they do not establish
  compatibility outside that environment.
  End-to-end test `test_e2e_competitor_benchmark.py`.
- `context7.json` so the docs are indexable by Context7.


### Changed

- `BaseTemporalSplitter` now requires monotonic `prediction_times` at
  construction (`require_monotonic=True`). Closes a silent
  train-from-future failure mode in `WalkForwardSplit`.
- `purge`, `apply_embargo`, and the diagnostics no longer collapse
  separated test blocks into one global interval. The new
  `src/purgedcv/_intervals.py` provides `overlaps_any_half_open_interval`
  and `points_in_any_closed_interval`; both filters operate on the union
  of local per-row intervals. Fixes CPCV folds with non-adjacent test
  groups and the artificial-NaN paths (`energy_demand_pjm` notebook now
  reports 0.0% NaN paths instead of 100%).
- Embargo is now applied per test row (`[eval_i, eval_i + embargo]`
  unioned across the fold) rather than only after `max(eval)`. For
  contiguous PurgedKFold this is strictly more conservative; for CPCV
  with non-adjacent groups it is the correct generalisation.

### Fixed

- Version desync between `pyproject.toml` and
  `src/purgedcv/__init__.py`. The release workflow now bumps both files
  (alpha-aware), and the new install-smoke test
  `test_packaging_metadata_versions_match_runtime` fails CI if they
  drift again.

## [0.0.4] - 2026-05-17

By v0.0.4 the cumulative feature set of Plans A through D below was
delivered.

### Plan D — Domain D7: statistical metrics

- `probabilistic_sharpe_ratio(returns, benchmark_skill)` — probability that the true Sharpe ratio exceeds a benchmark, corrected for non-normality (Bailey & López de Prado 2012).
- `deflated_sharpe_ratio(returns, n_trials, var_sharpe)` — PSR adjusted for multiple-comparison bias across independent strategy evaluations (Bailey & López de Prado 2014).
- `min_track_record_length(observed_sharpe, target_sharpe, alpha, skew, kurtosis)` — minimum sample size required for PSR to exceed `1 − alpha` at the observed Sharpe; the analytical inverse of PSR.

### Plan C — Domain D6: CPCV backtest path reconstruction

- `reconstruct_paths(fold_predictions, fold_test_indices, n_splits, n_test_groups, n_samples)` — pure function that combines the C(N,K) fold outputs into the C(N−1,K−1) canonical backtest paths described in López de Prado (2018) chapter 12.
- `CombinatorialPurgedCV.backtest_paths(estimator, X, y)` — convenience method that runs the full CPCV fit-predict loop and calls `reconstruct_paths`, returning an `(n_paths, n_samples)` float array with `NaN` for unseen observations.

### Plan B — Domains D4 + D5: splitter framework

- `BaseTemporalSplitter` (D4) — abstract base class wiring `purge` + `apply_embargo` into every fold produced by concrete subclasses; enforces group disjointness when `groups` are supplied.
- `WalkForwardSplit` (D5.1) — sliding-window and expanding-window walk-forward CV; configurable `train_size`, `test_size`, and `step`; `with_times` adapter for fluent construction.
- `PurgedKFold` (D5.2) — contiguous test folds tiling the index space, with purge and embargo applied; degrades to standard `KFold(shuffle=False)` at zero purge/embargo.
- `PurgedGroupKFold` (D5.3) — group-aware variant of `PurgedKFold` that assigns whole groups to folds so no entity leaks across the train/test boundary.
- `CombinatorialPurgedCV` (D5.4) — exhaustive C(N, K) combinatorial fold enumeration for producing multiple backtest paths from a single dataset.
- scikit-learn integration: every splitter satisfies the `sklearn.model_selection` splitter protocol and works inside `cross_val_score`, `GridSearchCV`, and `Pipeline`.

### Plan A — Foundations: Domains D1 + D2 + D3 + D8

- `parse_horizon`, `horizons_overlap`, `validate_times` (D1) — time and horizon utilities; strict validation of monotonicity, NaN-freedom, and chronological ordering.
- `purge` (D2) — drops training rows whose half-open label horizon `[prediction_time, evaluation_time)` overlaps the test horizon; implements AFML Section 7.4.1 Snippet 7.1.
- `apply_embargo` (D3) — drops training rows whose `prediction_time` falls in the post-test asymmetric embargo window `[test_eval_max, test_eval_max + embargo]`.
- `purgedcv.diagnostics` submodule (D8) — `assert_no_temporal_leakage`, `assert_embargo_respected`, `assert_groups_disjoint`, `compute_overlap_fraction` for auditing custom splits.
- Exception hierarchy — `TemporalCVError`, `TemporalLeakageError`, `EmbargoViolationError`, `GroupLeakageError`.
- src-layout Python package using hatchling as the build backend.
- TDD test suite with hypothesis property tests; ruff + mypy strict + pre-commit quality gates.

### Examples (added across 0.0.x development)

- Worked-example notebook gallery on real public data: PhysioNet ICU
  mortality, NASA C-MAPSS turbofan RUL, NOAA GHCN-Daily rainfall, PJM
  hourly load, Binance BTC/USDT, UK Low Carbon London smart meters, USGS
  earthquakes, UCI air quality, Premier League matches, and a controlled
  synthetic leakage proof.

## [0.0.3] - 2026-05-16

Development patch release.

## [0.0.2] - 2026-05-16

Development patch release.

## [0.0.1] - 2026-05-16

First PyPI release.

[Unreleased]: https://github.com/eslazarev/purged-cross-validation/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v1.0.0
[0.1.12]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.12
[0.1.11]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.11
[0.1.10]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.10
[0.1.9]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.9
[0.1.8]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.8
[0.1.7]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.7
[0.1.6]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.6
[0.1.5]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.5
[0.1.4]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.4
[0.1.3]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.3
[0.1.2]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.2
[0.1.1]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.1
[0.1.0]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.1.0
[0.0.9]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.9
[0.0.8]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.8
[0.0.7]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.7
[0.0.4]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.4
[0.0.3]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.3
[0.0.2]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.2
[0.0.1]: https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.1
