# purgedcv: scikit-learn-compatible purged and combinatorial cross-validation (CPCV) for time-series and financial machine learning in Python

**Honest, leakage-aware cross-validation for time series and quantitative finance:** purged k-fold, embargo, walk-forward, and combinatorial purged CV (CPCV) with backtest-path reconstruction, plus deflated and probabilistic Sharpe ratios.

[![CI](https://github.com/eslazarev/purged-cross-validation/actions/workflows/ci.yml/badge.svg)](https://github.com/eslazarev/purged-cross-validation/actions/workflows/ci.yml)
[![Docs](https://github.com/eslazarev/purged-cross-validation/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/eslazarev/purged-cross-validation/actions/workflows/docs.yml)
[![Coverage](https://codecov.io/gh/eslazarev/purged-cross-validation/branch/main/graph/badge.svg)](https://codecov.io/gh/eslazarev/purged-cross-validation)
[![PyPI version](https://img.shields.io/pypi/v/purgedcv)](https://pypi.org/project/purgedcv/)
[![Conda version](https://img.shields.io/conda/vn/conda-forge/purgedcv)](https://anaconda.org/conda-forge/purgedcv)
[![PyPI downloads](https://static.pepy.tech/badge/purgedcv)](https://pepy.tech/project/purgedcv)
[![PyPI wheel](https://img.shields.io/pypi/wheel/purgedcv)](https://pypi.org/project/purgedcv/#files)

[![Python versions](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/eslazarev/purged-cross-validation/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Checked with mypy](https://www.mypy-lang.org/static/mypy_badge.svg)](https://mypy-lang.org/)
[![CodeFactor](https://www.codefactor.io/repository/github/eslazarev/purged-cross-validation/badge)](https://www.codefactor.io/repository/github/eslazarev/purged-cross-validation)
[![Mentioned in Awesome Quant](https://awesome.re/mentioned-badge.svg)](https://github.com/wilsonfreitas/awesome-quant)
[![pyOpenSci Peer-Reviewed](https://pyopensci.org/badges/peer-reviewed.svg)](https://github.com/pyOpenSci/software-submission/issues/348)

**[Documentation →](https://eslazarev.github.io/purged-cross-validation/)** · **[Example notebooks →](https://github.com/eslazarev/purged-cross-validation/tree/main/examples)** · purge/embargo, walk-forward, and CPCV with PSR/DSR worked end to end on real ICU-mortality, turbofan-RUL, rainfall, and electricity-demand data.

*Cite this software:* see [Citation](#citation) for the Zenodo DOI and a BibTeX entry.

---

## Installation

```bash
pip install purgedcv

# Or from conda-forge (conda or mamba)
conda install -c conda-forge purgedcv
mamba install -c conda-forge purgedcv

# Directly from the repository
pip install git+https://github.com/eslazarev/purged-cross-validation.git
```

Time inputs are framework-agnostic: pandas `Series`/`DatetimeIndex`, NumPy
`datetime64`/`timedelta64` arrays, Python datetime sequences, and Polars
`Series` are accepted. Polars remains optional; inputs are converted to a
one-dimensional NumPy array at the API boundary.

### Using purgedcv with AI coding agents

The repository ships an agent skill in
[`skills/purgedcv/SKILL.md`](skills/purgedcv/SKILL.md). It tells an agent when
purged CV is needed, how to build `evaluation_times`, which splitter to pick,
and which mistakes to avoid. In Claude Code, install it with:

```text
/plugin install purgedcv --marketplace eslazarev/purged-cross-validation
```

Other agents that read the Agent Skills format can use the same folder. For
chat assistants, the documentation is also published as plain text in
[`llms.txt`](https://eslazarev.github.io/purged-cross-validation/llms.txt) and
[`llms-full.txt`](https://eslazarev.github.io/purged-cross-validation/llms-full.txt).
If your question is which splitter to use, start with
[Choosing a splitter](https://eslazarev.github.io/purged-cross-validation/choosing-a-splitter/)
and [Common mistakes](https://eslazarev.github.io/purged-cross-validation/common-mistakes/).

---

## API summary

| Symbol | Domain | Description |
|---|---|---|
| `purge` | D2 | Remove overlapping-horizon training rows |
| `apply_embargo` | D3 | Remove time-, row-, or fraction-based post-test buffers |
| `WalkForwardSplit` | D5.1 | Sliding / expanding walk-forward CV |
| `PurgedKFold` | D5.2 | Contiguous test folds with purge + embargo |
| `PurgedGroupKFold` | D5.3 | Group-aware purged k-fold |
| `CombinatorialPurgedCV` | D5.4 | C(N,K) combinatorial folds |
| `CombinatoriallySymmetricCV` | D5.4 | CSCV: symmetric IS/OOS folds, the PBO substrate |
| `reconstruct_paths` | D6 | Assemble CPCV folds into backtest paths |
| `path_metrics` | D6 | Per-path Sharpe / Calmar / drawdown / return table |
| `PathMetricFn` | D6 | Callback type for custom per-path metrics |
| `probabilistic_sharpe_ratio` | D7 | PSR: P(true SR > benchmark) |
| `deflated_sharpe_ratio` | D7 | DSR: PSR corrected for multiple testing |
| `deflated_sharpe_ratio_full` | D7 | DSR plus the intermediate deflation quantities |
| `DSRDiagnostics` | D7 | Frozen result type returned by `deflated_sharpe_ratio_full` |
| `probability_of_backtest_overfitting` | D7 | PBO via CSCV: how often in-sample selection overfits |
| `PBOResult` | D7 | Frozen result type returned by PBO |
| `PerformanceMetric` | D7 | Callback type for a custom PBO selection metric |
| `min_track_record_length` | D7 | Minimum observations to establish SR |
| `minimum_backtest_length` | D7 | MinBTL: backtest years below which a Sharpe is selection luck |
| `effective_n_trials` | D7 | Independent-trial count for a correlated search, for DSR |
| `optuna_integration.TrialSharpeRecorder` | D7 | Collect per-trial Sharpe variance + effective count for DSR |
| `audit_splitter` | D8 | Per-fold filtering, overlap, block/envelope, and group audit report |
| `diagnostics.*` | D8 | Leakage and embargo audit functions |

---

## Contents

- [Using purgedcv with AI coding agents](#using-purgedcv-with-ai-coding-agents)
- [The problem](#the-problem)
- [Does it actually catch leakage?](#does-it-actually-catch-leakage)
- [Does an honest CV deploy better?](#does-an-honest-cv-deploy-better)
- [What about a market with no real edge?](#what-about-a-market-with-no-real-edge)
- [Splitter comparison](#splitter-comparison)
- [External integrations](#external-integrations)
- [Example notebooks](#example-notebooks)
- [Quickstart](#quickstart)
  - [1. The core primitive: `purge`](#1-the-core-primitive-purge)
  - [2. The post-test buffer: `apply_embargo`](#2-the-post-test-buffer-apply_embargo)
  - [3. Walk-forward CV: `WalkForwardSplit`](#3-walk-forward-cv-walkforwardsplit)
  - [4. Purged k-fold: `PurgedKFold`](#4-purged-k-fold-purgedkfold)
  - [5. CPCV + path reconstruction + metrics: the full workflow](#5-cpcv--path-reconstruction--metrics-the-full-workflow)
- [Methodology references](#methodology-references)
- [Citation](#citation)
- [License](#license)

---

## The problem

Time-series rows can share information. When a label resolves over the next few days, its outcome window overlaps those of nearby rows, so a shuffled split can put overlapping labels into training and test sets. Rows immediately after a test window may also be serially dependent on it. `purgedcv` removes label overlap and supports a post-test embargo chosen for the task. These controls do not guarantee independence or prevent every form of leakage.

Why this package? `purgedcv` brings label-aware splitting, group separation, CPCV path reconstruction, and fold diagnostics into one MIT-licensed package. It uses the scikit-learn splitter interface, so you can use it in an existing model-selection workflow. The [methodology guide](https://eslazarev.github.io/purged-cross-validation/methodology/) explains its scope and links to related projects.

---

## Does it actually catch leakage?

A controlled check on synthetic data whose target is built so that **no feature can predict it**. The honest out-of-sample score must never be positive. Naive shuffled k-fold runs against `PurgedKFold` side by side ([examples/synthetic_leakage_proof.ipynb](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/synthetic_leakage_proof.ipynb), deterministic, no downloads; run it in your browser: [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/evgeniilazarev/when-cross-validation-lies-a-controlled-study-on)):

| model | naive shuffled KFold R² | PurgedKFold R² |
|---|--:|--:|
| predict-the-mean (reference) | -0.01 | -0.13 |
| k-NN | **0.83** | -1.48 |
| RandomForest | **0.91** | -1.87 |

Train/test label overlap: **100% under naive → 0% under PurgedKFold**.

![Out-of-sample R² on an unpredictable target: naive shuffled KFold scores far above zero (fabricated), PurgedKFold collapses below it.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/synthetic_leakage_proof.png)

Naive CV reports R² ≈ 0.83–0.91 on a target nothing can predict. That is pure leakage from the overlap. `PurgedKFold` removes the overlap and the fabricated skill collapses below a predict-the-mean baseline. The negative number is not the point; *no positive skill* is the correct answer, and only the purged split reports it. The library does not make models look better; it stops them looking better than they are.

---

## Does an honest CV deploy better?

Same kind of question, opposite framing: on a partially predictable real task, does `PurgedGroupKFold` pick a model that deploys better than naive shuffled `KFold`? UK Low Carbon London smart meters, 48 households for model selection, 12 truly held-out households for deployment ([examples/selection_regret_lcl.ipynb](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/selection_regret_lcl.ipynb)):

| selection method     | picked model  | deployment MAE | deployment R² |
|----------------------|---------------|---------------:|--------------:|
| naive shuffled KFold | RF d=None     | 2.638 kWh      | +0.759        |
| PurgedGroupKFold     | Ridge α=0.01  | **2.464 kWh**  | **+0.783**    |

The honest-selected model deploys at **6.6% lower MAE** on the 12 unseen households. Across **30 random 48/12 household partitions**, honest wins every single one: naive picks deep RandomForest in all 30, honest picks Ridge in all 30, and the honest selection deploys better in all 30:

| | value |
|---|---|
| Honest deploys better | **30 / 30** partitions |
| Naive selector regret, median (IQR) | 0.28 kWh (0.18 to 0.52) |
| Honest selector regret, median (IQR) | **0** (exactly zero) |
| Naive − honest MAE, median | 0.28 kWh (**13.3% relative**) |
| Range | 0.11 to 1.79 kWh |

Plain `sklearn.GroupKFold` gives the same selection as `PurgedGroupKFold` here: the effect is a property of group-aware validation, not of a specific package ([`examples/selection_regret_lcl_seeds.py`](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/selection_regret_lcl_seeds.py)).

![Honest CV deploys better on new LCL households: naive shuffled KFold picks deep RandomForest and deploys at 2.638 kWh; PurgedGroupKFold picks Ridge and deploys at 2.464 kWh.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/selection_regret_lcl.png)

The naive selector picks deep RandomForest because the household-identifier feature lets it memorise per-household baselines inside the shuffled CV. On truly unseen households that feature is useless and the model collapses. An ablation that removes the identifier flattens the gap to zero. A second variant replaces the raw identifier with a **causal target-mean encoding** of the customer's average load (the kind of feature a careful practitioner would use): the gap reproduces at median 0.2154 kWh (10.1% relative, 29/30 wins), confirming the effect is not an artifact of the contrived identifier ([`examples/selection_regret_lcl_targetenc.py`](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/selection_regret_lcl_targetenc.py)).

---

## What about a market with no real edge?

On a task where no honest model has predictive power (daily BTC/USDT 2021-2023 with ordinary technical features), the question changes from "does honest CV pick a better model" to "does honest CV stop me from picking a worse one" ([examples/selection_regret_crypto.ipynb](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/selection_regret_crypto.ipynb)):

|                                    | naive shuffled KFold | PurgedKFold      |
|------------------------------------|----------------------|------------------|
| picked model                       | RF d=None            | Ridge α=100      |
| deployment R² (180 held-out bars)  | -1.64                | +0.011           |
| deployment Sharpe                  | **-0.77**            | **-0.26**        |

Both strategies lose money over the sideways-down deployment window; the naive pick loses three to five times more per unit of risk. Direction stable across 5 seeds. The library's value on a no-edge market is loss avoidance rather than gain.

![Honest CV avoids the overfitter on crypto: cumulative log-return curves for naive-selected RandomForest, PurgedKFold-selected Ridge, and buy-and-hold over a 180-bar held-out window.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/selection_regret_crypto.png)

## Splitter comparison

A forecast made on Tuesday can resolve before one made on Monday.
Which rows can you use for training on Wednesday?
The [splitter comparison](docs/splitter-comparison.md) checks the actual indices
against the time each answer became available. A second experiment checks
whether two visits by the same participant can cross the split.

## External integrations

- [FactorAtlas](https://github.com/karasumikura/FactorAtlas/blob/60833541f49d371510dace923411b302fdc89fee/core/cpcv_eval.py#L32-L55)
  uses a [vendored subset of purgedcv](https://github.com/karasumikura/FactorAtlas/blob/60833541f49d371510dace923411b302fdc89fee/README.md#L165-L170)
  to split panel data for factor evaluation.
- [AegisQuant](https://github.com/raghavbadhwar/AegisQuant/blob/0613dbcc12676264b3ea39e27762f6cf3543be7b/aegis/research_lab/purgedcv_adapter.py#L24-L45)
  provides an optional adapter that calls `PurgedKFold` and returns train and test indices.

## Example notebooks

Fifteen notebooks in [`examples/`](https://github.com/eslazarev/purged-cross-validation/tree/main/examples) run on `pip install "purgedcv[examples]"`. Each one downloads its data on the first run and caches it, so later runs work offline. The [examples page](https://eslazarev.github.io/purged-cross-validation/examples/) in the documentation has longer descriptions, and the [examples README](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/README.md) lists data sources and licences.

| Notebook | Data | What it shows |
|----------|------|---------------|
| [synthetic_leakage_proof](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/synthetic_leakage_proof.ipynb) | Synthetic, no download | A target nothing can predict. Shuffled k-fold scores R² above 0.8; `PurgedKFold` brings the label overlap to zero and the score below the mean baseline. |
| [cv-leakage-controlled-study](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/cv-leakage-controlled-study.ipynb) | Synthetic, no download | The same zero-skill setup over 30 realisations, comparing shuffled and unshuffled KFold, walk-forward, and purged k-fold. |
| [ohlc_trading_signal](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/ohlc_trading_signal.ipynb) | BTC/USDT daily bars | A 20-bar forward return. Shuffled k-fold reports R² near +0.85; `PurgedKFold` takes it to about -1.2. |
| [earthquake_magnitude_leakage](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/earthquake_magnitude_leakage.ipynb) | USGS M5+ catalogue | Magnitudes that cannot be predicted from the past. Shuffled k-fold still prints R² = +0.65; purged, blocked, and walk-forward splits do not. |
| [air_quality_clock_leakage](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/air_quality_clock_leakage.ipynb) | UCI air quality | One cumulative-hour counter sends shuffled R² from 0.07 to 0.99 while the purged and walk-forward scores stay put. |
| [uk_smart_meter_lcl](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/uk_smart_meter_lcl.ipynb) | Low Carbon London smart meters | The temporal leak is small (about 1.6 %). The leak that matters is across households (about 6 %). |
| [selection_regret_lcl](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/selection_regret_lcl.ipynb) | Low Carbon London smart meters | Model selection on 48 households, deployment on 12 unseen ones. `PurgedGroupKFold` picks the model that deploys better. |
| [model_comparison_honest_cv](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/model_comparison_honest_cv.ipynb) | BTC/USDT daily bars | Six candidate models. After the Deflated Sharpe Ratio corrects for the number of trials, none of them clears 0.95. |
| [selection_regret_crypto](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/selection_regret_crypto.ipynb) | BTC/USDT daily bars | Selection on a market with no edge, judged on a frozen 180-bar deployment window. |
| [epl_match_prediction](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/epl_match_prediction.ipynb) | Premier League matches | Calibration drift across seasons rather than a headline accuracy gap. |
| [backtest_overfitting_audit](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/backtest_overfitting_audit.ipynb) | BTC/USDT daily bars + Optuna | A 400-trial search audited with PBO, effective-trial DSR, `minimum_backtest_length`, CPCV paths, and `path_metrics`. |
| [clinical_mortality_physionet](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/clinical_mortality_physionet.ipynb) | PhysioNet ICU records | `PurgedGroupKFold` holding whole patients out. |
| [predictive_maintenance_nasa](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/predictive_maintenance_nasa.ipynb) | NASA C-MAPSS turbofans | Remaining useful life with an expanding `WalkForwardSplit`. |
| [precipitation_noaa](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/precipitation_noaa.ipynb) | NOAA GHCN-Daily rainfall | `PurgedKFold` with a purge horizon and an embargo on a one-day-ahead regression. |
| [energy_demand_pjm](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/energy_demand_pjm.ipynb) | PJM hourly load | CPCV backtest paths with PSR, DSR, and MinTRL, following section 7.4.1 of *Advances in Financial Machine Learning*. |

---

## Quickstart

### 1. The core primitive: `purge`

`purge` removes training observations that share data with the test set. Here a model uses a 5-day sliding feature window to predict the next day, so every observation occupies a 5-day span and the spans of neighbours overlap. Any training observation whose window reaches into the test period has already seen test data and must be dropped.

```python
import numpy as np
import pandas as pd
from purgedcv import purge

WINDOW = 5  # feature look-back in days

# 16 days of data; each observation uses a 5-day window to predict the next day
days        = pd.date_range("2024-01-01", periods=16, freq="D")
predict_day = np.arange(WINDOW + 1, len(days) + 1)                    # 11 observations
pred        = pd.Series([days[d - WINDOW - 1] for d in predict_day])  # first feature day
evalu       = pd.Series([days[d - 1] for d in predict_day])           # label day

train_idx = np.arange(0, 7)    # observations predicting days 6..12
test_idx  = np.arange(7, 11)   # observations predicting days 13..16

# Drop training observations whose 5-day feature window overlaps the test window
kept_idx   = purge(train_idx, test_idx, pred, evalu)
purged_idx = np.setdiff1d(train_idx, kept_idx)

print(f"Kept:   {kept_idx.tolist()}")    # [0, 1, 2]    -> predict days 6, 7, 8
print(f"Purged: {purged_idx.tolist()}")  # [3, 4, 5, 6] -> predict days 9, 10, 11, 12
```

Each bar below is one observation's 5-day feature window. The four red bars cross into the test window (dashed line): their features overlap the test period, so `purge` drops them. The three green bars stay fully before it; `→ day 8` only touches the boundary and is kept, because label horizons are half-open.

![Purge on a 5-day sliding window: training observations whose feature window overlaps the test window are dropped, leaving a clean gap before the test block.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/purge_example.png)

---

### 2. The post-test buffer: `apply_embargo`

`apply_embargo` is the second leakage guard. Where `purge` removes label overlap, embargo drops a fixed buffer of training rows right *after* the test fold; their features are still serially correlated with the test period, so they leak even when their labels do not. The buffer extends only after the test, never before it.

```python
import numpy as np
import pandas as pd
from purgedcv import apply_embargo

# 16 daily rows; each label resolves 1 day later
n     = 16
pred  = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))
evalu = pred + pd.Timedelta(days=1)

test_idx  = np.arange(6, 10)                                      # test block in the middle
train_idx = np.concatenate([np.arange(0, 6), np.arange(10, 16)])  # train before and after

# Drop training rows whose prediction time falls in the post-test buffer
kept_idx      = apply_embargo(train_idx, test_idx, pred, evalu, embargo=pd.Timedelta(days=3))
embargoed_idx = np.setdiff1d(train_idx, kept_idx)

print(f"Kept:      {kept_idx.tolist()}")       # [0, 1, 2, 3, 4, 5, 14, 15]
print(f"Embargoed: {embargoed_idx.tolist()}")  # [10, 11, 12, 13]
```

Each bar below is one row's label horizon. Every training row whose start falls inside the orange `+3d` buffer after the test is dropped; rows before the test are untouched. The 1-day label horizon leaves `purge` nothing to do here, so the split is cleaned by embargo alone.

![apply_embargo on a mid-series test block: training rows whose prediction time falls inside the post-test buffer are dropped, while rows before the test are kept.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/embargo_example.png)

The buffer can use exactly one of three units:

| Parameter | Meaning |
|---|---|
| `embargo="3D"` | Drop rows inside the three-day window after each test block |
| `embargo_observations=10` | Drop the next 10 row positions after each test block |
| `embargo_fraction=0.01` | Drop the next `floor(n_samples * 0.01)` row positions |

Observation and fractional modes are useful for bar-based datasets where
"the next 10 bars" is more stable than a wall-clock duration. For CPCV, each
non-adjacent test block gets its own local embargo window. Supplying more than
one mode raises `ValueError` rather than silently choosing one.

`WalkForwardSplit` accepts these options for API consistency, but its train
rows are strictly before each test fold, so a post-test embargo is a no-op;
use `purge_horizon` for its pre-test boundary.

---

### 3. Walk-forward CV: `WalkForwardSplit`

`WalkForwardSplit` walks the train/test split forward in time: every fold trains only on data *before* its test block, the way a model is actually deployed. Purge is applied automatically on each fold; an asymmetric post-test embargo has no rows to remove in this layout. Use `window="expanding"` to keep all history, or `window="sliding"` to cap training at a fixed-size recent window.

```python
import numpy as np
import pandas as pd
from purgedcv import WalkForwardSplit

# 24 daily rows; each label resolves 2 days later
n     = 24
pred  = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))
evalu = pred + pd.Timedelta(days=2)
X     = np.zeros((n, 1))

# Expanding window: every fold trains on all data before its test block.
# purge_horizon drops the training rows whose label overlaps each test fold.
cv = WalkForwardSplit(
    n_splits=3,
    test_size=4,
    window="expanding",          # or "sliding" with train_size=...
    prediction_times=pred,
    evaluation_times=evalu,
    purge_horizon="2D",
)

for i, (train_idx, test_idx) in enumerate(cv.split(X), 1):
    print(f"fold {i}: train {train_idx[0]}..{train_idx[-1]}  test {test_idx[0]}..{test_idx[-1]}")
# fold 1: train 0..8   test 12..15
# fold 2: train 0..12  test 16..19
# fold 3: train 0..16  test 20..23
```

Three folds tile the end of the series. Each fold trains on the past and tests on the next block; the red purge gap right before each test is removed automatically. *Expanding* grows the training set every fold; *sliding* keeps it a fixed size and moves it forward.

![WalkForwardSplit over 24 rows: three folds, each training before its test block, with the purge gap removed; shown for both the expanding and the sliding training window.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/walkforward_example.png)

---

### 4. Purged k-fold: `PurgedKFold`

A drop-in replacement for `KFold` for time-series data. Test folds tile the whole series contiguously, so most folds sit inside the data and the training set wraps around them on both sides. Purge and embargo are applied automatically on every fold.

```python
import numpy as np
import pandas as pd
from purgedcv import PurgedKFold

# 24 daily rows; each label resolves 2 days later
n     = 24
pred  = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D"))
evalu = pred + pd.Timedelta(days=2)
X     = np.zeros((n, 1))

# 4 contiguous test folds; purge + embargo applied automatically per fold
cv = PurgedKFold(
    n_splits=4,
    prediction_times=pred,
    evaluation_times=evalu,
    purge_horizon="2D",
    embargo="2D",
)

for i, (train_idx, test_idx) in enumerate(cv.split(X), 1):
    print(f"fold {i}: test {test_idx[0]}..{test_idx[-1]}  train rows {len(train_idx)}")
# fold 1: test 0..5    train rows 14
# fold 2: test 6..11   train rows 11
# fold 3: test 12..17  train rows 11
# fold 4: test 18..23  train rows 15
```

For a bar-count policy, replace `embargo="2D"` with either
`embargo_observations=2` or, for example, `embargo_fraction=0.01`.

Each test fold is a contiguous block. A middle fold trains on data both before and after it; the red purge gap before the test and the orange purge + embargo buffer after it are removed automatically, so no training row leaks into the fold.

![PurgedKFold over 24 rows: four contiguous test folds, the training set wrapping around each, with the purge gap before and the embargo buffer after removed.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/purgedkfold_example.png)

All four splitters (`WalkForwardSplit`, `PurgedKFold`, `PurgedGroupKFold`, `CombinatorialPurgedCV`) implement the scikit-learn splitter protocol. Pass the splitter through `cv=` to `cross_val_score` or `GridSearchCV`. If your model uses a `Pipeline`, pass the pipeline as the estimator.

---

### 5. CPCV + path reconstruction + metrics: the full workflow

Combinatorial Purged CV produces C(N, K) folds that tile into multiple out-of-sample backtest paths. The metric functions then evaluate a strategy's realised returns for statistical significance and selection bias.

![C(6, 2) = 15 splits over 6 blocks tile into 5 backtest paths. Top panel: each split tests 2 blocks, and the number in a test cell is the path that block's out-of-sample prediction feeds. Bottom panel: the 5 reconstructed paths, each cell labelled with the split that produced that block's prediction.](https://raw.githubusercontent.com/eslazarev/purged-cross-validation/main/.github/images/cpcv_example.png)

The split-to-path assignment in the figure comes straight from `cv.split` and `reconstruct_paths`, so it matches what the code below produces.

```python
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from purgedcv import (
    CombinatorialPurgedCV,
    probabilistic_sharpe_ratio,
    min_track_record_length,
)

rng   = np.random.default_rng(42)
n     = 120
pred  = pd.Series(pd.date_range("2023-01-01", periods=n, freq="D"))
evalu = pred + pd.Timedelta(days=2)
X     = rng.standard_normal((n, 3))
y     = X @ np.array([0.5, -0.3, 0.2]) + rng.standard_normal(n) * 0.1

# N=6, K=2  →  C(6,2) = 15 folds  →  C(5,1) = 5 backtest paths
cv = CombinatorialPurgedCV(
    n_splits=6,
    n_test_groups=2,
    prediction_times=pred,
    evaluation_times=evalu,
)

# paths.shape == (n_paths, n_samples); NaN where a sample was not OOS in that path
paths = cv.backtest_paths(DummyRegressor(strategy="mean"), X, y)
print(f"Backtest paths: {paths.shape}")  # (5, 120)

# PSR evaluates one strategy's realised RETURN series (not the prediction paths
# above, which are model outputs, not returns). Shown on a synthetic daily series:
strategy_returns = rng.normal(0.0008, 0.01, 504)
psr = probabilistic_sharpe_ratio(strategy_returns, benchmark_skill=0.0)
print(f"PSR: {psr:.3f}")  # P(true Sharpe > 0)

# MinTRL: observations needed to show an observed Sharpe beats a benchmark at
# 95% confidence. The Sharpes and the count share one frequency, so a high
# per-bar Sharpe (0.7) needs few bars.
n_min = min_track_record_length(
    observed_sharpe=0.7, target_sharpe=0.5, alpha=0.05, skew=0.0, kurtosis=3.0
)
print(f"MinTRL: {int(n_min)} observations")
```

For the full selection-bias workflow on a real search, the Deflated Sharpe Ratio with the correct `var_sharpe`, `effective_n_trials` for correlated Optuna trials, `minimum_backtest_length`, and PBO are worked end to end on real BTC/USDT data in [`examples/backtest_overfitting_audit.ipynb`](https://github.com/eslazarev/purged-cross-validation/blob/main/examples/backtest_overfitting_audit.ipynb). The Deflated Sharpe Ratio deflates by the number of strategy *configurations* searched (not the number of CPCV paths), with `var_sharpe` estimated from the spread of trial Sharpes rather than assumed.

Section 4 of the [documentation quickstart](https://eslazarev.github.io/purged-cross-validation/quickstart/#4-checking-a-search-own-fit-loop-cscv-pbo-and-minbtl) covers the remaining selection tools on small synthetic data: `reconstruct_paths` for your own per-fold fitting loop, `CombinatoriallySymmetricCV` with PBO, and `minimum_backtest_length`.

---

## Methodology references

- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. Chapters 7 (purge/embargo) and 12 (CPCV).
- Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient Frontier. *Journal of Risk*, 15(2).
- Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality. *Journal of Portfolio Management*, 40(5).

---

## Contributing and development

Bug reports, feature requests, and pull requests are welcome. The full
development setup, the local gates (`ruff`, `black`, `mypy --strict`,
`pytest`, `mkdocs build --strict`), the end-to-end test convention, and the
prose-quality gate are documented in [CONTRIBUTING.md](https://github.com/eslazarev/purged-cross-validation/blob/main/CONTRIBUTING.md).
Conduct is governed by the [Contributor Covenant](https://github.com/eslazarev/purged-cross-validation/blob/main/CODE_OF_CONDUCT.md);
security reports go through [SECURITY.md](https://github.com/eslazarev/purged-cross-validation/blob/main/SECURITY.md).

## Use of generative AI

This project was developed with the help of AI coding assistants.
They were used to draft and refactor implementation code, expand the test
suite, and edit documentation. The methodology, the public API design, the
choice and execution of every experiment, and all reported numbers are the
author's own: each empirical result in this repository comes from a script
in `examples/` or `tools/` that is committed and reproducible, and the
numbers were verified against those runs rather than generated as text.

## Citation

If you use `purgedcv` in research, please cite the software archive on Zenodo. The DOI below always resolves to the latest release; each release also has its own DOI on the [Zenodo record](https://doi.org/10.5281/zenodo.20312695), which is the one to cite when you need to pin a version. [`CITATION.cff`](https://github.com/eslazarev/purged-cross-validation/blob/main/CITATION.cff) holds the same metadata, and GitHub turns it into the "Cite this repository" button.

```bibtex
@software{lazarev_purgedcv,
  author    = {Lazarev, Evgenii},
  title     = {purgedcv: scikit-learn-compatible purged and combinatorial
               cross-validation for time-series and financial machine learning},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20312695},
  url       = {https://github.com/eslazarev/purged-cross-validation}
}
```

The accompanying preprint, which has not been peer reviewed, can be cited as:

```bibtex
@misc{lazarev_purgedcv_preprint,
  author    = {Lazarev, Evgenii},
  title     = {purgedcv: Label-Aware Cross-Validation for Overlapping-Horizon
               Prediction in Python},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20323362},
  note      = {Preprint}
}
```

## License

MIT. See [LICENSE](https://github.com/eslazarev/purged-cross-validation/blob/main/LICENSE).
