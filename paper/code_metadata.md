# Code metadata

## Reproduce the JOSS comparisons

Run the following command from the repository root at the manuscript revision.
The runner uses Git and uv to install the comparison packages in isolated
Python 3.12 environments. It uses the local purgedcv source and bundled BTC horizons.

```bash
sh examples/validation/run.sh
```

The runner checks BTC counts for skfolio, timeseriescv 0.2 and QuantOwl.
It verifies that the pinned Git revision of timeseriescv rejects the BTC series.
It also compares training indices for matched participant groups.

The offline tests check the scikit-learn and purgedcv walk-forward counts.
The opt-in test checks the GroupKFold overlaps with scikit-learn 1.9.1.
Run both from the repository root after installing the test dependencies.

```bash
PURGEDCV_CHECK_COMPARISONS=1 pytest -q tests/e2e/test_validation_comparison.py
```

See [the comparison guide](../docs/splitter-comparison.md) for the eligibility
rules and the shorter CI run.

With the local package already installed, run the core examples offline.
These commands omit the external comparisons that require uv.

```bash
python examples/validation/windows.py
python examples/validation/groups.py
```

## Additional checks and benchmarks

The following checks and benchmarks are separate from the JOSS results.
Install the project dependencies before running the tests.

```bash
python -m pip install -e ".[dev,docs,optuna]"
pytest -q
ruff check .
black --check src tests tools examples/_lcl_harness.py
mypy src tests
```

To run the synthetic example with Jupyter and the separate competitor benchmark:

```bash
jupyter nbconvert --to notebook --execute --stdout \
  --ExecutePreprocessor.kernel_name=python3 \
  examples/synthetic_leakage_proof.ipynb > /tmp/purgedcv-synthetic.ipynb
python tools/competitor_benchmark.py --core-only --out-dir /tmp/competitor
```

For the Low Carbon London benchmark, set `LCL_RAW_DIR` to the directory
containing the raw CSV files (about 8 GB).

```bash
python tools/lcl_full_benchmark.py --raw-dir "${LCL_RAW_DIR:?Set LCL_RAW_DIR}" --k 20 --n 60 --seed 0
```

## Historical SoftwareX metadata

The tables below describe the earlier SoftwareX submission.

| Nr. | Code metadata description | Value |
|---|---|---|
| C1 | Current code version | v0.0.5 |
| C2 | Permanent link to code/repository used for this code version | <https://github.com/eslazarev/purged-cross-validation/releases/tag/v0.0.5> |
| C3 | Permanent link to Reproducible Capsule | n/a |
| C4 | Legal Code License | MIT |
| C5 | Code versioning system used | git |
| C6 | Software code languages, tools, and services used | Python 3.10+; runtime dependencies: numpy ≥ 1.24, pandas ≥ 2.0, scikit-learn ≥ 1.3, scipy ≥ 1.10; development: pytest, hypothesis, ruff, mypy (strict), pandas-stubs, pre-commit; build: hatchling; docs: MkDocs Material, mkdocstrings; CI: GitHub Actions |
| C7 | Compilation requirements, operating environments & dependencies | Pure Python; no compilation step. Tested on CPython 3.10, 3.11, 3.12, 3.13, 3.14 (ubuntu-latest). Cross-platform (Linux, macOS, Windows). |
| C8 | If available, Link to developer documentation/manual | <https://eslazarev.github.io/purged-cross-validation/> |
| C9 | Support email for questions | <elazarev@gmail.com> |

## Software metadata (where applicable to a pure-Python library)

| Nr. | Software metadata description | Value |
|---|---|---|
| S1 | Current software version | v0.0.5 |
| S2 | Permanent link to executables of this version | <https://pypi.org/project/purgedcv/0.0.5/> (wheel + sdist published by the release workflow) |
| S3 | Legal Software License | MIT |
| S4 | Computing platforms / Operating Systems | Linux, macOS, Windows (any CPython 3.10+) |
| S5 | Installation requirements & dependencies | `pip install purgedcv` (base); optional extras `[dev]`, `[docs]`, `[examples]` |
| S6 | If available, link to user manual | <https://eslazarev.github.io/purged-cross-validation/> |
| S7 | Support email for questions | <elazarev@gmail.com> |
