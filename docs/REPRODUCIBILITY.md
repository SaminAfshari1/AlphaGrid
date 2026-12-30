# Reproducing AlphaGrid

## Installation and synthetic run

Clone the repository into a new directory and create a local environment. The code requires Python 3.11 or newer; the recorded historical work used Python 3.12. The optional ML dependencies install PyTorch and scikit-learn.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,ml]'
python -m pytest
python -m alphagrid portfolio --periods 1250 --train-obs 500 --val-obs 200 --test-obs 200 --population 4 --generations 1 --output reports/synthetic_demo
```

The synthetic run needs no historical data or exchange account. Its dashboard illustrates the report format. It should not be used to infer profitability. The Python package metadata remains at the inherited internal version; the research release is identified separately by its Git tag.

## Historical reproduction

The main dataset uses BTC, ETH, SOL, BNB, XRP, ADA, LINK, AVAX, DOT and DOGE spot pairs, quoted in USDT. It covers complete months from April 2023 to December 2025. The download script uses public monthly archives; it does not require exchange credentials. The data is not included with the source release.

```bash
python scripts/download_ohlcv.py
python scripts/audit_ohlcv.py
bash scripts/run_specialised.sh
```

The audit should establish an aligned sequence of 24,144 candles per asset and 24,071 advanced-feature observations, with 40 features per asset. Check all recorded source/data hashes before interpreting results as a reproduction. Changes to upstream files, libraries or execution hardware can affect results. The NumPy deprecation warning observed in the original audit did not prevent successful validation.

The specialised run trains several models across six chronological folds and reserves the final 4,320 observations. It creates its report in `reports/crypto10_v176_specialised_validation`. Reports cannot be overwritten by the main CLI; use a new directory or a separate clone for independent runs. Training is compute-intensive and can take substantially longer than the synthetic test.

## Final evaluation procedure

For replication of the recorded research workflow:

```bash
python experiments/freeze_release_candidate_v0200.py
python experiments/evaluate_release_candidate_v0201.py
```

The freeze script fits the designated final model using pre-holdout observations, records settings and hashes and writes a numerical model artefact. The evaluation script checks the frozen files and chronology before running the fixed comparison. Read the experiment source and any required local report paths before running it. Some earlier experiments depend on decision traces from previous research runs and the earlier recovered historical segments; these are not contained in this release.

The final holdout dates are already known to the project. These commands reproduce the historical experiment, **not a new blind test**. Do not change the model or risk budget and then represent an improvement on these same dates as independent evidence.

## Data and model integrity

The initial publication preserves the relevant executable source from the evaluated local checkout, alongside recovered aggregate outputs. It does not redistribute the original OHLCV CSV files, the NPZ weights, large individual decision traces or local checkpoints. As a result, the original frozen artefact hash can be recorded and compared if that artefact is available, but a public reader must retrain rather than loading the original exact checkpoint.

Different versions of numerical libraries or hardware can affect floating-point results and training reproducibility. Report a new run's actual environment and hashes; do not silently substitute older reported metrics. The recorded publication output includes `docs/v1_research/provenance.json` and aggregate CSVs. The source-hash record, where available, identifies sources verified during publication staging.

## Working with results

- Open `docs/v1_research/dashboard.html` locally for the recorded release dashboard.
- Use `holdout_summary.csv` for the final model comparison.
- Use `development_comparison.csv` to examine the earlier sizing comparison.
- Do not confuse the arithmetic mean of individual fold equivalents with the geometric monthly equivalent of compounded returns.
- Run later experiments in fresh directories and keep the frozen research report unchanged.

The repository provides an auditable methodology and documented experimental findings, not a production exchange client. It should not be used to submit market orders.
