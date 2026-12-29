# consulting-pipeline

Reusable data cleaning and modeling for consulting work. The default branch is `main`. Clone or download from [github.com/clementines/utils](https://github.com/clementines/utils).

It has two parts:

- **Financial time series scripts** (`scripts/`): numbered, stand-alone Python scripts that clean daily price data with pandas, fit linear, logistic, and generalized linear models with scikit-learn and statsmodels, and produce interactive Bokeh reports you open in a browser.
- **Config-driven pipelines** (`configs/`, `pipeline run`): YAML-defined cleaning jobs for tabular client data (CSV in, cleaned CSV or Parquet out).

## Quickstart (no Python experience needed)

1. Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/).
2. Open a terminal in this folder and run:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   # source .venv/bin/activate     # macOS / Linux
   pip install -e ".[dev]"
   ```

3. Run every modeling step on the included sample data:

   ```bash
   python scripts/run_all.py
   ```

4. Open the HTML files in `reports/` in your web browser. Each report starts with a one-line verdict, then interactive charts (hover, zoom, drag) and tables.

To use exact tested library versions instead, replace step 2's install line with `pip install -r requirements-lock.txt` followed by `pip install -e . --no-deps`.

## The scripts

Each script explains itself at the top of the file (what it does, inputs, outputs, how to run, what to change) and has a `CONFIG` section of settings you can edit. Every script runs with no arguments. Scripts add `src/` to the import path, so they work even if you skip `pip install -e .`.

| Script | What it does | Main output |
| --- | --- | --- |
| `00_make_sample_data.py` | Recreates the sample price file (three tickers, three years, with deliberate data problems) | `data/sample/prices_daily.csv` |
| `01_clean_prices.py` | Fixes duplicates, missing days, price spikes, and messy ticker names; adds returns | `reports/01_data_quality.html` |
| `02_explore_data.py` | Prices, return distributions, volatility, correlations, summary statistics, stationarity test | `reports/02_explore.html` |
| `03_linear_regression.py` | Predicts tomorrow's return; compares with "predict zero" | `reports/03_linear_regression.html` |
| `04_logistic_regression.py` | Predicts the probability of an up day; compares with the historical up-rate | `reports/04_logistic_regression.html` |
| `05_glm.py` | Generalized linear model; default predicts next-week volatility (Gamma). `--family poisson`, `gaussian`, or `binomial` for other targets | `reports/05_glm_<family>.html` |
| `run_all.py` | Runs steps 1 to 5 in order (gamma and poisson GLM by default) | all of the above |

Common options: `--input path/to/file.csv`, `--ticker GLOBEX`, `--splits 5`. Run any script with `--help` to see its options.

Each model run also writes a folder `outputs/<run id>/` with metrics, predictions, coefficients, the full statsmodels summary, a one-page `model_card.md`, and a `manifest.json` recording the input file's fingerprint, settings, library versions, and git commit so the run can be reproduced.

## What the sample results show

On the sample data, the linear and logistic models do **not** beat their simple baselines, while the Gamma volatility model does, in every test period. That is the typical real-world pattern: daily returns are close to unpredictable, but volatility persists and can be forecast. The reports are designed to make that distinction obvious rather than hide it.

## How the analysis protects against common mistakes

- **No look-ahead.** Features use only data available at each day's close; targets are shifted forward; a unit test checks that removing future rows never changes past features.
- **Walk-forward testing.** Models are trained on earlier dates and tested on later ones, several times, never on a random shuffle. Five-day targets use a five-day gap between training and testing.
- **Baselines everywhere.** Every score is shown next to a naive forecast, and the verdict says which won and in how many test periods.
- **Time-series-correct statistics.** Newey-West standard errors, a stationarity test, and variance inflation factors for overlapping features.
- **Data quality as a deliverable.** Every cleaning change is counted in the report and flagged row by row in the clean CSV.

## Using your own data

See [docs/HOW_TO_USE_YOUR_OWN_DATA.md](docs/HOW_TO_USE_YOUR_OWN_DATA.md). Terms used in the reports are explained in [docs/GLOSSARY.md](docs/GLOSSARY.md).

## Project layout

```
scripts/                  # stand-alone, numbered analysis scripts (start here)
data/sample/              # bundled sample price file
data/raw/                 # sample SaaS CSV for the config pipeline
data/processed/           # cleaned data (generated, gitignored)
reports/                  # HTML reports (generated, gitignored)
outputs/                  # per-run metrics, model cards, manifests (generated, gitignored)
docs/                     # how-to guide and glossary
configs/                  # YAML configs for the config-driven pipelines
src/consulting_pipeline/  # shared, tested helper code used by the scripts
  timeseries/             # cleaning, features, diagnostics
  models/                 # linear, logistic, GLM, inference, walk-forward evaluation
  viz/bokeh_charts.py     # interactive charts and HTML reports
  reporting.py            # logging, run manifests, model cards
tests/                    # unit tests and an end-to-end run of every script
```

## Development

```bash
pytest            # unit tests plus an end-to-end run of all scripts
ruff check src scripts tests
```

GitHub Actions runs both on every pull request to `main`, once with the pinned versions in `requirements-lock.txt` and once with the latest compatible versions.

## Config-driven pipelines

These jobs are separate from the numbered modeling scripts. After `pip install -e .`, the `pipeline` command is available.

Synthetic prices demo:

```bash
pipeline run --config configs/clients/saas_demo.yaml
```

Writes parquet to `data/processed/` and a matplotlib chart to `reports/`.

CSV cleaning (SaaS customers): reads `data/raw/saas_customers.csv`, strips whitespace from text columns, and writes `data/processed/saas_customers_clean.csv`.

```bash
pipeline run --config configs/clients/saas_customers.yaml
```

Serve generated reports over HTTP:

```bash
pipeline serve --directory reports --port 8000
```

To add a pipeline step: implement a function in `core/`, `domains/`, `io/`, or `viz/`, register it in `pipeline/steps.py` under `STEP_REGISTRY`, and reference it in a YAML under `configs/clients/`. `configs/base.yaml` holds shared defaults; it is not a runnable job because it has no `steps` list.

`munge.py` and `utils.py` are thin wrappers kept for backward compatibility.

This project is for research and education. Nothing in it is investment advice.
