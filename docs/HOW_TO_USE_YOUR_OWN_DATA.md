# How to use your own data

## 1. Prepare a CSV file

One row per ticker per trading day. Column names are not case-sensitive.

| Column | Required | Example | Notes |
| --- | --- | --- | --- |
| `date` | yes | `2024-03-15` | Any format pandas can read; `YYYY-MM-DD` is safest |
| `ticker` | yes | `ACME` | Any identifier: stock symbol, fund, index, currency pair |
| `close` | yes | `101.25` | Closing price. Use prices adjusted for splits and dividends if you have them |
| `volume` | no | `1250000` | Shares traded. If missing, drop `volume_z_21d` from the feature lists (see step 4) |

Several tickers can share one file. Each ticker needs at least about 6 months of history (the longest feature looks back 63 trading days, and the models need at least 100 usable rows).

If your export has different column names, rename the header row to `date,ticker,close,volume` in Excel or a text editor before running.

## 2. Clean it

```bash
python scripts/01_clean_prices.py --input path/to/your_prices.csv
```

Open `reports/01_data_quality.html` and review what was changed. Things to check:

- **Price spikes removed**: confirm each one really was a data error. A genuine jump that persists (for example after earnings) is kept automatically.
- **Still blank**: gaps longer than `FILL_LIMIT` days (default 3) are left blank on purpose. If your data has known long closures, either fix the source or raise `FILL_LIMIT` in the script's CONFIG section.
- **Missing business days inserted**: the calendar is Monday to Friday. Exchange holidays appear as short gaps and are filled; that is expected.

## 3. Explore and model it

The later steps read the clean file automatically:

```bash
python scripts/02_explore_data.py
python scripts/03_linear_regression.py --ticker YOURTICKER
python scripts/04_logistic_regression.py --ticker YOURTICKER
python scripts/05_glm.py --ticker YOURTICKER
```

Or set `TICKER = "YOURTICKER"` in each script's CONFIG section and run `python scripts/run_all.py`.

## 4. Settings you are most likely to change

Each script has a CONFIG block near the top. The most useful settings:

| Script | Setting | What it controls |
| --- | --- | --- |
| `01_clean_prices.py` | `INPUT_CSV` | Default input file |
| `01_clean_prices.py` | `FILL_LIMIT` | Longest gap (in days) that is filled by carrying the last price forward |
| `01_clean_prices.py` | `SPIKE_THRESHOLD` | How extreme a jump-and-reversal must be to count as a data error (higher = fewer flagged) |
| `03`, `04`, `05` | `TICKER` | Which ticker to model |
| `03`, `04` | `FEATURES` | Model inputs. Pick from the list in the glossary |
| `03`, `04`, `05` | `N_TEST_PERIODS` | Number of walk-forward test windows. Use fewer for short histories |
| `04_logistic_regression.py` | `REGULARIZATION` | Smaller values make a simpler, more cautious model |
| `04_logistic_regression.py` | `THRESHOLD` | Probability above which a day is called "up" in the confusion matrix |
| `05_glm.py` | `FAMILY` | `gamma`, `gaussian`, `poisson`, or `binomial` |

## 5. Read the results

Start with the **Verdict** line at the top of each report. If the model does not beat the baseline, its predictions are not useful, however good the in-sample coefficients look. The `outputs/<run id>/model_card.md` file is a one-page summary suitable for sharing; `manifest.json` records exactly which file and settings produced it.

## Common errors

| Message | Fix |
| --- | --- |
| `missing required column(s)` | Rename your header row to include `date`, `ticker`, `close` |
| `Clean price file not found` | Run `01_clean_prices.py` first |
| `No rows for ticker` | Check spelling; the message lists the tickers that exist. Tickers are upper-cased during cleaning |
| `Only N usable rows` | Use a longer history, fewer test periods, or remove `momentum_63d` from `FEATURES` |
| `failed validation: prices are zero or negative` | Fix or remove those rows in the source file |
