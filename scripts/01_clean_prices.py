"""
STEP 1 - CLEAN DAILY PRICE DATA
===============================

What this script does
    Reads a CSV of daily prices and fixes the common problems in vendor data:
      - tidies ticker names ("  acme " becomes "ACME")
      - removes duplicate rows
      - inserts any missing business days so gaps are visible
      - finds one-day price spikes (a jump that immediately reverses) and removes them
      - carries the last price forward over short gaps (up to FILL_LIMIT days)
      - checks that prices are positive and dates are in order
      - adds daily returns
    It then writes a data quality report showing exactly what was changed.

Input
    data/sample/prices_daily.csv
    Required columns: date, ticker, close. Optional: volume.

Outputs
    data/processed/prices_clean.csv   cleaned prices, with flags for every change
    reports/01_data_quality.html      open in a browser to review the changes

How to run
    python scripts/01_clean_prices.py
    python scripts/01_clean_prices.py --input path/to/my_prices.csv

What to change
    Edit the CONFIG section below. See docs/HOW_TO_USE_YOUR_OWN_DATA.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without "pip install -e ."

from consulting_pipeline.reporting import setup_logging  # noqa: E402
from consulting_pipeline.timeseries import cleaning  # noqa: E402
from consulting_pipeline.viz import bokeh_charts as charts  # noqa: E402

# ----------------------------------------------------------------------------
# CONFIG - change these values to suit your data
# ----------------------------------------------------------------------------
INPUT_CSV = REPO_ROOT / "data" / "sample" / "prices_daily.csv"
OUTPUT_CSV = REPO_ROOT / "data" / "processed" / "prices_clean.csv"
REPORT_HTML = REPO_ROOT / "reports" / "01_data_quality.html"
FILL_LIMIT = 3            # carry a price forward over gaps of at most this many days
SPIKE_THRESHOLD = 8.0     # how many "typical daily moves" a jump must exceed to count as a spike
SPIKE_WINDOW = 21         # days of history used to measure the typical daily move


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Clean a daily price CSV.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help="Raw price CSV")
    parser.add_argument("--output", type=Path, default=OUTPUT_CSV, help="Where to write clean prices")
    args = parser.parse_args(argv)

    log = setup_logging("01_clean_prices", REPO_ROOT / "logs")
    quality = cleaning.QualityLog()

    # Step 1: load the raw file and check the required columns are there.
    raw = cleaning.load_prices(args.input, quality)
    log.info("Loaded %s rows from %s", f"{len(raw):,}", args.input)

    # Step 2: tidy text, dates, and numbers; remove duplicates.
    df = cleaning.standardize_columns(raw, quality)
    df = cleaning.drop_duplicates(df, quality)

    # Step 3: one row per business day, so missing days become visible blanks.
    df = cleaning.reindex_business_days(df, quality)

    # Step 4: find one-day spikes and blank them out.
    df = cleaning.flag_outliers(df, window=SPIKE_WINDOW, threshold=SPIKE_THRESHOLD, quality=quality)
    df = cleaning.replace_outliers(df, quality)

    # Step 5: fill short gaps; leave long gaps blank on purpose.
    df = cleaning.fill_gaps(df, limit=FILL_LIMIT, quality=quality)

    # Step 6: stop with a clear message if anything is still wrong.
    df = cleaning.validate_prices(df, quality)

    # Step 7: add daily returns and save.
    df = cleaning.compute_returns(df)[list(cleaning.CLEAN_COLUMNS)]
    quality.add("Rows in clean output", len(df))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    # Step 8: build the data quality report.
    summary = quality.to_frame()
    per_ticker = (
        df.groupby("ticker")
        .agg(
            first_date=("date", "min"),
            last_date=("date", "max"),
            rows=("date", "size"),
            filled=("was_filled", "sum"),
            still_blank=("close", lambda s: int(s.isna().sum())),
            spikes_removed=("is_outlier", "sum"),
        )
        .reset_index()
    )
    charts.save_report(
        [
            charts.heading("Step 1: Data quality report", level=1),
            charts.note(
                f"Input file: {args.input.name}. Every change made during cleaning is listed below, "
                "and every changed row is flagged in the clean CSV (columns was_missing, was_filled, is_outlier)."
            ),
            charts.heading("What each cleaning step changed"),
            charts.table(summary, number_format="0,0"),
            charts.heading("Per ticker"),
            charts.table(per_ticker, number_format="0,0"),
            charts.data_quality_timeline(df),
            charts.heading("Clean prices"),
            charts.price_chart(df),
        ],
        REPORT_HTML,
        title="Data quality report",
    )

    log.info("Cleaning summary:\n%s", summary.to_string(index=False))
    log.info("Wrote clean prices to %s", args.output)
    log.info("Open the report in your browser: %s", REPORT_HTML)
    log.info("Next step: python scripts/02_explore_data.py")


if __name__ == "__main__":
    main()
