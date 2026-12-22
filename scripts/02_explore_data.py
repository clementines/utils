"""
STEP 2 - EXPLORE THE CLEAN DATA
===============================

What this script does
    Summarizes and charts the cleaned prices before any modeling:
      - price history with an adjustable date range
      - distribution of daily returns
      - rolling volatility (how jumpy each ticker has been)
      - correlation of returns between tickers
      - summary statistics: annual return, volatility, worst drawdown
      - a stationarity test (Augmented Dickey-Fuller). Regression models assume the data
        has no persistent trend. Prices usually fail this test and returns usually pass,
        which is why the models in steps 3-5 use returns rather than prices.

Input
    data/processed/prices_clean.csv   (created by step 1)

Output
    reports/02_explore.html

How to run
    python scripts/02_explore_data.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without "pip install -e ."

from consulting_pipeline.reporting import setup_logging  # noqa: E402
from consulting_pipeline.timeseries import diagnostics  # noqa: E402
from consulting_pipeline.timeseries.cleaning import load_clean_prices  # noqa: E402
from consulting_pipeline.viz import bokeh_charts as charts  # noqa: E402

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
INPUT_CSV = REPO_ROOT / "data" / "processed" / "prices_clean.csv"
REPORT_HTML = REPO_ROOT / "reports" / "02_explore.html"
VOLATILITY_WINDOW = 21    # trading days in the rolling volatility window (21 is about one month)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explore cleaned daily prices.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help="Clean price CSV from step 1")
    args = parser.parse_args(argv)

    log = setup_logging("02_explore_data", REPO_ROOT / "logs")

    # Step 1: load the clean prices.
    prices = load_clean_prices(args.input)
    log.info("Loaded %s rows for tickers: %s", f"{len(prices):,}", ", ".join(sorted(prices["ticker"].unique())))

    # Step 2: compute summary tables.
    stats = diagnostics.summary_statistics(prices)
    stationarity = diagnostics.adf_table(prices)
    correlations = diagnostics.return_correlations(prices)

    # Step 3: build the report.
    charts.save_report(
        [
            charts.heading("Step 2: Explore the data", level=1),
            charts.heading("Summary statistics"),
            charts.note(
                "Annual figures assume 252 trading days. max_drawdown is the worst fall from a previous peak. "
                "return_per_unit_risk is annual return divided by annual volatility."
            ),
            charts.table(stats),
            charts.price_chart(prices),
            charts.returns_histogram(prices),
            charts.rolling_volatility_chart(prices, window=VOLATILITY_WINDOW),
            charts.note(
                "Volatility comes in clusters: calm periods and jumpy periods each tend to persist. "
                "That persistence is what makes volatility more predictable than returns (see step 5)."
            ),
            charts.correlation_heatmap(correlations),
            charts.heading("Stationarity check (Augmented Dickey-Fuller test)"),
            charts.note(
                "A p-value below 0.05 means the series looks stationary (no persistent trend). "
                "Model returns, not prices: prices typically fail this test."
            ),
            charts.table(stationarity),
        ],
        REPORT_HTML,
        title="Explore the data",
    )

    four_decimals = "{:.4f}".format
    log.info("Summary statistics:\n%s", stats.to_string(index=False, float_format=four_decimals))
    log.info("Stationarity:\n%s", stationarity.to_string(index=False, float_format=four_decimals))
    log.info("Open the report in your browser: %s", REPORT_HTML)
    log.info("Next step: python scripts/03_linear_regression.py")


if __name__ == "__main__":
    main()
