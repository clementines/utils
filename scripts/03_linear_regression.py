"""
STEP 3 - LINEAR REGRESSION: PREDICT TOMORROW'S RETURN
=====================================================

What this script does
    Tries to predict tomorrow's return for one ticker from information known today
    (recent returns, volatility, momentum, volume), and tests whether that beats the
    simplest possible forecast: "tomorrow's return will be zero".

    1. Builds features from past data only, so the model never sees the future.
    2. Walk-forward test: trains on earlier dates, predicts the next block of dates,
       and repeats. This mimics using the model for real, one period at a time.
    3. Compares the model with the zero-return baseline in every test period.
    4. Fits one statsmodels regression on all dates to show which features matter, with
       Newey-West standard errors (they stay valid when errors are correlated over time).
    5. Checks overlapping features with the variance inflation factor (VIF).

    Daily returns are close to unpredictable. "Does not beat the baseline" is a normal,
    honest result and is exactly what this script is built to reveal.

Input
    data/processed/prices_clean.csv   (created by step 1)

Outputs
    reports/03_linear_regression.html   interactive report
    outputs/<run id>/                   metrics, predictions, coefficients, model summary,
                                        model card, and a manifest for reproducing the run

How to run
    python scripts/03_linear_regression.py
    python scripts/03_linear_regression.py --ticker GLOBEX
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without "pip install -e ."

from consulting_pipeline import reporting  # noqa: E402
from consulting_pipeline.models import evaluation, inference, linear  # noqa: E402
from consulting_pipeline.timeseries import features as feat  # noqa: E402
from consulting_pipeline.timeseries.cleaning import load_clean_prices  # noqa: E402
from consulting_pipeline.viz import bokeh_charts as charts  # noqa: E402

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
INPUT_CSV = REPO_ROOT / "data" / "processed" / "prices_clean.csv"
REPORT_HTML = REPO_ROOT / "reports" / "03_linear_regression.html"
OUTPUT_ROOT = REPO_ROOT / "outputs"
TICKER = "ACME"
FEATURES = list(feat.DEFAULT_FEATURES)   # or list your own, e.g. ["log_ret", "vol_21d"]
TARGET = feat.TARGET_NEXT_RET
N_TEST_PERIODS = 5                       # number of walk-forward test windows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Linear regression for next-day returns.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help="Clean price CSV from step 1")
    parser.add_argument("--ticker", default=TICKER, help=f"Ticker to model (default {TICKER})")
    parser.add_argument("--splits", type=int, default=N_TEST_PERIODS, help="Number of walk-forward test periods")
    args = parser.parse_args(argv)

    log = reporting.setup_logging("03_linear_regression", REPO_ROOT / "logs")
    run_id = reporting.make_run_id(f"linear_{args.ticker}")
    run_dir = OUTPUT_ROOT / run_id
    manifest = reporting.RunManifest.start(
        run_id, Path(__file__).name, args.input,
        {"ticker": args.ticker, "features": FEATURES, "target": TARGET, "splits": args.splits},
        REPO_ROOT,
    )

    # Step 1: load clean prices and build features and targets.
    prices = load_clean_prices(args.input)
    data = feat.make_targets(feat.add_all_features(prices))
    frame = feat.build_model_frame(data, FEATURES, TARGET, ticker=args.ticker)
    log.info("%s usable rows for %s from %s to %s", len(frame), args.ticker,
             frame["date"].min().date(), frame["date"].max().date())

    # Step 2: walk-forward test against the "predict zero" baseline.
    result = evaluation.walk_forward_evaluate(
        frame, FEATURES, TARGET,
        fit_predict=linear.linear_fit_predict,
        baseline_predict=evaluation.zero_baseline,
        metric_fn=evaluation.regression_metrics,
        n_splits=args.splits,
    )
    summary = result.summary()
    verdict = evaluation.baseline_verdict(result, "rmse", "predict a zero return")

    # Step 3: full-sample regression for interpretation (standardized inputs, Newey-West errors).
    ols = linear.fit_ols(inference.standardize(frame[FEATURES]), frame[TARGET])
    coefficients = inference.coefficient_table(ols)
    vif = inference.vif_table(frame[FEATURES])

    # Step 4: save outputs and the model card.
    manifest.add_output(reporting.save_table(result.folds, run_dir / "metrics_by_period.csv"))
    manifest.add_output(reporting.save_table(summary, run_dir / "metrics_summary.csv"))
    manifest.add_output(reporting.save_table(result.predictions, run_dir / "predictions.csv"))
    manifest.add_output(reporting.save_table(coefficients, run_dir / "coefficients.csv"))
    manifest.add_output(reporting.save_table(vif, run_dir / "vif.csv"))
    manifest.add_output(reporting.save_text(ols.summary().as_text(), run_dir / "ols_summary.txt"))
    manifest.add_output(reporting.write_model_card(
        run_dir / "model_card.md",
        title=f"Linear regression, next-day return, {args.ticker}",
        run_id=run_id,
        purpose="Test whether today's market information predicts tomorrow's return better than assuming zero.",
        data_description=f"{len(frame)} trading days for {args.ticker}, "
                         f"{frame['date'].min().date()} to {frame['date'].max().date()}, from {args.input.name}.",
        target=TARGET,
        features=FEATURES,
        method=f"scikit-learn LinearRegression, {args.splits}-period expanding-window walk-forward test; "
               "statsmodels OLS on standardized features with Newey-West standard errors for inference.",
        summary=summary,
        verdict=verdict,
        limitations=[
            "Daily returns are mostly noise; small in-sample effects rarely survive out of sample.",
            "Assumes a straight-line relationship that does not change over time.",
            "Ignores trading costs; even a model that beats the baseline may not be profitable.",
        ],
    ))

    # Step 5: interactive report.
    manifest.add_output(charts.save_report(
        [
            charts.heading(f"Step 3: Linear regression - next-day return for {args.ticker}", level=1),
            charts.note_html(f"<b>Verdict:</b> {verdict}"),
            charts.heading("Out-of-sample scores (walk-forward test)"),
            charts.note("Each test period uses a model trained only on earlier dates. "
                        "rmse and mae: average prediction error, lower is better. r2: share of variation explained, "
                        "higher is better; below zero means worse than predicting the test-period average."),
            charts.table(summary, number_format="0.000000"),
            charts.fold_metric_chart(result.folds, "rmse"),
            charts.table(result.folds, number_format="0.000000"),
            charts.heading("Predictions"),
            charts.series_over_time(result.predictions, "Actual vs predicted next-day return", "Log return"),
            charts.actual_vs_predicted(result.predictions, "Predicted vs actual (each dot is one day)", "return"),
            charts.residuals_over_time(result.predictions),
            charts.heading("Which features matter (full-sample regression)"),
            charts.note("Effects are per one standard deviation change in each feature. Grey intervals cross zero: "
                        "no reliable evidence of an effect. Standard errors are Newey-West robust."),
            charts.coefficient_plot(coefficients, "Estimated effect on next-day return"),
            charts.table(coefficients, number_format="0.000000"),
            charts.heading("Overlapping features (variance inflation factor)"),
            charts.note("VIF above 5 means a feature is largely explained by the others, "
                        "which makes its individual coefficient unreliable."),
            charts.table(vif, number_format="0.00"),
        ],
        REPORT_HTML,
        title=f"Linear regression - {args.ticker}",
    ))
    manifest.write(run_dir)

    log.info("Walk-forward summary:\n%s", summary.to_string(index=False))
    log.info(verdict)
    log.info("Open the report in your browser: %s", REPORT_HTML)
    log.info("Saved outputs, model card, and manifest to %s", run_dir)


if __name__ == "__main__":
    main()
