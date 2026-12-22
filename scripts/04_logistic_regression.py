"""
STEP 4 - LOGISTIC REGRESSION: WILL TOMORROW BE AN UP DAY?
=========================================================

What this script does
    Estimates the probability that tomorrow's return is positive for one ticker, and tests
    whether those probabilities beat always using the historical share of up days.

    1. Builds features from past data only.
    2. Walk-forward test (train on the past, predict the next block of dates, repeat) with a
       scikit-learn logistic regression. Inputs are standardized inside each training window.
    3. Compares against the baseline "always predict the historical up-rate".
    4. Charts: ROC curve (ranking skill), calibration (are 60% predictions right 60% of the
       time?), and a confusion matrix of up/down calls.
    5. Fits one statsmodels Logit on all dates to show which features matter, with
       Newey-West standard errors.

    The main score is log loss, which rewards honest probabilities, not just correct calls.
    Accuracy alone can look good by luck.

Input
    data/processed/prices_clean.csv   (created by step 1)

Outputs
    reports/04_logistic_regression.html
    outputs/<run id>/   metrics, predictions, coefficients, model summary, model card, manifest

How to run
    python scripts/04_logistic_regression.py
    python scripts/04_logistic_regression.py --ticker INITECH --threshold 0.55
"""

from __future__ import annotations

import argparse
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without "pip install -e ."

from consulting_pipeline import reporting  # noqa: E402
from consulting_pipeline.models import evaluation, inference, logistic  # noqa: E402
from consulting_pipeline.timeseries import features as feat  # noqa: E402
from consulting_pipeline.timeseries.cleaning import load_clean_prices  # noqa: E402
from consulting_pipeline.viz import bokeh_charts as charts  # noqa: E402

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
INPUT_CSV = REPO_ROOT / "data" / "processed" / "prices_clean.csv"
REPORT_HTML = REPO_ROOT / "reports" / "04_logistic_regression.html"
OUTPUT_ROOT = REPO_ROOT / "outputs"
TICKER = "ACME"
FEATURES = list(feat.DEFAULT_FEATURES)
TARGET = feat.TARGET_UP
N_TEST_PERIODS = 5
REGULARIZATION = 0.1      # smaller = simpler model that is less likely to fit noise
THRESHOLD = 0.5           # probability above which a day is called "up"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Logistic regression for next-day direction.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help="Clean price CSV from step 1")
    parser.add_argument("--ticker", default=TICKER, help=f"Ticker to model (default {TICKER})")
    parser.add_argument("--splits", type=int, default=N_TEST_PERIODS, help="Number of walk-forward test periods")
    parser.add_argument("--threshold", type=float, default=THRESHOLD, help="Probability above which a day is called up")
    args = parser.parse_args(argv)

    log = reporting.setup_logging("04_logistic_regression", REPO_ROOT / "logs")
    run_id = reporting.make_run_id(f"logistic_{args.ticker}")
    run_dir = OUTPUT_ROOT / run_id
    manifest = reporting.RunManifest.start(
        run_id, Path(__file__).name, args.input,
        {"ticker": args.ticker, "features": FEATURES, "target": TARGET, "splits": args.splits,
         "regularization": REGULARIZATION, "threshold": args.threshold},
        REPO_ROOT,
    )

    # Step 1: load clean prices and build features and targets.
    prices = load_clean_prices(args.input)
    data = feat.make_targets(feat.add_all_features(prices))
    frame = feat.build_model_frame(data, FEATURES, TARGET, ticker=args.ticker)
    up_rate = frame[TARGET].mean()
    log.info("%s usable rows for %s; %.1f%% were up days", len(frame), args.ticker, 100 * up_rate)

    # Step 2: walk-forward test against the historical up-rate.
    result = evaluation.walk_forward_evaluate(
        frame, FEATURES, TARGET,
        fit_predict=partial(logistic.logistic_fit_predict, c=REGULARIZATION),
        baseline_predict=evaluation.train_mean_baseline,
        metric_fn=partial(evaluation.classification_metrics, threshold=args.threshold),
        n_splits=args.splits,
    )
    summary = result.summary()
    verdict = evaluation.baseline_verdict(result, "log_loss", "always predict the historical up-rate")
    actual = result.predictions["actual"].to_numpy()
    probability = result.predictions["model"].to_numpy()

    # Step 3: full-sample Logit for interpretation (standardized inputs, Newey-West errors).
    logit = logistic.fit_logit(inference.standardize(frame[FEATURES]), frame[TARGET])
    coefficients = inference.coefficient_table(logit)

    # Step 4: save outputs and the model card.
    manifest.add_output(reporting.save_table(result.folds, run_dir / "metrics_by_period.csv"))
    manifest.add_output(reporting.save_table(summary, run_dir / "metrics_summary.csv"))
    manifest.add_output(reporting.save_table(result.predictions, run_dir / "predictions.csv"))
    manifest.add_output(reporting.save_table(coefficients, run_dir / "coefficients.csv"))
    manifest.add_output(reporting.save_text(logit.summary().as_text(), run_dir / "logit_summary.txt"))
    manifest.add_output(reporting.write_model_card(
        run_dir / "model_card.md",
        title=f"Logistic regression, next-day direction, {args.ticker}",
        run_id=run_id,
        purpose="Estimate the probability of an up day tomorrow and test it against the historical up-rate.",
        data_description=f"{len(frame)} trading days for {args.ticker}, "
                         f"{frame['date'].min().date()} to {frame['date'].max().date()}; "
                         f"{100 * up_rate:.1f}% up days.",
        target=TARGET,
        features=FEATURES,
        method=f"scikit-learn LogisticRegression (standardized, regularization strength {REGULARIZATION}), "
               f"{args.splits}-period walk-forward test; statsmodels Logit with Newey-West errors for inference.",
        summary=summary,
        verdict=verdict,
        limitations=[
            "Direction ignores size: being right on small days and wrong on big days can still lose money.",
            "An accuracy slightly above 50% is often luck; check log loss and the number of periods won.",
            "Relationships in markets change; refit and re-test regularly.",
        ],
    ))

    # Step 5: interactive report.
    manifest.add_output(charts.save_report(
        [
            charts.heading(f"Step 4: Logistic regression - will tomorrow be up? ({args.ticker})", level=1),
            charts.note_html(f"<b>Verdict:</b> {verdict}"),
            charts.heading("Out-of-sample scores (walk-forward test)"),
            charts.note("log_loss and brier: quality of the probabilities, lower is better. "
                        "roc_auc: ranking skill, 0.5 is a coin flip. accuracy: share of correct up/down calls."),
            charts.table(summary, number_format="0.0000"),
            charts.fold_metric_chart(result.folds, "log_loss"),
            charts.table(result.folds, number_format="0.0000"),
            charts.heading("Probability quality"),
            charts.roc_chart(actual, probability),
            charts.calibration_chart(actual, probability),
            charts.confusion_matrix_chart(actual, probability, threshold=args.threshold),
            charts.series_over_time(
                result.predictions, "Predicted probability of an up day", "Probability",
                columns=(("model", "Model", charts.MODEL_COLOR), ("baseline", "Historical up-rate", charts.BASELINE_COLOR)),
            ),
            charts.heading("Which features matter (full-sample Logit)"),
            charts.note("Effects are changes in the log-odds of an up day per one standard deviation change "
                        "in each feature. Grey intervals cross zero: no reliable evidence of an effect."),
            charts.coefficient_plot(coefficients, "Estimated effect on the chance of an up day"),
            charts.table(coefficients, number_format="0.0000"),
        ],
        REPORT_HTML,
        title=f"Logistic regression - {args.ticker}",
    ))
    manifest.write(run_dir)

    log.info("Walk-forward summary:\n%s", summary.to_string(index=False))
    log.info(verdict)
    log.info("Open the report in your browser: %s", REPORT_HTML)
    log.info("Saved outputs, model card, and manifest to %s", run_dir)


if __name__ == "__main__":
    main()
