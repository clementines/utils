"""
STEP 5 - GENERALIZED LINEAR MODEL (GLM): PREDICT NEXT WEEK'S VOLATILITY
=======================================================================

What this script does
    Fits a generalized linear model, which is a regression that lets you pick a distribution
    ("family") matching what you predict. The default predicts how volatile a ticker will be
    over the next 5 trading days using a Gamma family, which suits values that are always
    positive and occasionally very large.

    Families you can choose with --family:
      gamma     next-5-day volatility (default; always positive, skewed)
      gaussian  next-5-day volatility (same target, ordinary regression for comparison)
      poisson   number of large-move days in the next 5 days (a count: 0, 1, 2, ...)
      binomial  will tomorrow be an up day (0 or 1; same as logistic regression)

    1. Builds features from past data only. Volatility models use log volatility as inputs.
    2. Walk-forward test with a 5-day gap between training and test windows, so training
       targets (which look 5 days ahead) never overlap the test period.
    3. Compares against the baseline "always predict the training average".
    4. Fits one statsmodels GLM on all dates to show which features matter, with
       Newey-West standard errors.

    Unlike returns, volatility tends to persist, so this model usually beats its baseline.

Input
    data/processed/prices_clean.csv   (created by step 1)

Outputs
    reports/05_glm_<family>.html
    outputs/<run id>/   metrics, predictions, coefficients, model summary, model card, manifest

How to run
    python scripts/05_glm.py
    python scripts/05_glm.py --family poisson --ticker GLOBEX
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))  # lets the script run without "pip install -e ."

from consulting_pipeline import reporting  # noqa: E402
from consulting_pipeline.models import evaluation, glm, inference  # noqa: E402
from consulting_pipeline.timeseries import features as feat  # noqa: E402
from consulting_pipeline.timeseries.cleaning import load_clean_prices  # noqa: E402
from consulting_pipeline.viz import bokeh_charts as charts  # noqa: E402

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
INPUT_CSV = REPO_ROOT / "data" / "processed" / "prices_clean.csv"
REPORT_DIR = REPO_ROOT / "reports"
OUTPUT_ROOT = REPO_ROOT / "outputs"
TICKER = "ACME"
FAMILY = "gamma"
HORIZON_DAYS = 5          # the targets look this many days ahead
N_TEST_PERIODS = 5

# What each family predicts, which inputs it uses, and which score decides the verdict.
FAMILY_SETUP = {
    "gamma": {
        "target": feat.TARGET_FWD_VOL, "features": feat.VOLATILITY_FEATURES,
        "metric": "gamma_deviance", "label": "next-5-day volatility (daily standard deviation)",
    },
    "gaussian": {
        "target": feat.TARGET_FWD_VOL, "features": feat.VOLATILITY_FEATURES,
        "metric": "rmse", "label": "next-5-day volatility (daily standard deviation)",
    },
    "poisson": {
        "target": feat.TARGET_BIG_MOVES, "features": feat.VOLATILITY_FEATURES,
        "metric": "poisson_deviance", "label": "number of large-move days in the next 5 days",
    },
    "binomial": {
        "target": feat.TARGET_UP, "features": feat.DEFAULT_FEATURES,
        "metric": "log_loss", "label": "probability that tomorrow is an up day",
    },
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generalized linear model with a selectable family.")
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help="Clean price CSV from step 1")
    parser.add_argument("--ticker", default=TICKER, help=f"Ticker to model (default {TICKER})")
    parser.add_argument("--family", default=FAMILY, choices=glm.FAMILY_CHOICES, help="Distribution and target to model")
    parser.add_argument("--splits", type=int, default=N_TEST_PERIODS, help="Number of walk-forward test periods")
    args = parser.parse_args(argv)

    setup = FAMILY_SETUP[args.family]
    target, features, metric, label = setup["target"], list(setup["features"]), setup["metric"], setup["label"]
    report_html = REPORT_DIR / f"05_glm_{args.family}.html"

    log = reporting.setup_logging("05_glm", REPO_ROOT / "logs")
    run_id = reporting.make_run_id(f"glm_{args.family}_{args.ticker}")
    run_dir = OUTPUT_ROOT / run_id
    manifest = reporting.RunManifest.start(
        run_id, Path(__file__).name, args.input,
        {"ticker": args.ticker, "family": args.family, "features": features, "target": target,
         "splits": args.splits, "gap_days": HORIZON_DAYS},
        REPO_ROOT,
    )

    # Step 1: load clean prices, build features and targets, and check the target suits the family.
    prices = load_clean_prices(args.input)
    data = feat.make_targets(feat.add_all_features(prices), horizon=HORIZON_DAYS)
    frame = feat.build_model_frame(data, features, target, ticker=args.ticker)
    if args.family == "gamma":
        frame = frame[frame[target] > 0].reset_index(drop=True)
    glm.check_target_for_family(frame[target], args.family)
    log.info("%s usable rows for %s; predicting %s with a %s GLM", len(frame), args.ticker, label, args.family)

    # Step 2: walk-forward test with a gap so 5-day-ahead targets never overlap the test window.
    result = evaluation.walk_forward_evaluate(
        frame, features, target,
        fit_predict=glm.glm_fit_predict(args.family),
        baseline_predict=evaluation.train_mean_baseline,
        metric_fn=evaluation.glm_metrics(args.family),
        n_splits=args.splits,
        gap=HORIZON_DAYS,
    )
    summary = result.summary()
    verdict = evaluation.baseline_verdict(result, metric, "always predict the training average")

    # Step 3: full-sample GLM for interpretation (standardized inputs, Newey-West errors).
    fitted = glm.fit_glm(inference.standardize(frame[features]), frame[target], family=args.family)
    coefficients = inference.coefficient_table(fitted)

    # Step 4: save outputs and the model card.
    manifest.add_output(reporting.save_table(result.folds, run_dir / "metrics_by_period.csv"))
    manifest.add_output(reporting.save_table(summary, run_dir / "metrics_summary.csv"))
    manifest.add_output(reporting.save_table(result.predictions, run_dir / "predictions.csv"))
    manifest.add_output(reporting.save_table(coefficients, run_dir / "coefficients.csv"))
    manifest.add_output(reporting.save_text(fitted.summary().as_text(), run_dir / "glm_summary.txt"))
    manifest.add_output(reporting.write_model_card(
        run_dir / "model_card.md",
        title=f"{args.family.title()} GLM, {label}, {args.ticker}",
        run_id=run_id,
        purpose=f"Predict the {label} and test it against the training average.",
        data_description=f"{len(frame)} trading days for {args.ticker}, "
                         f"{frame['date'].min().date()} to {frame['date'].max().date()}.",
        target=target,
        features=features,
        method=f"statsmodels GLM, {args.family} family, {args.splits}-period walk-forward test with a "
               f"{HORIZON_DAYS}-day gap; test inputs clipped to the training range; Newey-West errors for inference.",
        summary=summary,
        verdict=verdict,
        limitations=[
            "Volatility forecasts describe risk, not direction.",
            "Sudden events (earnings, macro shocks) are not in the inputs and will be missed.",
            "Full-sample coefficients are for interpretation; only the walk-forward scores measure forecasting skill.",
        ],
    ))

    # Step 5: interactive report.
    items = [
        charts.heading(f"Step 5: {args.family.title()} GLM - {label} ({args.ticker})", level=1),
        charts.note_html(f"<b>Verdict:</b> {verdict}"),
        charts.heading("Out-of-sample scores (walk-forward test)"),
        charts.note(f"The verdict uses {metric}. Deviance measures fit for this family; lower is better. "
                    "Each test period uses a model trained only on earlier dates, with a "
                    f"{HORIZON_DAYS}-day gap in between."),
        charts.table(summary, number_format="0.000000"),
        charts.fold_metric_chart(result.folds, metric),
        charts.table(result.folds, number_format="0.000000"),
        charts.heading("Predictions"),
    ]
    if args.family == "binomial":
        actual = result.predictions["actual"].to_numpy()
        probability = result.predictions["model"].to_numpy()
        items += [charts.roc_chart(actual, probability), charts.calibration_chart(actual, probability)]
    else:
        items += [
            charts.series_over_time(result.predictions, f"Actual vs predicted {label}", label),
            charts.actual_vs_predicted(result.predictions, "Predicted vs actual (each dot is one day)", "value"),
            charts.residuals_over_time(result.predictions),
        ]
    items += [
        charts.heading("Which features matter (full-sample GLM)"),
        charts.note("Effects are on the model's link scale per one standard deviation change in each feature "
                    "(for gamma and poisson: roughly the percentage change in the prediction). "
                    "Grey intervals cross zero: no reliable evidence of an effect."),
        charts.coefficient_plot(coefficients, f"Estimated effect on {label}"),
        charts.table(coefficients, number_format="0.0000"),
    ]
    manifest.add_output(charts.save_report(items, report_html, title=f"{args.family.title()} GLM - {args.ticker}"))
    manifest.write(run_dir)

    log.info("Walk-forward summary:\n%s", summary.to_string(index=False))
    log.info(verdict)
    log.info("Open the report in your browser: %s", report_html)
    log.info("Saved outputs, model card, and manifest to %s", run_dir)


if __name__ == "__main__":
    main()
