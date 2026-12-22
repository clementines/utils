import numpy as np
import pandas as pd

from consulting_pipeline.reporting import RunManifest, write_model_card
from consulting_pipeline.timeseries.diagnostics import return_correlations
from consulting_pipeline.viz import bokeh_charts as charts


def test_report_with_every_chart_type_is_written(tmp_path, clean):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", periods=120)
    predictions = pd.DataFrame(
        {"date": dates, "fold": 1, "actual": rng.normal(size=120), "model": rng.normal(size=120), "baseline": 0.0}
    )
    labels = (rng.random(120) > 0.5).astype(int)
    probabilities = rng.random(120)
    folds = pd.DataFrame({"fold": [1, 2], "model_rmse": [1.0, 0.9], "baseline_rmse": [1.1, 1.0]})
    coefficients = pd.DataFrame(
        {"term": ["const", "a", "b"], "coef": [0.0, 0.5, -0.1], "ci_low": [-0.1, 0.2, -0.4],
         "ci_high": [0.1, 0.8, 0.2], "p_value": [0.9, 0.01, 0.5], "significant": ["no", "yes", "no"]}
    )

    path = charts.save_report(
        [
            charts.heading("Test"),
            charts.note("Plain <text> is escaped"),
            charts.table(folds),
            charts.price_chart(clean),
            charts.returns_histogram(clean),
            charts.rolling_volatility_chart(clean),
            charts.data_quality_timeline(clean),
            charts.correlation_heatmap(return_correlations(clean)),
            charts.series_over_time(predictions, "t", "y"),
            charts.actual_vs_predicted(predictions, "t", "y"),
            charts.residuals_over_time(predictions),
            charts.coefficient_plot(coefficients, "t"),
            charts.roc_chart(labels, probabilities),
            charts.calibration_chart(labels, probabilities),
            charts.confusion_matrix_chart(labels, probabilities),
            charts.fold_metric_chart(folds, "rmse"),
        ],
        tmp_path / "report.html",
        title="Test report",
    )
    html = path.read_text(encoding="utf-8")
    assert "Bokeh" in html
    assert "lt;text" in html


def test_manifest_and_model_card(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text("a\n1\n", encoding="utf-8")
    manifest = RunManifest.start("run1", "script.py", source, {"k": 1}, tmp_path)
    manifest.add_output(tmp_path / "x.csv")
    written = manifest.write(tmp_path / "run1")
    assert '"input_sha256"' in written.read_text(encoding="utf-8")

    card = write_model_card(
        tmp_path / "card.md", title="T", run_id="run1", purpose="p", data_description="d", target="y",
        features=["a"], method="m", summary=pd.DataFrame({"metric": ["rmse"], "model": [1.0]}),
        verdict="v", limitations=["l"],
    )
    text = card.read_text(encoding="utf-8")
    assert "| metric | model |" in text
    assert "not investment advice" in text
