"""Interactive Bokeh charts saved as standalone HTML files.

Every function returns a Bokeh object. ``save_report`` stacks them into one HTML page that
opens in any browser, works offline, and can be emailed to a client.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from itertools import cycle
from pathlib import Path

import numpy as np
import pandas as pd
from bokeh.io import save
from bokeh.layouts import column
from bokeh.models import (
    ColorBar,
    ColumnDataSource,
    DataTable,
    Div,
    HoverTool,
    LinearColorMapper,
    NumberFormatter,
    RangeTool,
    Span,
    TableColumn,
)
from bokeh.palettes import Category10, RdBu11
from bokeh.plotting import figure
from bokeh.resources import INLINE
from bokeh.transform import dodge
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve

WIDTH = 950
MODEL_COLOR = Category10[10][0]
BASELINE_COLOR = Category10[10][7]
ACTUAL_COLOR = Category10[10][1]


def _source(df: pd.DataFrame) -> ColumnDataSource:
    """Convert a DataFrame to a ColumnDataSource with types Bokeh serializes reliably."""
    data = {}
    for name in df.columns:
        values = df[name]
        if pd.api.types.is_datetime64_any_dtype(values):
            data[str(name)] = values.to_numpy(dtype="datetime64[ns]")
        elif pd.api.types.is_bool_dtype(values):
            data[str(name)] = values.to_numpy(dtype=bool)
        elif pd.api.types.is_numeric_dtype(values):
            data[str(name)] = values.to_numpy(dtype=float)
        else:
            data[str(name)] = ["" if pd.isna(v) else str(v) for v in values]
    return ColumnDataSource(data)


def _palette(n: int) -> list[str]:
    colors = cycle(Category10[10])
    return [next(colors) for _ in range(n)]


def heading(text: str, level: int = 2) -> Div:
    return Div(text=f"<h{level}>{html.escape(text)}</h{level}>", width=WIDTH)


def note(text: str) -> Div:
    """A paragraph of explanatory text. Plain text is escaped; use ``note_html`` for markup."""
    return Div(text=f"<p style='font-size:14px;max-width:{WIDTH}px'>{html.escape(text)}</p>", width=WIDTH)


def note_html(markup: str) -> Div:
    return Div(text=f"<div style='font-size:14px;max-width:{WIDTH}px'>{markup}</div>", width=WIDTH)


def table(df: pd.DataFrame, number_format: str = "0,0.0000", height: int | None = None) -> DataTable:
    """An interactive, sortable table."""
    data = df.reset_index(drop=True).copy()
    for name in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[name]):
            data[name] = data[name].dt.strftime("%Y-%m-%d")
    columns = []
    for name in data.columns:
        if pd.api.types.is_float_dtype(data[name]):
            columns.append(TableColumn(field=str(name), title=str(name), formatter=NumberFormatter(format=number_format)))
        else:
            columns.append(TableColumn(field=str(name), title=str(name)))
    rows_height = height or min(32 + 26 * len(data), 420)
    return DataTable(source=_source(data), columns=columns, width=WIDTH, height=rows_height, index_position=None)


def price_chart(prices: pd.DataFrame, title: str = "Closing price") -> column:
    """Price lines per ticker, with a lower panel to drag and pick the visible date range."""
    tickers = sorted(prices["ticker"].unique())
    end = prices["date"].max()
    start = max(prices["date"].min(), end - pd.Timedelta(days=365))

    main = figure(
        title=f"{title} (click a legend entry to hide it)",
        x_axis_type="datetime",
        x_range=(start, end),
        width=WIDTH,
        height=350,
        tools="xpan,xwheel_zoom,reset,save",
        active_scroll="xwheel_zoom",
    )
    selector = figure(
        title="Drag or resize the shaded box to change the date range above",
        x_axis_type="datetime",
        width=WIDTH,
        height=130,
        y_axis_type=None,
        tools="",
        toolbar_location=None,
    )
    for color, ticker in zip(_palette(len(tickers)), tickers, strict=True):
        source = _source(prices.loc[prices["ticker"] == ticker, ["date", "ticker", "close"]])
        main.line("date", "close", source=source, color=color, legend_label=ticker, line_width=1.6)
        selector.line("date", "close", source=source, color=color)

    main.add_tools(
        HoverTool(
            tooltips=[("Ticker", "@ticker"), ("Date", "@date{%F}"), ("Close", "@close{0,0.00}")],
            formatters={"@date": "datetime"},
        )
    )
    main.legend.location = "top_left"
    main.legend.click_policy = "hide"
    main.yaxis.axis_label = "Price"

    range_tool = RangeTool(x_range=main.x_range)
    range_tool.overlay.fill_color = "navy"
    range_tool.overlay.fill_alpha = 0.15
    selector.add_tools(range_tool)
    return column(main, selector)


def returns_histogram(prices: pd.DataFrame, column_name: str = "log_ret", bins: int = 60) -> figure:
    """Distribution of daily returns per ticker. Long tails mean big moves happen more than a bell curve predicts."""
    values = prices[column_name].dropna()
    edges = np.linspace(values.quantile(0.001), values.quantile(0.999), bins + 1)
    plot = figure(title="Distribution of daily log returns", width=WIDTH, height=320, tools="save,reset")
    tickers = sorted(prices["ticker"].unique())
    for color, ticker in zip(_palette(len(tickers)), tickers, strict=True):
        counts, _ = np.histogram(prices.loc[prices["ticker"] == ticker, column_name].dropna(), bins=edges)
        plot.quad(
            top=counts, bottom=0, left=edges[:-1], right=edges[1:],
            fill_color=color, line_color=color, fill_alpha=0.35, legend_label=ticker,
        )
    plot.xaxis.axis_label = "Daily log return"
    plot.yaxis.axis_label = "Number of days"
    plot.legend.click_policy = "hide"
    return plot


def rolling_volatility_chart(prices: pd.DataFrame, window: int = 21) -> figure:
    """Annualized volatility over a trailing window, per ticker."""
    plot = figure(
        title=f"{window}-day rolling volatility (annualized)",
        x_axis_type="datetime", width=WIDTH, height=320, tools="xpan,xwheel_zoom,reset,save",
    )
    tickers = sorted(prices["ticker"].unique())
    for color, ticker in zip(_palette(len(tickers)), tickers, strict=True):
        group = prices[prices["ticker"] == ticker]
        vol = group["log_ret"].rolling(window, min_periods=window).std() * np.sqrt(252)
        source = _source(pd.DataFrame({"date": group["date"].to_numpy(), "vol": vol.to_numpy()}))
        plot.line("date", "vol", source=source, color=color, legend_label=ticker, line_width=1.5)
    plot.yaxis.axis_label = "Volatility (1.0 = 100% a year)"
    plot.legend.click_policy = "hide"
    return plot


def data_quality_timeline(clean: pd.DataFrame) -> figure:
    """Where each ticker had filled gaps, unfilled gaps, and price spikes."""
    tickers = sorted(clean["ticker"].unique())
    plot = figure(
        title="Data problems found and how they were handled",
        x_axis_type="datetime", y_range=tickers, width=WIDTH, height=110 + 45 * len(tickers),
        tools="xpan,xwheel_zoom,reset,save",
    )
    layers = [
        ("Filled gap (price carried forward)", clean["was_filled"] & ~clean["is_outlier"], "#f0a030", "square"),
        ("Still blank (gap too long to fill)", clean["close"].isna(), "#222222", "square"),
        ("Price spike removed", clean["is_outlier"], "#d62728", "triangle"),
    ]
    for label, mask, color, marker in layers:
        subset = clean.loc[mask, ["date", "ticker"]]
        if subset.empty:
            continue
        plot.scatter("date", "ticker", source=_source(subset), marker=marker, size=11, color=color, legend_label=label)
    plot.add_tools(HoverTool(tooltips=[("Ticker", "@ticker"), ("Date", "@date{%F}")], formatters={"@date": "datetime"}))
    if plot.legend:
        plot.legend.location = "top_left"
    return plot


def correlation_heatmap(corr: pd.DataFrame, title: str = "Correlation of daily returns") -> figure:
    names = [str(n) for n in corr.columns]
    long = corr.copy()
    long.index = names
    long.columns = names
    cells = long.stack().rename("value").reset_index()
    cells.columns = ["row", "col", "value"]
    cells["label"] = cells["value"].map(lambda v: f"{v:.2f}")

    mapper = LinearColorMapper(palette=list(reversed(RdBu11)), low=-1, high=1)
    plot = figure(
        title=title, x_range=names, y_range=list(reversed(names)),
        width=min(WIDTH, 150 + 110 * len(names)), height=120 + 90 * len(names), tools="save",
        toolbar_location=None,
    )
    source = _source(cells)
    plot.rect("col", "row", width=1, height=1, source=source, fill_color={"field": "value", "transform": mapper}, line_color="white")
    plot.text("col", "row", text="label", source=source, text_align="center", text_baseline="middle")
    plot.add_layout(ColorBar(color_mapper=mapper, width=12), "right")
    return plot


def series_over_time(
    predictions: pd.DataFrame,
    title: str,
    y_label: str,
    columns: Sequence[tuple[str, str, str]] = (
        ("actual", "Actual", ACTUAL_COLOR),
        ("model", "Model", MODEL_COLOR),
        ("baseline", "Baseline", BASELINE_COLOR),
    ),
) -> figure:
    """Actual values and out-of-sample predictions over time."""
    plot = figure(title=title, x_axis_type="datetime", width=WIDTH, height=340, tools="xpan,xwheel_zoom,box_zoom,reset,save")
    source = _source(predictions)
    for field_name, label, color in columns:
        width = 1.0 if field_name == "actual" else 2.0
        plot.line("date", field_name, source=source, color=color, legend_label=label, line_width=width, alpha=0.85)
    plot.yaxis.axis_label = y_label
    plot.legend.click_policy = "hide"
    plot.legend.location = "top_left"
    return plot


def actual_vs_predicted(predictions: pd.DataFrame, title: str, axis_label: str) -> figure:
    """Each dot is one test day. Dots on the dashed line are perfect predictions."""
    plot = figure(title=title, width=520, height=480, tools="box_zoom,reset,save")
    plot.scatter("model", "actual", source=_source(predictions), size=5, alpha=0.45, color=MODEL_COLOR)
    low = float(np.nanmin(predictions[["actual", "model"]].to_numpy()))
    high = float(np.nanmax(predictions[["actual", "model"]].to_numpy()))
    plot.line([low, high], [low, high], line_dash="dashed", color="gray", legend_label="perfect prediction")
    plot.xaxis.axis_label = f"Predicted {axis_label}"
    plot.yaxis.axis_label = f"Actual {axis_label}"
    plot.legend.location = "top_left"
    return plot


def residuals_over_time(predictions: pd.DataFrame, title: str = "Prediction errors over time") -> figure:
    """Actual minus predicted. Clusters of large errors show periods the model handles poorly."""
    data = predictions.assign(residual=predictions["actual"] - predictions["model"])
    plot = figure(title=title, x_axis_type="datetime", width=WIDTH, height=280, tools="xpan,xwheel_zoom,reset,save")
    plot.scatter("date", "residual", source=_source(data), size=4, alpha=0.5, color=MODEL_COLOR)
    plot.add_layout(Span(location=0, dimension="width", line_color="gray", line_dash="dashed"))
    plot.yaxis.axis_label = "Actual minus predicted"
    return plot


def coefficient_plot(coefficients: pd.DataFrame, title: str) -> figure:
    """Estimated effect of each feature with its 95% confidence interval.

    Intervals that cross the dashed zero line are not statistically distinguishable from no effect.
    """
    data = coefficients[coefficients["term"] != "const"].sort_values("coef").reset_index(drop=True)
    data["color"] = np.where(data["significant"] == "yes", MODEL_COLOR, "#999999")
    terms = data["term"].tolist()
    plot = figure(title=title, y_range=terms, width=WIDTH, height=110 + 32 * len(terms), tools="save", toolbar_location=None)
    source = _source(data)
    plot.segment("ci_low", "term", "ci_high", "term", source=source, color="color", line_width=3)
    plot.scatter("coef", "term", source=source, size=10, color="color")
    plot.add_layout(Span(location=0, dimension="height", line_color="black", line_dash="dashed"))
    plot.add_tools(HoverTool(tooltips=[("Feature", "@term"), ("Effect", "@coef{0.0000}"), ("p-value", "@p_value{0.000}")]))
    plot.xaxis.axis_label = "Effect of a one standard deviation increase (blue = statistically significant)"
    return plot


def roc_chart(y_true: np.ndarray, prob: np.ndarray) -> figure:
    """How well the predicted probabilities rank up days above down days. Diagonal = coin flip."""
    fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), prob)
    auc = roc_auc_score(np.asarray(y_true).astype(int), prob)
    plot = figure(title=f"ROC curve (area = {auc:.3f}; 0.5 is a coin flip)", width=480, height=460, tools="save", toolbar_location=None)
    plot.line(fpr, tpr, color=MODEL_COLOR, line_width=2, legend_label="model")
    plot.line([0, 1], [0, 1], color="gray", line_dash="dashed", legend_label="coin flip")
    plot.xaxis.axis_label = "False positive rate"
    plot.yaxis.axis_label = "True positive rate"
    plot.legend.location = "bottom_right"
    return plot


def calibration_chart(y_true: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> figure:
    """Whether a predicted 60% chance of an up day really comes true about 60% of the time."""
    observed, predicted = calibration_curve(np.asarray(y_true).astype(int), prob, n_bins=n_bins, strategy="quantile")
    plot = figure(title="Calibration: predicted vs observed probability", width=480, height=460, tools="save", toolbar_location=None)
    plot.line(predicted, observed, color=MODEL_COLOR, line_width=2, legend_label="model")
    plot.scatter(predicted, observed, color=MODEL_COLOR, size=7)
    plot.line([0, 1], [0, 1], color="gray", line_dash="dashed", legend_label="perfectly calibrated")
    plot.xaxis.axis_label = "Predicted probability of an up day"
    plot.yaxis.axis_label = "Share of days that were actually up"
    plot.legend.location = "top_left"
    return plot


def confusion_matrix_chart(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> figure:
    """Counts of correct and wrong up/down calls at the chosen probability threshold."""
    actual = np.where(np.asarray(y_true).astype(int) == 1, "Up", "Down")
    called = np.where(np.asarray(prob) >= threshold, "Up", "Down")
    cells = pd.crosstab(pd.Series(actual, name="actual"), pd.Series(called, name="predicted"))
    cells = cells.reindex(index=["Down", "Up"], columns=["Down", "Up"], fill_value=0)
    long = cells.stack().rename("count").reset_index()
    long["label"] = long["count"].astype(int).astype(str)

    mapper = LinearColorMapper(palette="Blues256", low=float(long["count"].max()), high=0.0)
    plot = figure(
        title=f"Confusion matrix (threshold {threshold:.2f})", x_range=["Down", "Up"], y_range=["Up", "Down"],
        width=420, height=380, tools="save", toolbar_location=None,
    )
    source = _source(long)
    plot.rect("predicted", "actual", width=1, height=1, source=source, fill_color={"field": "count", "transform": mapper}, line_color="white")
    plot.text("predicted", "actual", text="label", source=source, text_align="center", text_baseline="middle", text_font_size="16pt")
    plot.xaxis.axis_label = "Predicted"
    plot.yaxis.axis_label = "Actual"
    return plot


def fold_metric_chart(folds: pd.DataFrame, metric: str) -> figure:
    """Model vs baseline score in each walk-forward test period."""
    data = pd.DataFrame(
        {
            "fold": [f"Period {f}" for f in folds["fold"]],
            "model": folds[f"model_{metric}"].to_numpy(dtype=float),
            "baseline": folds[f"baseline_{metric}"].to_numpy(dtype=float),
        }
    )
    plot = figure(
        title=f"{metric} in each test period (model vs baseline)", x_range=data["fold"].tolist(),
        width=WIDTH, height=320, tools="save", toolbar_location=None,
    )
    source = _source(data)
    plot.vbar(x=dodge("fold", -0.17, range=plot.x_range), top="model", width=0.3, source=source, color=MODEL_COLOR, legend_label="model")
    plot.vbar(x=dodge("fold", 0.17, range=plot.x_range), top="baseline", width=0.3, source=source, color=BASELINE_COLOR, legend_label="baseline")
    plot.yaxis.axis_label = metric
    plot.legend.location = "top_left"
    return plot


def save_report(items: Sequence, path: str | Path, title: str) -> Path:
    """Stack charts, tables, and text into one standalone HTML file (works offline)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save(column(*items), filename=str(destination), resources=INLINE, title=title)
    return destination
