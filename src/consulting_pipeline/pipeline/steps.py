from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from consulting_pipeline.core.cleaning import clean_strings, summarize
from consulting_pipeline.domains.finance.synthetic import generate_synthetic_prices
from consulting_pipeline.io.readers import read_csv
from consulting_pipeline.io.schemas import PipelineConfig
from consulting_pipeline.io.writers import write_csv, write_parquet
from consulting_pipeline.viz.charts import plot_series

StepFn = Callable[[pd.DataFrame | None, PipelineConfig], pd.DataFrame | None]


def _step_io_read_csv(df: pd.DataFrame | None, config: PipelineConfig) -> pd.DataFrame:
    if not config.inputs:
        raise ValueError("io.read_csv requires at least one entry under inputs")
    first_input = next(iter(config.inputs.values()))
    return read_csv(first_input.path)


def _step_core_clean_strings(df: pd.DataFrame | None, config: PipelineConfig) -> pd.DataFrame:
    if df is None:
        raise ValueError("core.clean_strings requires a DataFrame from a prior step")
    return clean_strings(df)


def _step_core_summarize(df: pd.DataFrame | None, config: PipelineConfig) -> pd.DataFrame:
    if df is None:
        raise ValueError("core.summarize requires a DataFrame from a prior step")
    summary = summarize(df)
    print(summary)
    return df


def _step_finance_generate_synthetic_prices(
    df: pd.DataFrame | None, config: PipelineConfig
) -> pd.DataFrame:
    if config.synthetic is None:
        raise ValueError("finance.generate_synthetic_prices requires synthetic config")
    params = config.synthetic
    return generate_synthetic_prices(
        n_obs=params.n_obs,
        mean=params.mean,
        std=params.std,
        seed=params.seed,
    )


def _step_io_write_output(df: pd.DataFrame | None, config: PipelineConfig) -> pd.DataFrame:
    if df is None:
        raise ValueError("io.write_output requires a DataFrame from a prior step")

    destination = config.output.path
    if destination.endswith(".parquet"):
        write_parquet(df, destination)
    else:
        write_csv(df, destination)
    print(f"Wrote output to {destination}")
    return df


def _step_viz_plot_prices(df: pd.DataFrame | None, config: PipelineConfig) -> pd.DataFrame:
    if df is None:
        raise ValueError("viz.plot_prices requires a DataFrame from a prior step")
    if not config.output.plot_path:
        raise ValueError("viz.plot_prices requires output.plot_path in config")

    plot_series(
        df,
        config.output.plot_path,
        y_column="price",
        title="Randomly-Generated Prices",
        xlabel="Time",
        ylabel="Price",
    )
    print(f"Wrote plot to {config.output.plot_path}")
    return df


STEP_REGISTRY: dict[str, StepFn] = {
    "io.read_csv": _step_io_read_csv,
    "core.clean_strings": _step_core_clean_strings,
    "core.summarize": _step_core_summarize,
    "finance.generate_synthetic_prices": _step_finance_generate_synthetic_prices,
    "io.write_output": _step_io_write_output,
    "viz.plot_prices": _step_viz_plot_prices,
}
