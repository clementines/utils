from __future__ import annotations

from pathlib import Path

import pandas as pd

from consulting_pipeline.io.schemas import PipelineConfig, load_pipeline_config
from consulting_pipeline.pipeline.steps import STEP_REGISTRY


def run_pipeline(config: PipelineConfig) -> pd.DataFrame | None:
    """Execute configured pipeline steps in order."""
    df: pd.DataFrame | None = None
    print(f"Running pipeline for client: {config.client}")
    if config.description:
        print(config.description)

    for step_name in config.steps:
        step = STEP_REGISTRY.get(step_name)
        if step is None:
            known = ", ".join(sorted(STEP_REGISTRY))
            raise ValueError(f"Unknown step '{step_name}'. Known steps: {known}")
        print(f"  -> {step_name}")
        df = step(df, config)

    return df


def load_config(path: str | Path) -> PipelineConfig:
    """Load a pipeline config from disk."""
    return load_pipeline_config(path)
