from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field


class CsvInputSchema(BaseModel):
    path: str


class OutputSchema(BaseModel):
    path: str
    plot_path: str | None = None


class SyntheticParams(BaseModel):
    seed: int = 42
    n_obs: int = Field(default=100, ge=1)
    mean: float = 1.0
    std: float = Field(default=0.03, ge=0)


class PipelineConfig(BaseModel):
    client: str
    description: str | None = None
    inputs: dict[str, CsvInputSchema] = Field(default_factory=dict)
    synthetic: SyntheticParams | None = None
    steps: list[str]
    output: OutputSchema


def load_pipeline_config(path: str | Path) -> PipelineConfig:
    """Load and validate a pipeline YAML config."""
    import yaml

    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return PipelineConfig.model_validate(raw)
