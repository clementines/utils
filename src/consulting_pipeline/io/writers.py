from __future__ import annotations

from pathlib import Path

import pandas as pd


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_csv(df: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    """Write a DataFrame to CSV, creating parent directories as needed."""
    destination = Path(path)
    _ensure_parent(destination)
    df.to_csv(destination, index=False, **kwargs)
    return destination


def write_parquet(df: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    """Write a DataFrame to Parquet, creating parent directories as needed."""
    destination = Path(path)
    _ensure_parent(destination)
    df.to_parquet(destination, index=False, **kwargs)
    return destination
