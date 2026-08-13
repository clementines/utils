from __future__ import annotations

import pandas as pd


def clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from object columns."""
    cleaned = df.copy()
    object_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in object_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()
    return cleaned


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for numeric columns."""
    return df.describe()
