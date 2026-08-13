from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_series(
    df: pd.DataFrame,
    path: str | Path,
    *,
    y_column: str = "price",
    title: str = "Series",
    xlabel: str = "Time",
    ylabel: str = "Value",
) -> Path:
    """Plot a numeric column and save the figure to disk."""
    if y_column not in df.columns:
        raise ValueError(f"Column not found for plotting: {y_column}")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots()
    axis.plot(df[y_column].values)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(destination)
    plt.close(figure)
    return destination
