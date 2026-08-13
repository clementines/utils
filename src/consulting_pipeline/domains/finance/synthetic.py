from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_prices(
    n_obs: int = 100,
    mean: float = 1.0,
    std: float = 0.03,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Generate synthetic multiplicative returns and cumulative prices."""
    rng = np.random.default_rng(seed)
    returns = pd.DataFrame(rng.normal(mean, std, (n_obs, 1)), columns=["return"])
    returns["price"] = returns["return"].cumprod()
    returns.index.name = "time"
    return returns.reset_index()
