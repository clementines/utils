"""Helpers for reading statsmodels results: coefficient tables, VIF, and standardization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor


def newey_west_lags(n_obs: int) -> int:
    """Rule-of-thumb lag count for Newey-West (HAC) standard errors."""
    return max(1, int(np.floor(4 * (n_obs / 100) ** (2 / 9))))


def standardize(X: pd.DataFrame) -> pd.DataFrame:
    """Rescale each column to mean 0 and standard deviation 1.

    Coefficients fitted on standardized inputs read as "effect of a one standard deviation
    change", which makes features with different units comparable on one chart.
    """
    std = X.std()
    constant = std[std == 0].index.tolist()
    if constant:
        raise ValueError(f"These features never change and cannot be used: {', '.join(constant)}")
    return (X - X.mean()) / std


def coefficient_table(results, alpha: float = 0.05) -> pd.DataFrame:
    """Coefficient, standard error, p-value, and confidence interval for each term."""
    conf = results.conf_int(alpha=alpha)
    table = pd.DataFrame(
        {
            "term": results.params.index,
            "coef": results.params.to_numpy(),
            "std_err": results.bse.to_numpy(),
            "p_value": results.pvalues.to_numpy(),
            "ci_low": conf.iloc[:, 0].to_numpy(),
            "ci_high": conf.iloc[:, 1].to_numpy(),
        }
    )
    table["significant"] = np.where(table["p_value"] < alpha, "yes", "no")
    return table


def vif_table(X: pd.DataFrame, high: float = 5.0) -> pd.DataFrame:
    """Variance inflation factor per feature; values above ``high`` signal overlapping features."""
    design = sm.add_constant(X, has_constant="add").to_numpy(dtype=float)
    rows = []
    for position, name in enumerate(X.columns, start=1):
        vif = variance_inflation_factor(design, position)
        rows.append({"feature": name, "vif": vif, "overlap": "high" if vif > high else "ok"})
    return pd.DataFrame(rows)
