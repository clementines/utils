"""Generalized linear models (GLM) with statsmodels.

A GLM picks a distribution ("family") that matches the target:

- gaussian: any real number (equivalent to linear regression)
- gamma: positive and right-skewed, such as volatility (log link keeps predictions positive)
- poisson: counts, such as the number of large-move days
- binomial: 0 or 1 outcomes (equivalent to logistic regression)
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm

from consulting_pipeline.models.inference import newey_west_lags

FAMILY_CHOICES = ("gamma", "gaussian", "poisson", "binomial")


def get_family(name: str) -> sm.families.Family:
    """Return a fresh statsmodels family object for ``name``."""
    families = {
        "gamma": lambda: sm.families.Gamma(link=sm.families.links.Log()),
        "gaussian": sm.families.Gaussian,
        "poisson": sm.families.Poisson,
        "binomial": sm.families.Binomial,
    }
    if name not in families:
        raise ValueError(f"Unknown GLM family '{name}'. Choose one of: {', '.join(FAMILY_CHOICES)}")
    return families[name]()


def check_target_for_family(y: pd.Series, family: str) -> None:
    """Raise a clear error if the target values do not suit the chosen family."""
    if family == "gamma" and (y <= 0).any():
        raise ValueError("The gamma family needs a target that is always above zero")
    if family == "poisson" and ((y < 0).any() or (y != np.round(y)).any()):
        raise ValueError("The poisson family needs a target of whole numbers 0, 1, 2, ...")
    if family == "binomial" and not y.isin([0, 1]).all():
        raise ValueError("The binomial family needs a target of only 0 and 1")


def fit_glm(X: pd.DataFrame, y: pd.Series, family: str = "gamma", hac: bool = True):
    """Fit a GLM with an intercept, optionally with Newey-West standard errors."""
    model = sm.GLM(y, sm.add_constant(X, has_constant="add"), family=get_family(family))
    if hac:
        return model.fit(cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(y))})
    return model.fit()


def predict_glm(results, X: pd.DataFrame) -> np.ndarray:
    """Predicted mean of the target (on the original scale, not the link scale)."""
    return np.asarray(results.predict(sm.add_constant(X, has_constant="add")))


def clip_to_training_range(
    X_train: pd.DataFrame, X_test: pd.DataFrame, lower: float = 0.01, upper: float = 0.99
) -> pd.DataFrame:
    """Limit test inputs to the 1st-99th percentile seen in training.

    Log-link models (gamma, poisson) turn an extreme input into an exponentially extreme
    prediction; clipping keeps one unusual day from producing an absurd forecast.
    """
    low = X_train.quantile(lower)
    high = X_train.quantile(upper)
    return X_test.clip(lower=low, upper=high, axis=1)


def glm_fit_predict(
    family: str, clip_inputs: bool = True
) -> Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray]:
    """Return a fit-then-predict function for walk-forward evaluation."""

    def fit_predict(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
        results = fit_glm(X_train, y_train, family=family, hac=False)
        inputs = clip_to_training_range(X_train, X_test) if clip_inputs else X_test
        return predict_glm(results, inputs)

    return fit_predict
