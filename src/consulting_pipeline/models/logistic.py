"""Logistic regression: scikit-learn for prediction, statsmodels Logit for inference."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from consulting_pipeline.models.inference import newey_west_lags


def make_logistic_model(c: float = 0.1) -> Pipeline:
    """Standardize inputs, then fit an L2-regularized logistic regression.

    The scaler is fitted inside the pipeline, so in walk-forward testing it only ever sees
    training rows. Smaller ``c`` means stronger regularization (simpler model).
    """
    if "alpha" in inspect.signature(LogisticRegression).parameters:
        classifier = LogisticRegression(alpha=1 / c, max_iter=1000)
    else:
        classifier = LogisticRegression(C=c, max_iter=1000)
    return make_pipeline(StandardScaler(), classifier)


def logistic_fit_predict(
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, c: float = 0.1
) -> np.ndarray:
    """Fit on the training rows and return the probability of class 1 for the test rows."""
    model = make_logistic_model(c)
    model.fit(X_train, y_train.astype(int))
    return model.predict_proba(X_test)[:, 1]


def fit_logit(X: pd.DataFrame, y: pd.Series, hac: bool = True):
    """Fit a statsmodels Logit with an intercept, optionally with Newey-West standard errors."""
    model = sm.Logit(y.astype(int), sm.add_constant(X, has_constant="add"))
    if hac:
        return model.fit(disp=0, cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(y))})
    return model.fit(disp=0)
