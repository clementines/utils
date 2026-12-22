"""Linear regression: scikit-learn for prediction, statsmodels OLS for inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression

from consulting_pipeline.models.inference import newey_west_lags


def linear_fit_predict(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> np.ndarray:
    """Fit ordinary least squares on the training rows and predict the test rows."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def fit_ols(X: pd.DataFrame, y: pd.Series, hac: bool = True):
    """Fit OLS with an intercept. With ``hac=True`` standard errors are Newey-West robust,
    which corrects p-values when residuals are autocorrelated or change in size over time."""
    model = sm.OLS(y, sm.add_constant(X, has_constant="add"))
    if hac:
        return model.fit(cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(len(y))})
    return model.fit()
