"""Descriptive statistics and stationarity checks for cleaned price data."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

TRADING_DAYS = 252
_ADF_OPTIONS = {"result_object": False} if "result_object" in inspect.signature(adfuller).parameters else {}


def summary_statistics(prices: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker: date range, annualized return and volatility, drawdown, extremes."""
    rows = []
    for ticker, group in prices.groupby("ticker"):
        returns = group["log_ret"].dropna()
        close = group["close"].dropna()
        drawdown = close / close.cummax() - 1
        annual_return = returns.mean() * TRADING_DAYS
        annual_vol = returns.std() * np.sqrt(TRADING_DAYS)
        rows.append(
            {
                "ticker": ticker,
                "first_date": group["date"].min(),
                "last_date": group["date"].max(),
                "trading_days": int(returns.size),
                "annual_return": annual_return,
                "annual_volatility": annual_vol,
                "return_per_unit_risk": annual_return / annual_vol if annual_vol > 0 else np.nan,
                "max_drawdown": drawdown.min(),
                "worst_day": returns.min(),
                "best_day": returns.max(),
            }
        )
    return pd.DataFrame(rows)


def adf_table(prices: pd.DataFrame, significance: float = 0.05) -> pd.DataFrame:
    """Augmented Dickey-Fuller test on log prices and on log returns for each ticker.

    A p-value below ``significance`` means the series looks stationary (no persistent trend),
    which is what regression models assume. Prices usually fail; returns usually pass.
    """
    rows = []
    for ticker, group in prices.groupby("ticker"):
        series = {
            "log price": np.log(group["close"]).dropna(),
            "log return": group["log_ret"].dropna(),
        }
        for name, values in series.items():
            statistic, p_value, *_ = adfuller(values, autolag="AIC", **_ADF_OPTIONS)
            rows.append(
                {
                    "ticker": ticker,
                    "series": name,
                    "adf_statistic": statistic,
                    "p_value": p_value,
                    "looks_stationary": "yes" if p_value < significance else "no",
                }
            )
    return pd.DataFrame(rows)


def return_correlations(prices: pd.DataFrame) -> pd.DataFrame:
    """Correlation of daily log returns between tickers."""
    wide = prices.pivot(index="date", columns="ticker", values="log_ret")
    return wide.corr()
