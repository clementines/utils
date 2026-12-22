"""Model inputs (features) and prediction goals (targets) for daily returns.

Features for a row dated ``t`` use only information known at the close of day ``t``.
Targets for that row describe what happens after ``t``. Keeping the two apart is what
prevents look-ahead leakage.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

TARGET_NEXT_RET = "target_next_ret"
TARGET_UP = "target_up"
TARGET_FWD_VOL = "target_fwd_vol_5d"
TARGET_BIG_MOVES = "target_big_moves_5d"

DEFAULT_FEATURES = [
    "log_ret",
    "log_ret_lag1",
    "log_ret_lag2",
    "log_ret_lag5",
    "ret_mean_5d",
    "vol_5d",
    "vol_21d",
    "momentum_21d",
    "momentum_63d",
    "volume_z_21d",
]

VOLATILITY_FEATURES = [
    "abs_log_ret",
    "log_vol_5d",
    "log_vol_21d",
    "volume_z_21d",
    "momentum_21d",
]


def _per_ticker(df: pd.DataFrame, column: str, func: Callable[[pd.Series], pd.Series]) -> pd.Series:
    return df.groupby("ticker", sort=False)[column].transform(func)


def add_lags(df: pd.DataFrame, column: str = "log_ret", lags: Sequence[int] = (1, 2, 5)) -> pd.DataFrame:
    """Add the value of ``column`` from ``k`` days earlier, as ``<column>_lag<k>``."""
    out = df.copy()
    for k in lags:
        out[f"{column}_lag{k}"] = _per_ticker(out, column, lambda s, k=k: s.shift(k))
    return out


def add_rolling_stats(
    df: pd.DataFrame, column: str = "log_ret", windows: Sequence[int] = (5, 21)
) -> pd.DataFrame:
    """Add trailing average return (``ret_mean_<w>d``) and daily volatility (``vol_<w>d``)."""
    out = df.copy()
    for w in windows:
        out[f"ret_mean_{w}d"] = _per_ticker(out, column, lambda s, w=w: s.rolling(w, min_periods=w).mean())
        out[f"vol_{w}d"] = _per_ticker(out, column, lambda s, w=w: s.rolling(w, min_periods=w).std())
    return out


def add_volatility_features(df: pd.DataFrame, windows: Sequence[int] = (5, 21)) -> pd.DataFrame:
    """Add today's absolute move (``abs_log_ret``) and log volatility (``log_vol_<w>d``).

    Volatility is skewed and always positive, so models predicting it behave better with
    its logarithm as an input. Requires ``vol_<w>d`` from ``add_rolling_stats``.
    """
    out = df.copy()
    out["abs_log_ret"] = out["log_ret"].abs()
    for w in windows:
        vol = out[f"vol_{w}d"]
        out[f"log_vol_{w}d"] = np.log(vol.where(vol > 0))
    return out


def add_momentum(df: pd.DataFrame, windows: Sequence[int] = (21, 63)) -> pd.DataFrame:
    """Add the log price change over the last ``w`` days, as ``momentum_<w>d``."""
    out = df.copy()
    log_close = np.log(out["close"])
    out["_log_close"] = log_close
    for w in windows:
        out[f"momentum_{w}d"] = _per_ticker(out, "_log_close", lambda s, w=w: s - s.shift(w))
    return out.drop(columns="_log_close")


def add_volume_zscore(df: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Add how unusual today's volume is versus the trailing window, as ``volume_z_<w>d``."""
    out = df.copy()
    out["_log_volume"] = np.log(out["volume"].where(out["volume"] > 0))
    mean = _per_ticker(out, "_log_volume", lambda s: s.rolling(window, min_periods=window).mean())
    std = _per_ticker(out, "_log_volume", lambda s: s.rolling(window, min_periods=window).std())
    out[f"volume_z_{window}d"] = (out["_log_volume"] - mean) / std.where(std > 0)
    return out.drop(columns="_log_volume")


def add_all_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add every feature listed in ``DEFAULT_FEATURES`` and ``VOLATILITY_FEATURES``."""
    out = add_lags(df, "log_ret", (1, 2, 5))
    out = add_rolling_stats(out, "log_ret", (5, 21))
    out = add_volatility_features(out, (5, 21))
    out = add_momentum(out, (21, 63))
    return add_volume_zscore(out, 21)


def make_targets(df: pd.DataFrame, horizon: int = 5, big_move_multiple: float = 1.5) -> pd.DataFrame:
    """Add the values each model tries to predict, all measured after the row's date.

    - ``target_next_ret``: tomorrow's log return (linear regression)
    - ``target_up``: 1 if tomorrow's return is positive, else 0 (logistic regression)
    - ``target_fwd_vol_<h>d``: standard deviation of the next ``h`` daily returns (Gamma GLM)
    - ``target_big_moves_<h>d``: how many of the next ``h`` days move more than
      ``big_move_multiple`` times the trailing 63-day volatility (Poisson GLM)
    """
    out = df.copy()

    next_ret = _per_ticker(out, "log_ret", lambda s: s.shift(-1))
    out[TARGET_NEXT_RET] = next_ret
    out[TARGET_UP] = (next_ret > 0).astype(float).where(next_ret.notna())

    out[f"target_fwd_vol_{horizon}d"] = _per_ticker(
        out, "log_ret", lambda s: s.rolling(horizon, min_periods=horizon).std().shift(-horizon)
    )

    threshold = big_move_multiple * _per_ticker(
        out, "log_ret", lambda s: s.rolling(63, min_periods=21).std()
    )
    count = pd.Series(0.0, index=out.index)
    complete = threshold.notna()
    for k in range(1, horizon + 1):
        future = _per_ticker(out, "log_ret", lambda s, k=k: s.shift(-k))
        count = count + (future.abs() > threshold).astype(float)
        complete = complete & future.notna()
    out[f"target_big_moves_{horizon}d"] = count.where(complete)

    return out


def build_model_frame(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str,
    ticker: str | None = None,
    min_rows: int = 100,
) -> pd.DataFrame:
    """Select one ticker (or all), keep rows with every feature and the target, sort by date."""
    data = df
    if ticker is not None:
        data = df[df["ticker"] == ticker]
        if data.empty:
            available = ", ".join(sorted(df["ticker"].unique()))
            raise ValueError(f"No rows for ticker '{ticker}'. Available tickers: {available}")

    missing = [column for column in [*features, target] if column not in data.columns]
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(missing)}")

    frame = (
        data.dropna(subset=[*features, target])
        .sort_values(["date", "ticker"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(frame) < min_rows:
        raise ValueError(
            f"Only {len(frame)} usable rows after dropping blanks; at least {min_rows} are needed. "
            "Use a longer history or fewer long-window features."
        )
    return frame
