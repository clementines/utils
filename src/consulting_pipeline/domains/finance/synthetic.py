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


def make_sample_prices(
    tickers: tuple[str, ...] = ("ACME", "GLOBEX", "INITECH"),
    start: str = "2022-01-03",
    end: str = "2024-12-31",
    seed: int = 7,
) -> pd.DataFrame:
    """Generate clean daily prices with volatility clustering and weak return autocorrelation.

    Returns one row per ticker per business day with columns date, ticker, close, volume.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n_days = len(dates)
    frames = []

    for ticker in tickers:
        log_vol_mean = np.log(rng.uniform(0.010, 0.020))
        log_vol = np.empty(n_days)
        log_vol[0] = log_vol_mean
        for t in range(1, n_days):
            log_vol[t] = log_vol_mean + 0.97 * (log_vol[t - 1] - log_vol_mean) + 0.15 * rng.normal()
        sigma = np.exp(log_vol)

        shocks = rng.standard_t(df=5, size=n_days) * np.sqrt(3 / 5)
        returns = np.empty(n_days)
        returns[0] = sigma[0] * shocks[0]
        for t in range(1, n_days):
            returns[t] = 0.0002 + 0.08 * returns[t - 1] + sigma[t] * shocks[t]

        close = rng.uniform(40, 160) * np.exp(np.cumsum(returns))
        volume = rng.uniform(5e5, 3e6) * np.exp(0.3 * rng.normal(size=n_days) + 15 * np.abs(returns))

        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "close": close.round(2),
                    "volume": volume.round().astype("int64"),
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def add_data_issues(prices: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Inject realistic data problems into clean prices so the cleaning steps have work to do.

    Adds missing days, one long gap, blank closes, a bad price spike, duplicate rows,
    messy ticker text, and shuffled row order.
    """
    rng = np.random.default_rng(seed + 1)
    messy = prices.copy()
    tickers = sorted(messy["ticker"].unique())

    long_gap_ticker = tickers[1 % len(tickers)]
    gap_rows = messy.index[messy["ticker"] == long_gap_ticker][300:308]
    messy = messy.drop(index=gap_rows)

    droppable = messy.index[messy.groupby("ticker").cumcount() >= 5]
    messy = messy.drop(index=rng.choice(droppable, size=int(0.02 * len(messy)), replace=False))

    blank_rows = rng.choice(messy.index, size=int(0.01 * len(messy)), replace=False)
    messy.loc[blank_rows, "close"] = np.nan

    spike_ticker = tickers[-1]
    spike_row = messy.index[messy["ticker"] == spike_ticker][400]
    messy.loc[spike_row, "close"] = round(float(messy.loc[spike_row, "close"]) * 8, 2)

    duplicates = messy.loc[rng.choice(messy.index, size=6, replace=False)]
    messy = pd.concat([messy, duplicates])

    messy["ticker"] = messy["ticker"].astype(object)
    messy_text_rows = rng.random(len(messy)) < 0.03
    messy.loc[messy_text_rows, "ticker"] = [
        f"  {name.lower()} " for name in messy.loc[messy_text_rows, "ticker"]
    ]

    messy = messy.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    messy["date"] = pd.to_datetime(messy["date"]).dt.strftime("%Y-%m-%d")
    return messy
