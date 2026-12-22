"""Cleaning steps for daily price data with one row per ticker per business day.

Each step takes a DataFrame and returns a new one. Pass a ``QualityLog`` to record
what each step changed; the log becomes the data quality report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("date", "ticker", "close")
CLEAN_COLUMNS = (
    "date",
    "ticker",
    "close",
    "volume",
    "was_missing",
    "is_outlier",
    "was_filled",
    "log_ret",
    "ret",
)


@dataclass
class QualityLog:
    """What each cleaning step changed, in order."""

    entries: list[dict] = field(default_factory=list)

    def add(self, step: str, count: int, note: str = "") -> None:
        self.entries.append({"step": step, "count": int(count), "note": note})

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.entries, columns=["step", "count", "note"])


def _record(quality: QualityLog | None, step: str, count: int, note: str = "") -> None:
    if quality is not None:
        quality.add(step, count, note)


def load_prices(path: str | Path, quality: QualityLog | None = None) -> pd.DataFrame:
    """Read a raw price CSV and check that the required columns exist."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Price file not found: {source}")

    df = pd.read_csv(source)
    df.columns = [str(column).strip().lower() for column in df.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(
            f"{source.name} is missing required column(s): {', '.join(missing)}. "
            f"Required: {', '.join(REQUIRED_COLUMNS)} (volume is optional). "
            f"Found: {', '.join(df.columns)}"
        )
    if df.empty:
        raise ValueError(f"{source.name} has no data rows")

    _record(quality, "Rows loaded", len(df), source.name)
    return df


def standardize_columns(df: pd.DataFrame, quality: QualityLog | None = None) -> pd.DataFrame:
    """Parse dates and numbers, tidy ticker text, and sort by ticker then date."""
    out = df.copy()

    raw_ticker = out["ticker"].astype("string")
    out["ticker"] = raw_ticker.str.strip().str.upper()
    tidied = int((raw_ticker != out["ticker"]).fillna(False).sum())

    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    unreadable = int(out["date"].isna().sum() + out["ticker"].isna().sum())
    out = out.dropna(subset=["date", "ticker"])

    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    if "volume" not in out.columns:
        out["volume"] = np.nan
    out["volume"] = pd.to_numeric(out["volume"], errors="coerce")

    out = (
        out[["date", "ticker", "close", "volume"]]
        .sort_values(["ticker", "date"], kind="mergesort")
        .reset_index(drop=True)
    )

    _record(quality, "Ticker names tidied (spaces, upper case)", tidied)
    _record(quality, "Rows dropped with unreadable date or ticker", unreadable)
    return out


def drop_duplicates(df: pd.DataFrame, quality: QualityLog | None = None) -> pd.DataFrame:
    """Remove exact duplicate rows, then keep the first row for any repeated ticker-date."""
    before = len(df)
    out = df.drop_duplicates()
    exact = before - len(out)

    before_conflicts = len(out)
    out = out.drop_duplicates(subset=["ticker", "date"], keep="first").reset_index(drop=True)
    conflicting = before_conflicts - len(out)

    _record(quality, "Exact duplicate rows removed", exact)
    _record(quality, "Conflicting ticker-date rows removed", conflicting, "kept the first row")
    return out


def reindex_business_days(df: pd.DataFrame, quality: QualityLog | None = None) -> pd.DataFrame:
    """Give every ticker one row per business day between its first and last date.

    Inserted rows have a blank close and ``was_missing`` set to True. Weekend rows are dropped.
    Business days follow the Monday-Friday calendar, not an exchange holiday calendar.
    """
    frames = []
    weekend_rows = 0
    for ticker, group in df.groupby("ticker", sort=True):
        calendar = pd.bdate_range(group["date"].min(), group["date"].max(), name="date")
        weekend_rows += int((~group["date"].isin(calendar)).sum())
        filled = group.set_index("date").reindex(calendar)
        filled["ticker"] = ticker
        filled["was_missing"] = ~calendar.isin(group["date"])
        frames.append(filled.reset_index())

    out = pd.concat(frames, ignore_index=True)
    out["was_missing"] = out["was_missing"].astype(bool)

    _record(quality, "Weekend rows dropped", weekend_rows)
    _record(quality, "Missing business days inserted", int(out["was_missing"].sum()))
    return out


def flag_outliers(
    df: pd.DataFrame,
    window: int = 21,
    threshold: float = 8.0,
    quality: QualityLog | None = None,
) -> pd.DataFrame:
    """Flag one-day price spikes: a jump that reverses on the next available price.

    A price is flagged when both the move into it and the move out of it exceed ``threshold``
    times the typical daily move (robust volatility of the previous ``window`` days), in opposite
    directions, and the price returns close to where it started. Genuine jumps that persist,
    such as an earnings move, are kept. This check looks one price ahead, which is fine for
    cleaning history but means it cannot be run live on today's price.
    """
    out = df.copy()
    log_close = np.log(out["close"].where(out["close"] > 0))
    by_ticker = out["ticker"]

    previous = log_close.groupby(by_ticker).transform(lambda s: s.ffill().shift(1))
    following = log_close.groupby(by_ticker).transform(lambda s: s.bfill().shift(-1))
    move_in = log_close - previous
    move_out = following - log_close

    daily_move = log_close.groupby(by_ticker).diff().abs()
    robust_daily_sigma = 1.4826 * daily_move.groupby(by_ticker).transform(
        lambda s: s.rolling(window, min_periods=5, closed="left").median()
    )
    limit = threshold * robust_daily_sigma.where(robust_daily_sigma > 0)

    is_spike = (
        (move_in.abs() > limit)
        & (move_out.abs() > limit)
        & (np.sign(move_in) != np.sign(move_out))
        & ((move_in + move_out).abs() < 0.5 * move_in.abs())
    )
    out["is_outlier"] = is_spike.fillna(False).astype(bool)

    _record(
        quality,
        "Price spikes flagged",
        int(out["is_outlier"].sum()),
        f"jump and reversal each larger than {threshold:g}x the typical daily move",
    )
    return out


def replace_outliers(df: pd.DataFrame, quality: QualityLog | None = None) -> pd.DataFrame:
    """Blank out flagged prices so the gap-filling step treats them as missing."""
    out = df.copy()
    out.loc[out["is_outlier"], "close"] = np.nan
    _record(quality, "Outlier prices blanked for refilling", int(out["is_outlier"].sum()))
    return out


def fill_gaps(df: pd.DataFrame, limit: int = 3, quality: QualityLog | None = None) -> pd.DataFrame:
    """Carry the last known price forward for at most ``limit`` days per gap.

    Longer gaps stay blank on purpose so they are visible instead of silently invented.
    """
    out = df.copy()
    blank_before = out["close"].isna()
    out["close"] = out.groupby("ticker")["close"].ffill(limit=limit)
    out["volume"] = out.groupby("ticker")["volume"].ffill(limit=limit)
    out["was_filled"] = (blank_before & out["close"].notna()).astype(bool)

    _record(quality, "Blank prices filled", int(out["was_filled"].sum()), f"forward fill, max {limit} days")
    _record(
        quality,
        "Blank prices left blank",
        int(out["close"].isna().sum()),
        f"gaps longer than {limit} days or at the start of a series",
    )
    return out


def validate_prices(df: pd.DataFrame, quality: QualityLog | None = None) -> pd.DataFrame:
    """Stop with a clear message if the data breaks basic rules."""
    problems = []

    nonpositive = int((df["close"] <= 0).sum())
    if nonpositive:
        problems.append(f"{nonpositive} prices are zero or negative")

    repeated = int(df.duplicated(subset=["ticker", "date"]).sum())
    if repeated:
        problems.append(f"{repeated} ticker-date pairs appear more than once")

    unordered = [
        str(ticker)
        for ticker, dates in df.groupby("ticker")["date"]
        if not dates.is_monotonic_increasing
    ]
    if unordered:
        problems.append(f"dates are out of order for: {', '.join(unordered)}")

    if problems:
        raise ValueError("Price data failed validation:\n - " + "\n - ".join(problems))

    _record(quality, "Validation checks passed", 3, "positive prices, unique dates, sorted dates")
    return df


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Add daily log returns (``log_ret``) and simple returns (``ret``) per ticker."""
    out = df.copy()
    log_close = np.log(out["close"])
    out["log_ret"] = log_close.groupby(out["ticker"]).diff()
    out["ret"] = np.expm1(out["log_ret"])
    return out


def clean_prices(
    raw: pd.DataFrame,
    fill_limit: int = 3,
    outlier_window: int = 21,
    outlier_threshold: float = 8.0,
    quality: QualityLog | None = None,
) -> pd.DataFrame:
    """Run every cleaning step in order on a DataFrame returned by ``load_prices``."""
    df = standardize_columns(raw, quality)
    df = drop_duplicates(df, quality)
    df = reindex_business_days(df, quality)
    df = flag_outliers(df, window=outlier_window, threshold=outlier_threshold, quality=quality)
    df = replace_outliers(df, quality)
    df = fill_gaps(df, limit=fill_limit, quality=quality)
    df = validate_prices(df, quality)
    df = compute_returns(df)
    _record(quality, "Rows in clean output", len(df))
    return df[list(CLEAN_COLUMNS)]


def load_clean_prices(path: str | Path) -> pd.DataFrame:
    """Read the CSV written by 01_clean_prices.py."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(
            f"Clean price file not found: {source}\n"
            "Run step 1 first: python scripts/01_clean_prices.py"
        )
    df = pd.read_csv(source, parse_dates=["date"])
    missing = [column for column in ("date", "ticker", "close", "log_ret") if column not in df.columns]
    if missing:
        raise ValueError(f"{source.name} is missing column(s): {', '.join(missing)}")
    return df.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
