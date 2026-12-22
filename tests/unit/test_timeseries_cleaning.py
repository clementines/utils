import numpy as np
import pandas as pd
import pytest

from consulting_pipeline.timeseries.cleaning import (
    QualityLog,
    drop_duplicates,
    fill_gaps,
    flag_outliers,
    load_prices,
    reindex_business_days,
    standardize_columns,
    validate_prices,
)


def _series(closes, ticker="AAA", start="2024-01-01"):
    dates = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"date": dates, "ticker": ticker, "close": closes, "volume": 1000.0})


def test_standardize_tidies_tickers_and_parses_types():
    raw = pd.DataFrame(
        {"date": ["2024-01-02", "not a date"], "ticker": ["  aaa ", "BBB"], "close": ["10.5", "x"], "volume": [1, 2]}
    )
    out = standardize_columns(raw)
    assert out["ticker"].tolist() == ["AAA"]
    assert out["close"].tolist() == [10.5]
    assert pd.api.types.is_datetime64_any_dtype(out["date"])


def test_drop_duplicates_removes_exact_and_conflicting_rows():
    df = _series([10.0, 11.0, 12.0])
    df = pd.concat([df, df.iloc[[0]], df.iloc[[1]].assign(close=99.0)], ignore_index=True)
    quality = QualityLog()
    out = drop_duplicates(df, quality)
    assert len(out) == 3
    assert quality.to_frame()["count"].tolist() == [1, 1]


def test_reindex_inserts_missing_business_days():
    df = _series([10.0, 11.0, 12.0, 13.0]).drop(index=[1, 2])
    out = reindex_business_days(df)
    assert len(out) == 4
    assert out["was_missing"].tolist() == [False, True, True, False]
    assert out["close"].isna().sum() == 2


def test_fill_gaps_respects_limit():
    df = _series([10.0, np.nan, np.nan, np.nan, np.nan, 15.0])
    out = fill_gaps(df, limit=3)
    assert out["close"].tolist()[:4] == [10.0, 10.0, 10.0, 10.0]
    assert np.isnan(out["close"].iloc[4])
    assert out["was_filled"].sum() == 3


def test_flag_outliers_catches_reversing_spike_but_keeps_persistent_jump():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 80)))
    closes[40] *= 6            # one-day spike that reverses
    closes[60:] *= 1.4         # genuine jump that persists
    out = flag_outliers(_series(closes))
    assert out.index[out["is_outlier"]].tolist() == [40]


def test_validate_rejects_negative_prices():
    with pytest.raises(ValueError, match="zero or negative"):
        validate_prices(_series([10.0, -1.0, 12.0]))


def test_load_prices_reports_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2024-01-02"], "price": [1.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="ticker, close"):
        load_prices(path)


def test_clean_sample_has_no_duplicates_and_one_spike(clean):
    assert not clean.duplicated(subset=["ticker", "date"]).any()
    assert clean["is_outlier"].sum() == 1
    assert (clean["close"].dropna() > 0).all()
