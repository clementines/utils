import numpy as np
import pandas as pd
import pytest

from consulting_pipeline.timeseries.features import (
    DEFAULT_FEATURES,
    TARGET_FWD_VOL,
    TARGET_NEXT_RET,
    TARGET_UP,
    VOLATILITY_FEATURES,
    add_all_features,
    add_lags,
    build_model_frame,
    make_targets,
)


def test_features_do_not_use_future_rows(clean):
    """Features computed with the future removed must match features computed on all rows."""
    cutoff = clean["date"].quantile(0.6)
    columns = sorted(set(DEFAULT_FEATURES) | set(VOLATILITY_FEATURES))
    full = add_all_features(clean)
    truncated = add_all_features(clean[clean["date"] <= cutoff])

    left = full[full["date"] <= cutoff].set_index(["ticker", "date"])[columns].sort_index()
    right = truncated.set_index(["ticker", "date"])[columns].sort_index()
    pd.testing.assert_frame_equal(left, right)


def test_lags_stay_within_each_ticker():
    df = pd.DataFrame(
        {"ticker": ["A", "A", "B", "B"], "log_ret": [0.1, 0.2, 0.3, 0.4]}
    )
    out = add_lags(df, "log_ret", (1,))
    assert np.isnan(out.loc[2, "log_ret_lag1"])
    assert out["log_ret_lag1"].tolist()[1] == 0.1


def test_targets_look_forward_only(clean):
    data = make_targets(clean)
    acme = data[data["ticker"] == "ACME"].reset_index(drop=True)
    assert acme.loc[10, TARGET_NEXT_RET] == acme.loc[11, "log_ret"]
    assert acme.loc[10, TARGET_UP] == float(acme.loc[11, "log_ret"] > 0)
    expected_vol = acme.loc[11:15, "log_ret"].std()
    assert acme.loc[10, TARGET_FWD_VOL] == pytest.approx(expected_vol)


def test_build_model_frame_drops_blanks_and_sorts(modeling_data):
    frame = build_model_frame(modeling_data, DEFAULT_FEATURES, TARGET_NEXT_RET, ticker="ACME")
    assert frame[[*DEFAULT_FEATURES, TARGET_NEXT_RET]].notna().all().all()
    assert frame["date"].is_monotonic_increasing


def test_build_model_frame_unknown_ticker(modeling_data):
    with pytest.raises(ValueError, match="Available tickers"):
        build_model_frame(modeling_data, DEFAULT_FEATURES, TARGET_NEXT_RET, ticker="NOPE")
