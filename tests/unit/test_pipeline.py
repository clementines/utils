import pandas as pd

from consulting_pipeline.core.cleaning import clean_strings, summarize
from consulting_pipeline.domains.finance.synthetic import generate_synthetic_prices


def test_generate_synthetic_prices_is_reproducible_with_seed():
    first = generate_synthetic_prices(seed=7)
    second = generate_synthetic_prices(seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_generate_synthetic_prices_has_expected_columns():
    df = generate_synthetic_prices(n_obs=10, seed=1)
    assert list(df.columns) == ["time", "return", "price"]
    assert len(df) == 10


def test_clean_strings_strips_whitespace():
    df = pd.DataFrame({"name": ["  Alice  ", "Bob"]})
    cleaned = clean_strings(df)
    assert cleaned["name"].tolist() == ["Alice", "Bob"]


def test_summarize_returns_numeric_stats():
    df = pd.DataFrame({"value": [1.0, 2.0, 3.0]})
    summary = summarize(df)
    assert "mean" in summary.index
    assert summary.loc["mean", "value"] == 2.0
