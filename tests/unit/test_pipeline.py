from pathlib import Path

import pandas as pd

from consulting_pipeline.core.cleaning import clean_strings, summarize
from consulting_pipeline.domains.finance.synthetic import generate_synthetic_prices
from consulting_pipeline.pipeline.runner import load_config, run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def test_saas_customers_csv_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    config = load_config(REPO_ROOT / "configs/clients/saas_customers.yaml")
    config.output.path = str(tmp_path / "saas_customers_clean.csv")

    result = run_pipeline(config)

    assert result is not None
    assert result["company"].tolist() == [
        "Acme Health",
        "Northwind SaaS",
        "Contoso Labs",
        "Fabrikam",
    ]
    assert result["email"].tolist() == [
        "alice@acme.com",
        "bob@northwind.io",
        "cara@contoso.io",
        "dan@fabrikam.com",
    ]
    written = pd.read_csv(tmp_path / "saas_customers_clean.csv")
    assert written["company"].tolist() == result["company"].tolist()
    assert written["email"].tolist() == result["email"].tolist()
