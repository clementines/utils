import pandas as pd
import pytest

from consulting_pipeline.domains.finance.synthetic import add_data_issues, make_sample_prices
from consulting_pipeline.timeseries.cleaning import clean_prices
from consulting_pipeline.timeseries.features import add_all_features, make_targets


@pytest.fixture(scope="session")
def raw_prices() -> pd.DataFrame:
    return add_data_issues(make_sample_prices(seed=3), seed=3)


@pytest.fixture(scope="session")
def clean(raw_prices) -> pd.DataFrame:
    return clean_prices(raw_prices)


@pytest.fixture(scope="session")
def modeling_data(clean) -> pd.DataFrame:
    return make_targets(add_all_features(clean))
