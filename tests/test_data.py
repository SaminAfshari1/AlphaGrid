import numpy as np
import pandas as pd
import pytest

from alphagrid.data import synthetic_prices, validate_prices
from alphagrid.features import chronological_split, make_dataset


def test_synthetic_prices_are_reproducible():
    a = synthetic_prices(seed=7, periods=200)
    b = synthetic_prices(seed=7, periods=200)
    assert a.equals(b)
    assert (a.close > 0).all()


def test_non_hourly_prices_rejected():
    df = synthetic_prices(periods=100)
    # Construct an explicit UTC timestamp to avoid deprecated NumPy generic
    # datetime arithmetic on newer NumPy/pandas combinations.
    df.loc[2, "timestamp"] = pd.Timestamp("2025-01-01T02:05:00Z")
    with pytest.raises(ValueError, match="contiguous hourly"):
        validate_prices(df)


def test_features_use_only_past_prices():
    original = synthetic_prices(periods=180)
    previous = make_dataset(original)
    changed = original.copy()
    changed.loc[100:, "close"] *= 5.0  # Change all later prices.
    next_ds = make_dataset(changed)
    np.testing.assert_array_equal(previous.features[:80], next_ds.features[:80])


def test_splits_are_chronological_and_nonoverlapping():
    ds = make_dataset(synthetic_prices(periods=200))
    train, val, test = chronological_split(ds)
    assert train.timestamp[-1] < val.timestamp[0]
    assert val.timestamp[-1] < test.timestamp[0]
