import numpy as np
import pandas as pd

from alphagrid.portfolio import (
    make_multi_dataset,
    synthetic_multi_prices
)


def example():

    frame = synthetic_multi_prices(
        periods=500
    )

    assets = [
        c for c in frame
        if c != "timestamp"
    ]

    rng = np.random.default_rng(42)

    for asset in assets:

        close = frame[asset]

        frame[f"{asset}__open"] = close * .999
        frame[f"{asset}__high"] = close * 1.01
        frame[f"{asset}__low"] = close * .99

        volume = rng.uniform(
            100, 1000, len(frame)
        )

        frame[f"{asset}__volume"] = volume

        frame[f"{asset}__quote_volume"] = (
            volume * close
        )

        frame[f"{asset}__trade_count"] = 100

        frame[f"{asset}__taker_buy_volume"] = (
            volume * .55
        )

        frame[f"{asset}__taker_buy_quote_volume"] = (
            volume * close * .55
        )

    return frame


def test_advanced_shape():

    data = make_multi_dataset(
        example(),
        feature_set="advanced"
    )

    assert data.features.shape == (
        427, 3, 40
    )

    assert np.isfinite(data.features).all()


def test_original_features_preserved():

    frame = example()

    old = make_multi_dataset(
        frame, feature_set="extended"
    )

    new = make_multi_dataset(
        frame, feature_set="advanced"
    )

    np.testing.assert_array_equal(
        old.features,
        new.features[:, :, :9]
    )

    np.testing.assert_array_equal(
        old.next_returns,
        new.next_returns
    )

    np.testing.assert_array_equal(
        old.timestamp,
        new.timestamp
    )


def test_no_future_information():

    frame = example()

    changed = frame.copy()

    columns = [
        c for c in changed
        if c != "timestamp"
    ]

    changed.loc[350:, columns] *= 2

    original = make_multi_dataset(
        frame, feature_set="advanced"
    )

    modified = make_multi_dataset(
        changed, feature_set="advanced"
    )

    # First feature observation is row 72.
    # Changes beginning at row 350 must not
    # affect features through row 349.

    np.testing.assert_allclose(
        original.features[:278],
        modified.features[:278]
    )


def test_prefix_consistency():

    frame = example()

    full = make_multi_dataset(
        frame, feature_set="advanced"
    )

    prefix = make_multi_dataset(
        frame.iloc[:300],
        feature_set="advanced"
    )

    np.testing.assert_allclose(
        full.features[:len(prefix.timestamp)],
        prefix.features
    )
