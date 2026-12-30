import numpy as np

from alphagrid.adaptive import (
    adaptive_positions,
    regime_positions
)


def generate_data(n_assets=2):
    rng = np.random.default_rng(42)

    returns = rng.normal(
        0.0001, 0.008,
        size=(1000, n_assets)
    )

    targets = rng.uniform(
        0, 1,
        size=(1000, n_assets)
    )

    targets /= (
        targets.sum(axis=1, keepdims=True) * 2
    )

    return targets, returns


def test_adaptive_no_future_leakage():
    targets, returns = generate_data()

    first = adaptive_positions(
        targets,
        returns,
        mlp_threshold=0.05,
        mlp_rebalance=24
    )

    changed = returns.copy()
    changed[700:] *= 3

    second = adaptive_positions(
        targets,
        changed,
        mlp_threshold=0.05,
        mlp_rebalance=24
    )

    np.testing.assert_allclose(
        first[:701],
        second[:701]
    )


def test_adaptive_supports_ten_assets():
    targets, returns = generate_data(10)

    result = adaptive_positions(
        targets,
        returns,
        mlp_threshold=0.05,
        mlp_rebalance=24
    )

    assert result.shape == (1000, 10)
    assert np.isfinite(result).all()
    assert (result >= 0).all()
    assert (result.sum(axis=1) <= 1 + 1e-9).all()


def test_regime_warmup():
    _, returns = generate_data()

    result = regime_positions(returns)

    assert np.all(result[:168] == 0)


def test_adaptive_prefix_consistency():
    targets, returns = generate_data()

    full = adaptive_positions(
        targets,
        returns,
        mlp_threshold=0.05,
        mlp_rebalance=24
    )

    prefix = adaptive_positions(
        targets[:600],
        returns[:600],
        mlp_threshold=0.05,
        mlp_rebalance=24
    )

    np.testing.assert_allclose(
        full[:600], prefix
    )
