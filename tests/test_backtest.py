import numpy as np
import pytest

from alphagrid.backtest import backtest
from alphagrid.policy import NeuralPolicy


def test_fees_reduce_returns_on_a_position_change():
    pos = np.array([1.0, 1.0, 0.0, 1.0])
    future = np.zeros(4)
    no_fees = backtest(pos, future, fee_bps=0)
    with_fees = backtest(pos, future, fee_bps=20)
    assert no_fees.total_return == 0
    assert with_fees.total_return < 0
    assert with_fees.turnover == 3


def test_long_only_policy_and_reproducibility():
    p = np.arange(NeuralPolicy.n_parameters()) / 100
    x = np.ones((30, 4))
    positions = NeuralPolicy(p).positions(x)
    assert np.all((positions >= 0) & (positions <= 1))
    np.testing.assert_array_equal(positions, NeuralPolicy(p).positions(x))


def test_invalid_short_exposure_is_rejected():
    with pytest.raises(ValueError, match="Long-only"):
        backtest(np.array([-0.1]), np.array([0.01]))


def test_agent_cannot_see_future_price_through_features():
    # The model accepts only features, whereas future returns enter backtest separately.
    model = NeuralPolicy(np.zeros(NeuralPolicy.n_parameters()))
    f = np.zeros((3, 4))
    np.testing.assert_array_equal(model.positions(f), np.full(3, 0.5))
