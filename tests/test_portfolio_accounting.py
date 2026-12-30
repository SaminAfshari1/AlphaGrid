import numpy as np

from alphagrid.portfolio import backtest_portfolio


def test_exact_full_purchase_cost():

    signals = np.ones((3, 1))
    returns = np.zeros_like(signals)

    result = backtest_portfolio(
        signals,
        returns,
        fee_bps=100,
        spread_bps=0,
        slippage_bps=0
    )

    expected = 1 / 1.01

    np.testing.assert_allclose(
        result.equity[-1],
        expected,
        atol=1e-10
    )


def test_purchase_then_price_increase():

    signals = np.ones((3, 1))
    returns = np.zeros_like(signals)

    returns[1, 0] = 0.10

    result = backtest_portfolio(
        signals,
        returns,
        fee_bps=100,
        spread_bps=0,
        slippage_bps=0
    )

    expected = 1.10 / 1.01

    np.testing.assert_allclose(
        result.equity[-1],
        expected,
        atol=1e-10
    )


def test_buy_then_sell():

    signals = np.array([
        [1.0],
        [0.0],
        [0.0]
    ])

    returns = np.zeros_like(signals)

    result = backtest_portfolio(
        signals,
        returns,
        fee_bps=100,
        spread_bps=0,
        slippage_bps=0
    )

    expected = 0.99 / 1.01

    np.testing.assert_allclose(
        result.equity[-1],
        expected,
        atol=1e-10
    )


def test_cash_has_no_costs():

    signals = np.zeros((100, 3))
    returns = np.full((100, 3), 0.01)

    result = backtest_portfolio(
        signals,
        returns
    )

    np.testing.assert_allclose(
        result.equity, 1.0
    )

    assert result.turnover == 0
    assert result.cost_fraction_sum == 0


def test_zero_cost_weight_drift():

    signals = np.full((3, 2), 0.5)

    returns = np.array([
        [0.0, 0.0],
        [0.1, 0.0],
        [0.1, 0.0]
    ])

    result = backtest_portfolio(
        signals,
        returns,
        fee_bps=0,
        spread_bps=0,
        slippage_bps=0,
        rebalance_every=24
    )

    np.testing.assert_allclose(
        result.equity[-1],
        0.5 * 1.1**2 + 0.5,
        atol=1e-10
    )
