import runpy
from pathlib import Path

import numpy as np

from alphagrid.portfolio import backtest_portfolio

simulate = runpy.run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "experiments/risk_supervisor_v0182.py"
    )
)["simulate"]

SETTINGS = dict(
    fee_bps=10,
    spread_bps=2,
    slippage_bps=5,
    threshold=0,
    max_exposure=1,
    frequency="hourly",
    rebalance_every=168,
)


def sample():
    signals = np.full((72, 3), 0.2)
    returns = np.zeros((72, 3))

    # Artificial 12% market crash.
    returns[24] = -0.12

    return signals, returns


def test_disabled_supervisor_matches_original():
    signals, returns = sample()

    original = backtest_portfolio(
        signals, returns, **SETTINGS
    )

    disabled, events = simulate(
        signals,
        returns,
        supervisor=False,
        **SETTINGS,
    )

    np.testing.assert_allclose(
        disabled.net_returns,
        original.net_returns,
    )
    np.testing.assert_allclose(
        disabled.exposures,
        original.exposures,
    )

    assert events == []


def test_supervisor_reduces_exposure_after_crash():
    signals, returns = sample()

    result, events = simulate(
        signals,
        returns,
        supervisor=True,
        **SETTINGS,
    )

    assert len(events) >= 1

    # Cannot react during the crashing bar itself.
    assert result.exposures[24].sum() > 0.1

    # Can react after the crash is observed.
    assert result.exposures[25].sum() <= 0.10000001

    assert events[0]["bar"] == 25
    assert events[0]["normal_rebalance"] is False


def test_future_returns_cannot_change_past():
    signals, returns = sample()

    first, _ = simulate(
        signals, returns,
        supervisor=True, **SETTINGS,
    )

    altered = returns.copy()
    altered[-1] = -0.5

    second, _ = simulate(
        signals, altered,
        supervisor=True, **SETTINGS,
    )

    np.testing.assert_allclose(
        first.exposures,
        second.exposures,
    )

    np.testing.assert_allclose(
        first.net_returns[:-1],
        second.net_returns[:-1],
    )
