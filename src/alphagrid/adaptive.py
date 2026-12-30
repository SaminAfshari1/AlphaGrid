"""Chronological adaptive portfolio allocation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .portfolio import backtest_portfolio


@dataclass(frozen=True)
class AdaptiveConfig:
    trend_lookback: int = 168
    performance_lookback: int = 336
    temperature: float = 0.03
    minimum_weight: float = 0.20
    maximum_weight: float = 0.80
    threshold: float = 0.05
    rebalance_every: int = 24


def regime_positions(returns, config=None):
    config = config or AdaptiveConfig()

    market = pd.Series(returns.mean(axis=1))

    trend = (
        (1 + market.shift(1))
        .rolling(
            config.trend_lookback,
            min_periods=config.trend_lookback
        )
        .apply(np.prod, raw=True) - 1
    )

    exposure = np.select(
        [
            trend > 0.05,
            trend > 0.01,
            trend > -0.01,
            trend > -0.05
        ],
        [1.0, 0.50, 0.25, 0.10],
        default=0.0
    )

    return np.repeat(
        exposure[:, None] / returns.shape[1],
        returns.shape[1],
        axis=1
    )


def adaptive_positions(
    targets,
    returns,
    *,
    mlp_threshold,
    mlp_rebalance,
    fee_bps=10,
    spread_bps=2,
    slippage_bps=5,
    config=None
):
    config = config or AdaptiveConfig()

    regime = regime_positions(returns, config)

    costs = {
        "fee_bps": fee_bps,
        "spread_bps": spread_bps,
        "slippage_bps": slippage_bps,
        "frequency": "hourly"
    }

    mlp_result = backtest_portfolio(
        targets,
        returns,
        threshold=mlp_threshold,
        rebalance_every=mlp_rebalance,
        **costs
    )

    regime_result = backtest_portfolio(
        regime,
        returns,
        threshold=config.threshold,
        rebalance_every=config.rebalance_every,
        **costs
    )

    def risk_score(result):
        past = pd.Series(
            result.net_returns
        ).shift(1)

        n = config.performance_lookback

        return (
            past.rolling(n).mean() * n
            - past.rolling(n).std() * np.sqrt(n)
        ).fillna(0).to_numpy()

    score = (
        risk_score(mlp_result)
        - risk_score(regime_result)
    )

    weights = np.clip(
        1 / (
            1 + np.exp(
                -np.clip(
                    score / config.temperature,
                    -20,
                    20
                )
            )
        ),
        config.minimum_weight,
        config.maximum_weight
    )

    return (
        weights[:, None] * targets
        + (1 - weights[:, None]) * regime
    )
