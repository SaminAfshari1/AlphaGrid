"""Chronological multi-agent portfolio selection."""

from dataclasses import dataclass
import numpy as np
import pandas as pd

from .portfolio import backtest_portfolio
from .adaptive import regime_positions


GROUPS = {
    "original_four": (
        "torch_mlp", "boosted", "regime", "cash"
    ),
    "new_five": (
        "torch_mlp", "boosted", "torch_cs",
        "regime", "cash"
    ),
    "replacement_four": (
        "torch_cs", "boosted", "regime", "cash"
    ),
    "specialist_three": (
        "torch_cs", "boosted", "cash"
    )
}


@dataclass(frozen=True)
class MultiAgentPlan:
    group: str
    threshold: float
    cadence: int
    validation_score: float


def execution_costs(config):

    return {
        "fee_bps": config.fee_bps,
        "spread_bps": config.spread_bps,
        "slippage_bps": config.slippage_bps,
        "frequency": config.frequency,
        "max_exposure": config.max_exposure
    }


def fitness(result, n, config):

    return float(
        np.clip(result.sharpe, -8, 8)
        - 2 * result.max_drawdown
        - config.turnover_penalty
        * 100 * result.turnover / n
    )


def select_execution(targets, returns, config):

    best_score = -float("inf")
    chosen = None

    for threshold in config.validation_thresholds:

        for cadence in config.validation_rebalances:

            result = backtest_portfolio(
                targets,
                returns,
                threshold=threshold,
                rebalance_every=cadence,
                **execution_costs(config)
            )

            score = fitness(
                result, len(returns), config
            )

            if score > best_score:

                best_score = score
                chosen = (threshold, cadence)

    return chosen


def prepare_agents(data, policies):

    targets = {
        name: policies[name](data)
        for name in (
            "torch_mlp",
            "boosted",
            "torch_cs"
        )
    }

    targets["regime"] = regime_positions(
        data.next_returns
    )

    targets["cash"] = np.zeros_like(
        data.next_returns
    )

    return targets


def agent_scores(
    targets, returns, settings, config
):

    scores = {}

    for name, positions in targets.items():

        threshold, cadence = settings[name]

        result = backtest_portfolio(
            positions,
            returns,
            threshold=threshold,
            rebalance_every=cadence,
            **execution_costs(config)
        )

        past = pd.Series(
            result.net_returns
        ).shift(1)

        scores[name] = (
            past.rolling(336).mean() * 336
            - past.rolling(336).std()
            * np.sqrt(336)
        ).fillna(0).to_numpy()

    return scores


def combine_agents(
    targets, scores, group, temperature=0.03
):

    names = GROUPS[group]

    z = np.column_stack([
        scores[name] for name in names
    ]) / temperature

    z -= z.max(axis=1, keepdims=True)

    weights = np.exp(z)

    weights /= weights.sum(
        axis=1, keepdims=True
    )

    agents = np.stack([
        targets[name] for name in names
    ], axis=1)

    combined = (
        weights[:, :, None] * agents
    ).sum(axis=1)

    return combined


def fit_multi_agent(validation, policies, config):

    if config.frequency != "hourly":
        raise ValueError(
            "Multi-agent controller requires hourly data"
        )

    if config.max_exposure != 1:
        raise ValueError(
            "Multi-agent controller requires max_exposure=1"
        )

    returns = validation.next_returns

    targets = prepare_agents(
        validation, policies
    )

    settings = {
        name: select_execution(
            targets[name], returns, config
        )
        for name in (
            "torch_mlp",
            "boosted",
            "torch_cs"
        )
    }

    settings["regime"] = (0.05, 24)
    settings["cash"] = (0.0, 24)

    scores = agent_scores(
        targets, returns, settings, config
    )

    best = None

    for group in GROUPS:

        combined = combine_agents(
            targets, scores, group
        )

        for threshold in config.validation_thresholds:

            for cadence in config.validation_rebalances:

                result = backtest_portfolio(
                    combined,
                    returns,
                    threshold=threshold,
                    rebalance_every=cadence,
                    **execution_costs(config)
                )

                score = fitness(
                    result, len(returns), config
                )

                if best is None or score > best.validation_score:

                    best = MultiAgentPlan(
                        group,
                        threshold,
                        cadence,
                        score
                    )

    return best, settings


def multi_agent_positions(
    data, policies, plan, settings, config
):

    targets = prepare_agents(data, policies)

    scores = agent_scores(
        targets,
        data.next_returns,
        settings,
        config
    )

    return combine_agents(
        targets, scores, plan.group
    )
