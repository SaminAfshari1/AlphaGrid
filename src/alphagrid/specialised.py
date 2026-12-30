"""Dual-feature specialist controller with chronological selection."""

from dataclasses import dataclass

import numpy as np

from .portfolio import MultiAssetData, backtest_portfolio
from .adaptive import regime_positions
from .multi_agent import (
    agent_scores,
    execution_costs,
    fitness,
    select_execution,
)

LEARNED = (
    "price_mlp",
    "price_boosted",
    "price_attention",
    "advanced_mlp",
    "advanced_boosted",
    "advanced_attention",
)

GROUPS = {
    "full_intelligence": (
        *LEARNED, "regime", "cash"
    ),
    "mixed_intelligence": (
        "price_boosted",
        "price_attention",
        "advanced_mlp",
        "advanced_attention",
        "regime", "cash"
    ),
    "neural_intelligence": (
        "price_mlp",
        "price_attention",
        "advanced_mlp",
        "advanced_attention",
        "cash"
    ),
    "defensive_intelligence": (
        "price_boosted",
        "price_attention",
        "advanced_attention",
        "cash"
    ),
    "attention_specialist": (
        "price_attention",
        "advanced_attention",
        "cash"
    ),
    "cash_only": ("cash",),
}


@dataclass(frozen=True)
class SpecialistPlan:
    group: str
    threshold: float
    cadence: int
    validation_score: float


def price_view(data):

    if data.features.shape[-1] != 40:
        raise ValueError("Expected 40 advanced features")

    return MultiAssetData(
        data.timestamp,
        data.features[:, :, :9],
        data.next_returns,
        data.assets,
        data.frequency,
    )


def fit_specialists(train, validation, config, seed):

    from .torch_models import fit_torch_forecaster
    from .boosted import fit_boosted
    from .cross_sectional import fit_cross_sectional

    models = {}

    for prefix in ("price", "advanced"):

        tr = price_view(train) if prefix == "price" else train
        va = price_view(validation) if prefix == "price" else validation

        mlp, _ = fit_torch_forecaster(
            tr, va,
            seed=seed,
            epochs=config.torch_epochs,
            fee_bps=config.fee_bps,
            spread_bps=config.spread_bps,
            slippage_bps=config.slippage_bps,
            threshold=config.threshold,
            rebalance_every=config.rebalance_every,
            max_exposure=config.max_exposure,
            turnover_penalty=config.turnover_penalty,
            edge_candidates=config.torch_edge_candidates_bps,
        )

        boosted, _ = fit_boosted(
            tr, va, config, seed
        )

        attention, _ = fit_cross_sectional(
            tr, va, config, seed
        )

        models[prefix + "_mlp"] = mlp
        models[prefix + "_boosted"] = boosted
        models[prefix + "_attention"] = attention

    return models


def specialist_targets(data, models):

    targets = {}

    for name, model in models.items():

        features = (
            price_view(data).features
            if name.startswith("price_")
            else data.features
        )

        targets[name] = model.positions(features)

    targets["regime"] = regime_positions(
        data.next_returns
    )

    targets["cash"] = np.zeros_like(
        data.next_returns
    )

    return targets


def combine(targets, scores, group):

    names = GROUPS[group]

    z = np.column_stack([
        scores[name] for name in names
    ]) / .03

    z -= z.max(axis=1, keepdims=True)

    weights = np.exp(z)
    weights /= weights.sum(axis=1, keepdims=True)

    agents = np.stack([
        targets[name] for name in names
    ], axis=1)

    return (weights[:, :, None] * agents).sum(axis=1)


def fit_specialised(train, validation, config, seed):

    if config.frequency != "hourly":
        raise ValueError("Specialists require hourly data")

    if config.max_exposure != 1:
        raise ValueError("Specialists require max_exposure=1")

    if not config.tune_execution:
        raise ValueError("Enable validation execution tuning")

    if len(validation.timestamp) < 1000:
        raise ValueError("Need >=1000 validation observations")

    # Earlier validation: specialist selection.
    # Later validation: controller selection.
    split = len(validation.timestamp) // 2

    specialist_val = validation.window(0, split - 1)

    controller_val = validation.window(
        split, len(validation.timestamp)
    )

    models = fit_specialists(
        train, specialist_val, config, seed
    )

    early_targets = specialist_targets(
        specialist_val, models
    )

    settings = {
        name: select_execution(
            early_targets[name],
            specialist_val.next_returns,
            config,
        )
        for name in LEARNED
    }

    settings["regime"] = (.05, 24)
    settings["cash"] = (0., 24)

    targets = specialist_targets(
        controller_val, models
    )

    returns = controller_val.next_returns

    scores = agent_scores(
        targets, returns, settings, config
    )

    # Cash establishes a zero-fitness baseline.
    best = SpecialistPlan("cash_only", 0., 24, 0.)

    for group in GROUPS:

        if group == "cash_only":
            continue

        combined = combine(targets, scores, group)

        for threshold in config.validation_thresholds:

            for cadence in config.validation_rebalances:

                result = backtest_portfolio(
                    combined, returns,
                    threshold=threshold,
                    rebalance_every=cadence,
                    **execution_costs(config),
                )

                score = fitness(
                    result, len(returns), config
                )

                if score > best.validation_score:

                    best = SpecialistPlan(
                        group, threshold, cadence, score
                    )

    return models, best, settings


def specialised_positions(data, models, plan, settings, config):

    targets = specialist_targets(data, models)

    scores = agent_scores(
        targets,
        data.next_returns,
        settings,
        config,
    )

    return combine(targets, scores, plan.group)
