from types import SimpleNamespace

import numpy as np

from alphagrid.multi_agent import (
    GROUPS,
    MultiAgentPlan,
    multi_agent_positions
)


def example():

    rng = np.random.default_rng(42)

    returns = rng.normal(
        0, 0.005, size=(1000, 10)
    )

    features = rng.random(
        (1000, 10, 3)
    )

    policies = {
        "torch_mlp": lambda d: d.features[:, :, 0] / 10,
        "boosted": lambda d: d.features[:, :, 1] / 10,
        "torch_cs": lambda d: d.features[:, :, 2] / 10
    }

    settings = {
        name: (0.01, 24)
        for name in (
            "torch_mlp", "boosted",
            "torch_cs", "regime", "cash"
        )
    }

    config = SimpleNamespace(
        fee_bps=10,
        spread_bps=2,
        slippage_bps=5,
        frequency="hourly",
        max_exposure=1
    )

    data = SimpleNamespace(
        features=features,
        next_returns=returns
    )

    return data, policies, settings, config


def test_no_future_return_leakage():

    data, policies, settings, config = example()

    changed = SimpleNamespace(
        features=data.features.copy(),
        next_returns=data.next_returns.copy()
    )

    changed.next_returns[700:] += 0.03

    for group in GROUPS:

        plan = MultiAgentPlan(
            group, 0.005, 24, 0.0
        )

        a = multi_agent_positions(
            data, policies, plan,
            settings, config
        )

        b = multi_agent_positions(
            changed, policies, plan,
            settings, config
        )

        np.testing.assert_allclose(
            a[:701], b[:701]
        )


def test_valid_allocations():

    data, policies, settings, config = example()

    for group in GROUPS:

        plan = MultiAgentPlan(
            group, 0.005, 24, 0.0
        )

        positions = multi_agent_positions(
            data, policies, plan,
            settings, config
        )

        assert positions.shape == (1000, 10)
        assert np.isfinite(positions).all()
        assert (positions >= 0).all()

        assert (
            positions.sum(axis=1) <= 1 + 1e-9
        ).all()


def test_prefix_consistency():

    data, policies, settings, config = example()

    prefix = SimpleNamespace(
        features=data.features[:600],
        next_returns=data.next_returns[:600]
    )

    for group in GROUPS:

        plan = MultiAgentPlan(
            group, 0.005, 24, 0.0
        )

        full = multi_agent_positions(
            data, policies, plan,
            settings, config
        )

        short = multi_agent_positions(
            prefix, policies, plan,
            settings, config
        )

        np.testing.assert_allclose(
            full[:600], short
        )
