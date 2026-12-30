import numpy as np

from alphagrid.portfolio import MultiAssetData
from alphagrid.specialised import (
    GROUPS,
    LEARNED,
    price_view,
    combine,
)
from alphagrid.multi_agent import agent_scores
from alphagrid.multi_experiment import MultiExperimentConfig


def test_price_view():

    rng = np.random.default_rng(42)

    data = MultiAssetData(
        np.arange(800),
        rng.normal(size=(800, 3, 40)),
        rng.normal(0, .01, size=(800, 3)),
        ("A", "B", "C"),
        "hourly",
    )

    view = price_view(data)

    assert view.features.shape == (800, 3, 9)

    np.testing.assert_array_equal(
        view.features, data.features[:, :, :9]
    )

    np.testing.assert_array_equal(
        view.next_returns, data.next_returns
    )

    np.testing.assert_array_equal(
        view.timestamp, data.timestamp
    )


def sample():

    rng = np.random.default_rng(42)

    returns = rng.normal(
        0, .005, size=(800, 3)
    )

    targets = {}

    for name in (*LEARNED, "regime", "cash"):

        x = rng.random((800, 3))

        targets[name] = (
            x / np.maximum(
                x.sum(axis=1, keepdims=True), 1
            )
        )

    targets["cash"][:] = 0

    settings = {
        name: (.005, 24)
        for name in targets
    }

    return targets, returns, settings


def test_valid_allocations():

    targets, returns, settings = sample()

    scores = agent_scores(
        targets, returns, settings,
        MultiExperimentConfig()
    )

    for group in GROUPS:

        x = combine(targets, scores, group)

        assert np.isfinite(x).all()
        assert (x >= 0).all()
        assert (x.sum(axis=1) <= 1 + 1e-10).all()


def test_cash_only():

    targets, returns, settings = sample()

    scores = agent_scores(
        targets, returns, settings,
        MultiExperimentConfig()
    )

    assert not combine(
        targets, scores, "cash_only"
    ).any()


def test_future_returns_cannot_change_past_scores():

    targets, returns, settings = sample()

    cfg = MultiExperimentConfig()

    original = agent_scores(
        targets, returns, settings, cfg
    )

    changed = returns.copy()
    changed[600:] *= -5

    modified = agent_scores(
        targets, changed, settings, cfg
    )

    for group in GROUPS:

        a = combine(targets, original, group)
        b = combine(targets, modified, group)

        np.testing.assert_allclose(
            a[:601], b[:601]
        )
