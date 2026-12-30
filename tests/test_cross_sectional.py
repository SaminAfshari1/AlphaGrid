import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alphagrid.cross_sectional import (
    CrossSectionalNetwork,
    CrossSectionalPolicy,
    supervised_arrays
)

from alphagrid.portfolio import MultiAssetData


def test_variable_asset_count():

    network = CrossSectionalNetwork(9)

    for assets in (2, 10, 30, 100):

        x = torch.randn(8, assets, 9)

        assert network(x).shape == (
            8, assets
        )


def test_asset_permutation():

    network = CrossSectionalNetwork(9)
    network.eval()

    x = torch.randn(8, 10, 9)
    permutation = torch.randperm(10)

    with torch.no_grad():

        original = network(x)

        changed = network(
            x[:, permutation]
        )

    torch.testing.assert_close(
        changed,
        original[:, permutation],
        atol=1e-5,
        rtol=1e-5
    )


def test_long_only_positions():

    network = CrossSectionalNetwork(9)

    policy = CrossSectionalPolicy(
        network,
        np.zeros((1, 1, 9)),
        np.ones((1, 1, 9))
    )

    x = np.random.default_rng(42).normal(
        size=(100, 10, 9)
    )

    positions = policy.positions(x)

    assert positions.shape == (100, 10)
    assert np.isfinite(positions).all()
    assert (positions >= 0).all()

    assert (
        positions.sum(axis=1) <= 1 + 1e-9
    ).all()


def test_label_execution_delay():

    returns = np.zeros((100, 2))

    returns[0] = 0.9
    returns[1] = 0.1
    returns[2] = 0.2

    data = MultiAssetData(
        np.arange(100),
        np.zeros((100, 2, 9)),
        returns,
        ("A", "B"),
        "hourly"
    )

    x, y = supervised_arrays(
        data, horizon=2
    )

    np.testing.assert_allclose(
        y[0], [32, 32]
    )

    assert len(x) == 98
    assert len(y) == 98
