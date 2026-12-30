"""Shared asset encoder and cross-sectional attention forecaster."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .portfolio import backtest_portfolio


class CrossSectionalNetwork(nn.Module):

    def __init__(self, n_features, hidden=32):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden)
        )

        self.attention = nn.MultiheadAttention(
            hidden,
            num_heads=4,
            batch_first=True
        )

        self.norm = nn.LayerNorm(hidden)

        self.head = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):

        encoded = self.encoder(x)

        attended, _ = self.attention(
            encoded,
            encoded,
            encoded,
            need_weights=False
        )

        context = self.norm(
            encoded + attended
        )

        market = context.mean(
            dim=1, keepdim=True
        ).expand_as(context)

        combined = torch.cat(
            [context, market],
            dim=-1
        )

        return self.head(
            combined
        ).squeeze(-1)


@dataclass
class CrossSectionalPolicy:

    network: object
    mean: np.ndarray
    std: np.ndarray
    edge_bps: float = 17.0

    def positions(self, features):

        x = (features - self.mean) / self.std

        self.network.eval()

        with torch.no_grad():

            predictions = torch.cat([
                self.network(batch)
                for batch in torch.tensor(
                    x, dtype=torch.float32
                ).split(512)
            ]).numpy().astype(np.float64)

        positive = np.maximum(
            predictions - self.edge_bps / 100,
            0
        )

        return positive / np.maximum(
            positive.sum(axis=1, keepdims=True),
            1.0
        )


def supervised_arrays(data, horizon=24):

    returns = data.next_returns

    n = len(returns) - horizon

    if n < 30:
        raise ValueError(
            "Insufficient observations"
        )

    labels = np.ones(
        (n, returns.shape[1])
    )

    # Signal at t, execution at t+1.
    # All labels remain inside this window.

    for offset in range(1, horizon + 1):

        labels *= (
            1 + returns[offset:offset+n]
        )

    return (
        data.features[:n],
        (labels - 1) * 100
    )


def fit_cross_sectional(
    train, validation, config, seed=42
):

    torch.manual_seed(seed)
    torch.set_num_threads(1)

    xtr, ytr = supervised_arrays(train)
    xva, yva = supervised_arrays(validation)

    mean = xtr.mean(
        axis=(0, 1), keepdims=True
    )

    std = np.maximum(
        xtr.std(
            axis=(0, 1), keepdims=True
        ),
        1e-5
    )

    xtr = torch.tensor(
        (xtr - mean) / std,
        dtype=torch.float32
    )

    ytr = torch.tensor(
        ytr,
        dtype=torch.float32
    )

    network = CrossSectionalNetwork(
        xtr.shape[-1]
    )

    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=0.001,
        weight_decay=0.001
    )

    best_state = None
    best_score = -float("inf")
    best_edge = None
    best_epoch = None

    for epoch in range(config.torch_epochs):

        network.train()

        for start in range(0, len(xtr), 256):

            x = xtr[start:start+256]
            y = ytr[start:start+256]

            prediction = network(x)

            absolute_loss = nn.functional.smooth_l1_loss(
                prediction, y
            )

            relative_prediction = (
                prediction
                - prediction.mean(
                    dim=1, keepdim=True
                )
            )

            relative_target = (
                y - y.mean(
                    dim=1, keepdim=True
                )
            )

            relative_loss = nn.functional.smooth_l1_loss(
                relative_prediction,
                relative_target
            )

            loss = (
                absolute_loss
                + 0.5 * relative_loss
            )

            optimizer.zero_grad()
            loss.backward()

            nn.utils.clip_grad_norm_(
                network.parameters(), 1.0
            )

            optimizer.step()

        for edge in (0, 17, 34, 68):

            policy = CrossSectionalPolicy(
                network, mean, std, edge
            )

            targets = policy.positions(
                validation.features
            )

            result = backtest_portfolio(
                targets,
                validation.next_returns,
                fee_bps=config.fee_bps,
                spread_bps=config.spread_bps,
                slippage_bps=config.slippage_bps,
                threshold=0.01,
                rebalance_every=24,
                max_exposure=config.max_exposure,
                frequency=config.frequency
            )

            score = (
                np.clip(result.sharpe, -8, 8)
                - 2 * result.max_drawdown
                - config.turnover_penalty
                * 100 * result.turnover
                / len(validation.timestamp)
            )

            if score > best_score:

                best_score = float(score)
                best_edge = edge
                best_epoch = epoch + 1

                best_state = {
                    k: v.detach().clone()
                    for k, v in
                    network.state_dict().items()
                }

    network.load_state_dict(best_state)

    return CrossSectionalPolicy(
        network, mean, std, best_edge
    ), {
        "cross_sectional_epoch": best_epoch,
        "cross_sectional_edge_bps": best_edge,
        "cross_sectional_validation_fitness":
            best_score
    }
