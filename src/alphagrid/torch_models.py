"""Optional PyTorch supervised return forecaster.

It forecasts t+1->t+2 from history through t, consistent with the
conservative one-completed-bar execution delay. Validation controls
checkpoint selection; no test information is observed during fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .portfolio import MultiAssetData


@dataclass
class TorchForecaster:
    network: object
    feature_mean: np.ndarray
    feature_std: np.ndarray
    n_assets: int
    scale: float = 100.0
    minimum_edge_bps: float = 0.0

    def positions(self, features: np.ndarray) -> np.ndarray:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install the optional ML dependency: pip install -e '.[ml]'") from exc
        flat = features.reshape(len(features), -1)
        x = (flat - self.feature_mean) / self.feature_std
        self.network.eval()
        with torch.no_grad():
            forecasts = self.network(torch.as_tensor(x, dtype=torch.float32)).cpu().numpy().astype(np.float64)
        # Positive forecast -> long; negative forecast -> cash. Cap weights
        # to long-only with an explicit cash alternative.
        positive = np.clip(forecasts - self.minimum_edge_bps / 100.0, 0, None)
        return positive / np.maximum(positive.sum(axis=1, keepdims=True), 0.10)


def fit_torch_forecaster(train: MultiAssetData, validation: MultiAssetData,
                         *, seed: int = 42, epochs: int = 50, hidden: int = 32,
                         learning_rate: float = 0.001, fee_bps: float = 10.0,
                         slippage_bps: float = 5.0, spread_bps: float = 0.0,
                         threshold: float = 0.01,
                         max_exposure: float = 1.0, rebalance_every: int = 1,
                         turnover_penalty: float = 0.0,
                         min_edge_bps: float = 0.0,
                         edge_candidates: tuple[float, ...] | None = None) -> tuple[TorchForecaster, dict]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is optional; install it via pip install -e '.[ml]'") from exc
    if (min(len(train.next_returns), len(validation.next_returns)) < 4 or epochs < 1
            or turnover_penalty < 0 or not np.isfinite(min_edge_bps) or min_edge_bps < 0):
        raise ValueError("Need >=4 observations and >=1 epoch")
    edges = (float(min_edge_bps),) if edge_candidates is None else tuple(float(e) for e in edge_candidates)
    if not edges or any(not np.isfinite(e) or e < 0 for e in edges):
        raise ValueError("edge_candidates must be finite non-negative basis points")
    torch.manual_seed(seed)
    # CPU execution avoids hardware-specific nondeterminism in this baseline.
    torch.set_num_threads(1)
    xtr = train.features[:-1].reshape(len(train.features)-1, -1)
    xva = validation.features[:-1].reshape(len(validation.features)-1, -1)
    # Signal made using completed close[t], executed at close[t+1], then
    # performance earned over close[t+1]->close[t+2] = returns[t+1].
    ytr = train.next_returns[1:] * 100
    yva = validation.next_returns[1:] * 100
    mean = xtr.mean(axis=0)
    std = np.maximum(xtr.std(axis=0), 1e-5)
    x_train = torch.tensor((xtr-mean)/std, dtype=torch.float32)
    x_val = torch.tensor((xva-mean)/std, dtype=torch.float32)
    y_train = torch.tensor(ytr, dtype=torch.float32)
    y_val = torch.tensor(yva, dtype=torch.float32)
    n_assets = len(train.assets)
    network = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], hidden),
                                  torch.nn.Tanh(), torch.nn.Linear(hidden, n_assets))
    opt = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=0.0005)
    from .portfolio import backtest_portfolio
    best, best_fitness, best_loss, best_epoch = None, -float("inf"), float("inf"), 0
    for epoch in range(epochs):
        network.train()
        opt.zero_grad()
        forecasts = network(x_train)
        loss = torch.nn.functional.mse_loss(forecasts, y_train)
        if turnover_penalty:
            # Differentiable proxy for strategy turnover. The simulator
            # remains the authority on true drift-aware executed turnover.
            positive = torch.relu(forecasts)
            weights = positive / positive.sum(dim=1, keepdim=True).clamp_min(0.10)
            proxy_turnover = torch.abs(weights[1:] - weights[:-1]).sum(dim=1).mean()
            loss = loss + turnover_penalty * proxy_turnover
        loss.backward()
        opt.step()
        network.eval()
        with torch.no_grad():
            val_loss = float(torch.nn.functional.mse_loss(network(x_val), y_val).item())
        # Checkpoint selection is based on validation AFTER-COST portfolio
        # performance, not just prediction MSE; never use future test data.
        for edge in edges:
            policy = TorchForecaster(network, mean, std, n_assets, minimum_edge_bps=edge)
            outcome = backtest_portfolio(policy.positions(validation.features), validation.next_returns,
                                         fee_bps=fee_bps, slippage_bps=slippage_bps, spread_bps=spread_bps,
                                         threshold=threshold, max_exposure=max_exposure,
                                         rebalance_every=rebalance_every, frequency=validation.frequency)
            fitness = float(np.clip(outcome.sharpe, -8, 8) - 2*outcome.max_drawdown
                            - turnover_penalty*100*outcome.turnover/len(validation.timestamp))
            if fitness > best_fitness:
                best_fitness, best_loss, best_epoch = fitness, val_loss, epoch + 1
                best_edge = edge
                best = {k: v.detach().clone() for k, v in network.state_dict().items()}
    network.load_state_dict(best)
    return TorchForecaster(network, mean, std, n_assets, minimum_edge_bps=best_edge), {
        "best_epoch": best_epoch, "validation_mse_scaled": best_loss,
        "seed": seed, "epochs_budget": epochs, "hidden": hidden,
        "validation_method": "Validation-only checkpoint AND forecast-edge selection; after-cost Sharpe minus drawdown/turnover",
        "validation_risk_fitness": best_fitness, "rebalance_every": rebalance_every,
        "turnover_penalty": turnover_penalty, "selected_min_edge_bps": best_edge,
        "edge_candidates_bps": list(edges),
    }
