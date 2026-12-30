"""Interchangeable, long-only investment strategies and evolutionary optimisation."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .portfolio import MultiAssetData, backtest_portfolio


def equal_weight(data: MultiAssetData) -> np.ndarray:
    n, a = data.next_returns.shape
    return np.full((n, a), 1.0/a)


def momentum(data: MultiAssetData, *, threshold: float = 0.0) -> np.ndarray:
    """Choose strongest positive trailing 12-bar return, else hold cash."""
    signal = data.features[:, :, 2]
    winner = signal.argmax(axis=1)
    weights = np.zeros((len(signal), signal.shape[1]))
    indices = np.where(signal.max(axis=1) > threshold)[0]
    weights[indices, winner[indices]] = 1.0
    return weights


def inverse_volatility(data: MultiAssetData) -> np.ndarray:
    vol = np.maximum(data.features[:, :, 3], 0.01)
    inverse = 1.0 / vol
    return inverse / inverse.sum(axis=1, keepdims=True)


def cash(data: MultiAssetData) -> np.ndarray:
    return np.zeros_like(data.next_returns)


@dataclass(frozen=True)
class EvolvedPortfolioPolicy:
    parameters: np.ndarray
    n_assets: int
    hidden: int = 8
    n_features: int = 4

    @staticmethod
    def n_parameters(n_assets: int, hidden: int = 8, n_features: int = 4) -> int:
        return n_assets * (n_features * hidden + hidden + hidden + 1)

    def positions(self, features: np.ndarray) -> np.ndarray:
        if features.ndim != 3 or features.shape[1:] != (self.n_assets, self.n_features):
            raise ValueError("features have incorrect asset or feature dimensions")
        m, h, a = self.n_features, self.hidden, self.n_assets
        each = m*h + 2*h + 1
        if self.parameters.shape != (a * each,):
            raise ValueError("Unexpected evolved model parameter count")
        p = self.parameters.reshape(a, each)
        w1 = p[:, :m*h].reshape(a, m, h)
        b1 = p[:, m*h:m*h+h]
        w2 = p[:, m*h+h:m*h+2*h]
        b2 = p[:, -1]
        hidden = np.tanh(np.einsum("tam,amh->tah", features, w1) + b1)
        logits = np.clip(np.einsum("tah,ah->ta", hidden, w2) + b2, -20, 20)
        # Cash is a separate, fixed 0-logit option; probabilities add to 1
        # across risky assets plus cash, with no leverage or shorting.
        maxlog = np.maximum(0, logits.max(axis=1, keepdims=True))
        scores = np.exp(logits - maxlog)
        cash_score = np.exp(-maxlog)
        return scores / (scores.sum(axis=1, keepdims=True) + cash_score)


@dataclass(frozen=True)
class PortfolioEvolutionConfig:
    seed: int = 42
    population: int = 12
    generations: int = 5
    elites: int = 3
    mutation_scale: float = 0.16
    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    spread_bps: float = 0.0
    max_exposure: float = 1.0
    threshold: float = 0.0
    rebalance_every: int = 1
    turnover_penalty: float = 0.0

    def validate(self) -> None:
        if not 4 <= self.population <= 500 or not 1 <= self.generations <= 1000:
            raise ValueError("population must be [4,500], generations [1,1000]")
        if not 1 <= self.elites < self.population:
            raise ValueError("elite count must be at least 1 and below population")
        if not 0 < self.mutation_scale <= 10:
            raise ValueError("mutation scale must be (0,10]")
        if not isinstance(self.rebalance_every, int) or self.rebalance_every < 1:
            raise ValueError("rebalance_every must be a positive integer")
        if not np.isfinite(self.turnover_penalty) or self.turnover_penalty < 0 or self.turnover_penalty > 100:
            raise ValueError("turnover_penalty must be in [0,100]")


def fit_evolution(train: MultiAssetData, val: MultiAssetData,
                  cfg: PortfolioEvolutionConfig) -> tuple[EvolvedPortfolioPolicy, list[dict]]:
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)
    a = len(train.assets)
    n_features = train.features.shape[2]
    population = rng.normal(0, 0.35, size=(cfg.population, EvolvedPortfolioPolicy.n_parameters(a, n_features=n_features)))
    finalists = []
    history = []

    def fitness(weights: np.ndarray, data: MultiAssetData) -> float:
        policy = EvolvedPortfolioPolicy(weights, a, n_features=n_features)
        result = backtest_portfolio(policy.positions(data.features), data.next_returns,
                                    fee_bps=cfg.fee_bps, slippage_bps=cfg.slippage_bps, spread_bps=cfg.spread_bps,
                                    max_exposure=cfg.max_exposure, threshold=cfg.threshold,
                                    frequency=data.frequency, rebalance_every=cfg.rebalance_every)
        # Extra regularisation is deliberately separate from actual fees:
        # penalty is per 1% of average traded risky-weight per bar.
        turnover_regularisation = cfg.turnover_penalty * 100 * result.turnover / len(data.timestamp)
        return float(np.clip(result.sharpe, -8, 8) - 2 * result.max_drawdown - turnover_regularisation)

    for generation in range(cfg.generations):
        scores = np.array([fitness(params, train) for params in population])
        order = np.argsort(scores)[::-1]
        elite = population[order[:cfg.elites]].copy()
        finalists.extend(elite)
        history.append({"generation": generation+1,
                        "best_train_fitness": float(scores[order[0]]),
                        "mean_train_fitness": float(scores.mean())})
        offspring = np.stack([elite[rng.integers(len(elite))] +
                              rng.normal(0, cfg.mutation_scale, size=elite.shape[1])
                              for _ in range(cfg.population - cfg.elites)])
        population = np.concatenate((elite, offspring))
    validation_scores = np.array([fitness(p, val) for p in finalists])
    champion = EvolvedPortfolioPolicy(np.array(finalists[int(validation_scores.argmax())]), a, n_features=n_features)
    return champion, history
