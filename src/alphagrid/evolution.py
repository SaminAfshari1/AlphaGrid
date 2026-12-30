"""Seeded, simple evolutionary search with validation-based final selection."""

from dataclasses import dataclass

import numpy as np

from .backtest import backtest
from .features import Dataset
from .policy import NeuralPolicy


@dataclass(frozen=True)
class EvolutionConfig:
    seed: int = 42
    population: int = 24
    generations: int = 12
    elite: int = 5
    mutation_scale: float = 0.20
    fee_bps: float = 10.0

    def validate(self):
        if self.population < 4 or self.generations < 1 or not (1 <= self.elite < self.population):
            raise ValueError("Require population >=4, generations>=1 and 1<=elite<population")
        if self.mutation_scale <= 0:
            raise ValueError("mutation_scale must be >0")
        if self.fee_bps < 0:
            raise ValueError("fee_bps must be nonnegative")


def objective(params: np.ndarray, data: Dataset, fee_bps: float) -> float:
    exposure = NeuralPolicy(params).positions(data.features)
    result = backtest(exposure, data.next_returns, fee_bps)
    # Capped Sharpe prevents degenerate zero-volatility models dominating.
    return float(np.clip(result.annualized_sharpe, -10, 10) - 2.0 * result.max_drawdown)


def evolve(train: Dataset, validation: Dataset, cfg: EvolutionConfig):
    """Fit on train only; use validation only to choose among top train candidates.

    The test set must NOT be passed to this function. Final test is evaluated
    once after choosing the champion, avoiding test-set tuning.
    """
    cfg.validate()
    rng = np.random.default_rng(cfg.seed)
    n = NeuralPolicy.n_parameters()
    population = rng.normal(0, 0.3, size=(cfg.population, n))
    history: list[dict] = []
    finalists = []
    for generation in range(cfg.generations):
        scores = np.array([objective(p, train, cfg.fee_bps) for p in population])
        best = np.argsort(scores)[::-1]
        elite_pool = population[best[:cfg.elite]].copy()
        finalists.extend([x.copy() for x in elite_pool])
        history.append({
            "generation": generation + 1,
            "best_train_score": round(float(scores[best[0]]), 6),
            "mean_train_score": round(float(scores.mean()), 6),
        })
        children = []
        for _ in range(cfg.population - cfg.elite):
            parent = elite_pool[rng.integers(cfg.elite)]
            child = parent + rng.normal(0, cfg.mutation_scale, size=n)
            children.append(child)
        population = np.vstack((elite_pool, np.array(children)))
    # Final validation pass: never use untouched test observations here.
    validation_scores = np.array([objective(p, validation, cfg.fee_bps) for p in finalists])
    selected = finalists[int(np.argmax(validation_scores))]
    return NeuralPolicy(selected), history
