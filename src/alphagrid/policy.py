"""Small evolutionary neural policy implemented in NumPy for easy installation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NeuralPolicy:
    """One-hidden-layer MLP mapping 4 trailing features to long-only exposure."""

    parameters: np.ndarray
    n_features: int = 4
    hidden: int = 8

    @staticmethod
    def n_parameters(n_features: int = 4, hidden: int = 8) -> int:
        return n_features * hidden + hidden + hidden + 1

    def positions(self, features: np.ndarray) -> np.ndarray:
        if features.ndim != 2 or features.shape[1] != self.n_features:
            raise ValueError("Expected a matrix with four feature columns")
        if len(self.parameters) != self.n_parameters(self.n_features, self.hidden):
            raise ValueError("Wrong number of model parameters")
        m, h = self.n_features, self.hidden
        p = self.parameters
        w1 = p[:m * h].reshape(m, h)
        b1 = p[m * h : m * h + h]
        w2 = p[m * h + h : m * h + 2 * h]
        b2 = p[-1]
        hidden_values = np.tanh(features @ w1 + b1)
        logits = np.clip(hidden_values @ w2 + b2, -30.0, 30.0)
        # Spot-style long/flat only; no simulated borrowing or leverage.
        return 1.0 / (1.0 + np.exp(-logits))
