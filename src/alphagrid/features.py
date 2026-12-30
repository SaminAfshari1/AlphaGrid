"""Leakage-aware features: each decision uses prices available at candle close t."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Dataset:
    timestamp: np.ndarray
    features: np.ndarray  # Computed from history ending at t.
    next_returns: np.ndarray  # Future t -> t+1, used only by evaluation.


def make_dataset(frame: pd.DataFrame) -> Dataset:
    prices = frame["close"].to_numpy(dtype=float)
    if len(prices) < 100:
        raise ValueError("Need >=100 observations")
    # t>=12 ensures enough past prices. t<=N-2 ensures a future target.
    indices = np.arange(12, len(prices) - 1)
    one_hour = prices[indices] / prices[indices - 1] - 1.0
    three_hour = prices[indices] / prices[indices - 3] - 1.0
    twelve_hour = prices[indices] / prices[indices - 12] - 1.0
    log_returns = np.diff(np.log(prices))
    trailing_vol = np.array([
        np.std(log_returns[t - 12 : t]) for t in indices
    ])
    # Fixed scaling, computed without fitting on validation/test observations.
    x = np.column_stack((one_hour, three_hour, twelve_hour, trailing_vol)) * 100.0
    future = prices[indices + 1] / prices[indices] - 1.0
    return Dataset(frame["timestamp"].to_numpy()[indices], x, future)


def chronological_split(ds: Dataset, train_fraction: float = 0.6, val_fraction: float = 0.2):
    if not (0 < train_fraction < 1 and 0 < val_fraction < 1 and train_fraction + val_fraction < 1):
        raise ValueError("Invalid fractions")
    n = len(ds.next_returns)
    a = int(n * train_fraction)
    b = a + int(n * val_fraction)
    if a < 10 or b - a < 10 or n - b < 10:
        raise ValueError("Not enough observations in each split")

    def take(start, end):
        return Dataset(ds.timestamp[start:end], ds.features[start:end], ds.next_returns[start:end])

    return take(0, a), take(a, b), take(b, n)
