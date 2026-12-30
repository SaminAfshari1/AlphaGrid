"""Data input and deterministic offline benchmark generation."""

from pathlib import Path

import numpy as np
import pandas as pd


def synthetic_prices(seed: int = 42, periods: int = 2500) -> pd.DataFrame:
    """Generate *illustrative* hourly prices; not a proxy for real market evidence.

    Includes regime changes, cyclical drift and random shocks to exercise the
    research pipeline. The strategy has no direct access to the generating rule.
    """
    if periods < 100:
        raise ValueError("periods must be >= 100")
    rng = np.random.default_rng(seed)
    t = np.arange(periods, dtype=float)
    regime = np.where((t.astype(int) // 280) % 2 == 0, 0.00020, -0.00012)
    cyclic = 0.001 * np.sin(t / 35.0)
    shocks = rng.normal(0.0, 0.007, size=periods)
    log_returns = regime + cyclic + shocks
    close = 100.0 * np.exp(np.cumsum(log_returns))
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=periods, freq="h", tz="UTC"),
        "close": close,
    })


def load_prices(path: Path) -> pd.DataFrame:
    """Load a user-supplied hourly CSV (timestamp,close); never calls a broker."""
    frame = pd.read_csv(path)
    if not {"timestamp", "close"}.issubset(frame.columns):
        raise ValueError("CSV must have timestamp and close columns")
    frame = frame.loc[:, ["timestamp", "close"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame["close"] = pd.to_numeric(frame["close"], errors="raise")
    validate_prices(frame)
    return frame.reset_index(drop=True)


def validate_prices(frame: pd.DataFrame) -> None:
    if len(frame) < 100:
        raise ValueError("Need >=100 hourly observations")
    if frame[["timestamp", "close"]].isna().any().any():
        raise ValueError("Missing timestamps or prices")
    if not bool(frame["timestamp"].is_monotonic_increasing):
        raise ValueError("Timestamps must be ascending")
    if frame["timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamps")
    close = frame["close"].to_numpy(dtype=float)
    if not np.isfinite(close).all() or np.any(close <= 0):
        raise ValueError("Prices must be finite and positive")
    intervals = frame["timestamp"].diff().dropna()
    if not intervals.dt.total_seconds().eq(3600.0).all():
        raise ValueError("Only contiguous hourly candle closes are supported")
