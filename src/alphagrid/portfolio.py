"""Aligned multi-asset data, chronological features and conservative research backtest.

All signals at observation t are *delayed by one full bar*: they are not
executable until the next observed close, and then earn returns in the
following bar. No broker connections, borrowing, shorts or live orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd



@dataclass(frozen=True)
class MultiAssetData:
    timestamp: np.ndarray
    features: np.ndarray  # shape: (samples, assets, features), strictly historical
    next_returns: np.ndarray  # (samples, assets), close t -> close t+1
    assets: tuple[str, ...]
    frequency: str

    def window(self, start: int, stop: int) -> "MultiAssetData":
        return MultiAssetData(self.timestamp[start:stop], self.features[start:stop],
                              self.next_returns[start:stop], self.assets, self.frequency)


def align_assets(paths: dict[str, Path], *, frequency: str = "hourly") -> pd.DataFrame:
    """Strict timestamp intersection; NEVER forward-fill prices or mix calendars.

    Input CSVs have timestamp,close. For stocks/ETFs, ``close`` MUST be
    suitably corporate-action-adjusted by the source. CSV timestamps are UTC.
    """
    if not 2 <= len(paths) <= 30:
        raise ValueError("Supply between 2 and 30 named asset CSV files")
    if frequency not in {"hourly", "daily"}:
        raise ValueError("frequency must be hourly or daily")
    combined = None
    for symbol, path in paths.items():
        if not symbol or not symbol.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Asset names must use letters, numbers, dashes or underscores")
        raw = pd.read_csv(path)
        if not {"timestamp", "close"}.issubset(raw):
            raise ValueError(f"{symbol} CSV must contain timestamp and close")
        prices = raw.loc[:, ["timestamp", "close"]].copy()
        prices["timestamp"] = pd.to_datetime(prices["timestamp"], utc=True, errors="raise")
        prices["close"] = pd.to_numeric(prices["close"], errors="raise")
        if prices["timestamp"].duplicated().any() or not prices["timestamp"].is_monotonic_increasing:
            raise ValueError(f"{symbol} has duplicate or unsorted timestamps")
        p = prices["close"].to_numpy(dtype=float)
        if len(p) < 100 or not np.isfinite(p).all() or (p <= 0).any():
            raise ValueError(f"{symbol} has insufficient, non-finite or non-positive prices")
        if frequency == "hourly":
            gaps = prices["timestamp"].diff().dropna().dt.total_seconds()
            if not gaps.eq(3600).all():
                raise ValueError(f"{symbol} is not continuous hourly data")
        else:
            if not prices["timestamp"].dt.normalize().eq(prices["timestamp"]).all():
                raise ValueError(f"{symbol}: daily data must use UTC midnight labels")
            gaps = prices["timestamp"].diff().dropna().dt.total_seconds() / 86400
            if not gaps.ge(1).all() or gaps.gt(7).any():
                raise ValueError(f"{symbol}: daily dates contain a gap over seven days")
        col = prices.rename(columns={"close": symbol})

        from .advanced_features import FIELDS

        available = [
            name for name in FIELDS
            if name in raw.columns
        ]

        if available:

            if len(available) != len(FIELDS):
                raise ValueError(
                    f"{symbol}: incomplete OHLCV fields"
                )

            for name in FIELDS:

                values = pd.to_numeric(
                    raw[name], errors="raise"
                ).to_numpy(dtype=float)

                if not np.isfinite(values).all():
                    raise ValueError(
                        f"{symbol}: invalid {name}"
                    )

                if (values < 0).any():
                    raise ValueError(
                        f"{symbol}: negative {name}"
                    )

                col[f"{symbol}__{name}"] = values
        combined = col if combined is None else combined.merge(col, on="timestamp", how="inner", validate="one_to_one")
    if combined is None or len(combined) < 120:
        raise ValueError("Insufficient common timestamps; use a common exchange calendar")
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    intervals = combined["timestamp"].diff().dropna().dt.total_seconds()
    if frequency == "hourly" and not intervals.eq(3600).all():
        raise ValueError("Aligned hourly assets have gaps: refuse to silently interpolate")
    if frequency == "daily" and (intervals / 86400).gt(7).any():
        raise ValueError("Aligned daily assets have gaps over seven days")
    return combined


def make_multi_dataset(prices: pd.DataFrame, *, frequency: str = "hourly", feature_set: str = "basic") -> MultiAssetData:
    """Compute backward-looking returns and volatility, never future labels as features.

    "basic" preserves the original four signals. "extended" adds trailing
    24/72-bar returns, 48-bar volatility, 24-bar price deviation and 24-bar
    relative strength (asset return minus the cross-asset mean at that time).
    All inputs depend exclusively on information through close[t].
    """
    if feature_set not in ("basic", "extended", "advanced"):
        raise ValueError("Invalid feature set")
    assets = tuple(
        col for col in prices
        if col != "timestamp" and "__" not in col
    )
    if len(assets) < 2:
        raise ValueError("Multi-asset dataset requires at least two asset columns")
    close = prices[list(assets)].to_numpy(dtype=float)
    lookback = 12 if feature_set == "basic" else 72
    if len(close) < max(120, lookback + 31) or not np.isfinite(close).all() or np.any(close <= 0):
        raise ValueError("Invalid multi-asset price data")
    idx = np.arange(lookback, len(close) - 1)
    def trailing_return(k: int) -> np.ndarray:
        return close[idx] / close[idx-k] - 1
    one, three, twelve = (trailing_return(k) for k in (1, 3, 12))
    log_ret = np.diff(np.log(close), axis=0)
    vol12 = np.stack([log_ret[t - 12:t].std(axis=0) for t in idx])
    features = [one, three, twelve, vol12]
    if feature_set in ("extended", "advanced"):
        r24 = trailing_return(24)
        r72 = trailing_return(72)
        vol48 = np.stack([log_ret[t-48:t].std(axis=0) for t in idx])
        avg24 = np.stack([close[t-23:t+1].mean(axis=0) for t in idx])
        deviation24 = close[idx] / avg24 - 1
        rel_strength = r24 - r24.mean(axis=1, keepdims=True)
        features.extend([r24, r72, vol48, deviation24, rel_strength])
    x = np.stack(features, axis=2) * 100.0
    if feature_set == "advanced":

        from .advanced_features import (
            FIELDS, build_extra_features
        )

        if frequency != "hourly":
            raise ValueError(
                "Advanced features require hourly OHLCV"
            )

        required = [
            f"{asset}__{field}"
            for asset in assets
            for field in FIELDS
        ]

        if not set(required).issubset(prices.columns):
            raise ValueError(
                "Advanced features require full OHLCV data"
            )

        extra = build_extra_features(
            prices, assets, idx
        )

        x = np.concatenate(
            [x, extra], axis=2
        )

        assert x.shape[2] == 40

    future = close[idx+1] / close[idx] - 1
    return MultiAssetData(prices["timestamp"].to_numpy()[idx], x, future, assets, frequency)


def synthetic_multi_prices(*, seed: int = 42, periods: int = 1800, frequency: str = "hourly") -> pd.DataFrame:
    """Correlated toy markets for offline tests; never evidence of trading alpha."""
    if periods < 120 or frequency not in {"hourly", "daily"}:
        raise ValueError("Require >=120 observations and hourly/daily frequency")
    rng = np.random.default_rng(seed)
    common = rng.normal(size=periods)
    regimes = np.where((np.arange(periods) // 150) % 2 == 0, 0.00015, -0.00008)
    columns = {}
    for i, symbol in enumerate(("SYN_BTC", "SYN_ETH", "SYN_ETF")):
        idio = rng.normal(size=periods)
        r = regimes * (1+i*0.25) + 0.006 * common + 0.0035 * idio
        columns[symbol] = 100 * np.exp(np.cumsum(r))
    freq = "h" if frequency == "hourly" else "D"
    return pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=periods, freq=freq, tz="UTC"), **columns})


@dataclass(frozen=True)
class PortfolioResult:
    equity: np.ndarray
    net_returns: np.ndarray
    exposures: np.ndarray
    turnover: float
    cost_fraction_sum: float
    max_drawdown: float
    sharpe: float
    trades: int
    periods_per_year: int
    gross_returns: np.ndarray
    turnover_by_bar: np.ndarray
    costs_by_bar: np.ndarray

    @property
    def total_return(self) -> float:
        return float(self.equity[-1] - 1)

    def metrics(self) -> dict:
        return {"total_return": round(self.total_return, 8),
                "sharpe": round(self.sharpe, 6),
                "max_drawdown": round(self.max_drawdown, 8),
                "turnover": round(self.turnover, 6),
                "transaction_cost_fraction_sum": round(self.cost_fraction_sum, 8),
                "rebalancing_events": self.trades,
                "average_turnover_per_bar": round(self.turnover / max(len(self.net_returns), 1), 8),
                "observations": len(self.net_returns)}


def backtest_portfolio(signals: np.ndarray, next_returns: np.ndarray, *,
                       fee_bps: float = 10, slippage_bps: float = 5,
                       spread_bps: float = 0, threshold: float = 0, max_exposure: float = 1,
                       frequency: str = "hourly", rebalance_every: int = 1) -> PortfolioResult:
    """Long-only portfolio evaluated with a one-complete-bar execution lag.

    signals[t] sees close[t]. It is implemented for the *following* bar's
    next_returns[t+1], i.e. enter at next close and hold through the next
    close. No signal sees the return on which its trade is evaluated.

    Costs scale with absolute traded risky-weight turnover. Rebalancing
    uses previous weights after their natural price drift. Slippage is a
    fixed scenario assumption, not an empirical order-book fill model.
    """
    sig = np.asarray(signals, dtype=float)
    ret = np.asarray(next_returns, dtype=float)
    if sig.ndim != 2 or sig.shape != ret.shape or not sig.size or sig.shape[0] < 2:
        raise ValueError("signals/returns need matching (>=2 periods, assets) matrices")
    if (not np.isfinite(sig).all() or not np.isfinite(ret).all()
            or np.any(sig < -1e-12) or np.any(ret <= -1)
            or np.any(sig.sum(axis=1) > 1+1e-9)):
        raise ValueError("Non-finite, short, leveraged or <=-100% return data")
    if (not np.isfinite([fee_bps, slippage_bps, spread_bps, threshold, max_exposure]).all()
            or min(fee_bps, slippage_bps, spread_bps, threshold) < 0
            or not (0 < max_exposure <= 1) or threshold > 1):
        raise ValueError("Invalid execution settings")
    if frequency not in {"hourly", "daily"}:
        raise ValueError("frequency must be hourly or daily")
    if isinstance(rebalance_every, bool) or not isinstance(rebalance_every, (int, np.integer)) or rebalance_every < 1:
        raise ValueError("rebalance_every must be a positive integer")
    n, a = sig.shape
    executed = np.zeros((n, a))
    net = np.empty(n)
    gross_history = np.empty(n)
    turnover_history = np.empty(n)
    cost_history = np.empty(n)
    prev_closing_weight = np.zeros(a)
    total_turnover, cost_sum, events = 0.0, 0.0, 0
    cost_rate = (fee_bps + slippage_bps + spread_bps) / 10000
    for t in range(n):
        # At t=1 the earliest eligible decision is signal[0]. Subsequent
        # decision executions are spaced by rebalance_every complete bars.
        eligible = t > 0 and (t - 1) % rebalance_every == 0
        requested = sig[t-1] * max_exposure if eligible else prev_closing_weight.copy()
        actual = np.where(np.abs(requested - prev_closing_weight) >= threshold,
                          requested, prev_closing_weight) if threshold else requested
        # Partial threshold-based rebalance can otherwise retain too much
        # of one asset while buying another. Enforce the no-leverage rule.
        if actual.sum() > 1:
            actual = actual / actual.sum()
        # Remove tiny numerical negatives.
        actual = np.maximum(actual, 0.0)

        if actual.sum() > 1:
            actual /= actual.sum()

        # Solve for the post-cost portfolio value.
        # q = remaining wealth / pre-trade wealth.
        # Trades are measured against pre-trade wealth.
        q = 1.0

        for _ in range(100):
            turnover = float(
                np.abs(
                    q * actual - prev_closing_weight
                ).sum()
            )

            new_q = 1.0 - cost_rate * turnover

            if new_q <= 0:
                raise ValueError(
                    "Trading costs exhaust portfolio"
                )

            if abs(new_q - q) < 1e-13:
                q = new_q
                break

            q = new_q
        else:
            raise ValueError(
                "Transaction-cost solver did not converge"
            )

        turnover = float(
            np.abs(
                q * actual - prev_closing_weight
            ).sum()
        )

        cost = 1.0 - q

        gross = float(actual @ ret[t])

        wealth_factor = q * (1.0 + gross)

        if wealth_factor <= 0:
            raise ValueError(
                "Non-positive portfolio value"
            )

        net[t] = wealth_factor - 1.0

        gross_history[t] = gross
        turnover_history[t] = turnover
        cost_history[t] = cost

        executed[t] = actual

        total_turnover += turnover
        cost_sum += cost

        events += int(turnover > 1e-10)

        # Post-cost holdings and cash evolve together.
        prev_closing_weight = (
            actual * (1.0 + ret[t])
            / (1.0 + gross)
        )
    equity = np.r_[1.0, np.cumprod(1 + net)]
    peak = np.maximum.accumulate(equity)
    standard_deviation = float(net.std())
    per_year = 8760 if frequency == "hourly" else 252
    sharpe = float(net.mean() / standard_deviation * np.sqrt(per_year)) if standard_deviation > 1e-12 else 0.0
    return PortfolioResult(equity, net, executed, total_turnover, cost_sum,
                           float(np.max(1 - equity / peak)), sharpe, events, per_year,
                           gross_history, turnover_history, cost_history)
