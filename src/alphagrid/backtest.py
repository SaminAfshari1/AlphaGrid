"""Simple candle-close-to-next-close backtest, fees and portfolio metrics."""

from dataclasses import dataclass

import numpy as np

HOURS_PER_YEAR = 24 * 365


@dataclass
class BacktestResult:
    equity: np.ndarray
    net_returns: np.ndarray
    exposures: np.ndarray
    total_return: float
    annualized_sharpe: float
    max_drawdown: float
    turnover: float
    fee_paid_as_equity_fraction: float

    def metrics(self) -> dict[str, float]:
        return {
            "total_return": round(self.total_return, 6),
            "annualized_sharpe": round(self.annualized_sharpe, 6),
            "max_drawdown": round(self.max_drawdown, 6),
            "total_turnover": round(self.turnover, 6),
            "sum_of_fractional_fee_costs": round(self.fee_paid_as_equity_fraction, 6),
        }


def backtest(positions: np.ndarray, future_returns: np.ndarray, fee_bps: float = 10.0) -> BacktestResult:
    pos = np.asarray(positions, dtype=float)
    rets = np.asarray(future_returns, dtype=float)
    if len(pos) == 0 or pos.shape != rets.shape or pos.ndim != 1:
        raise ValueError("positions and next returns must be nonempty equal-length arrays")
    if not np.isfinite(pos).all() or np.any(pos < 0) or np.any(pos > 1):
        raise ValueError("Long-only positions must be finite and in [0,1]")
    if not np.isfinite(rets).all() or np.any(rets <= -1):
        raise ValueError("Returns must be finite and greater than -100%")
    if fee_bps < 0:
        raise ValueError("fee_bps must be nonnegative")
    turnover = np.abs(pos - np.concatenate(([0.0], pos[:-1])))
    fee = turnover * fee_bps / 10_000.0
    net = pos * rets - fee
    if np.any(1.0 + net <= 0):
        raise ValueError("Non-positive equity occurred")
    equity = np.concatenate(([1.0], np.cumprod(1.0 + net)))
    peak = np.maximum.accumulate(equity)
    max_dd = float(np.max(1.0 - equity / peak))
    std = float(np.std(net))
    sharpe = float(np.mean(net) / std * np.sqrt(HOURS_PER_YEAR)) if std > 1e-12 else 0.0
    return BacktestResult(
        equity=equity,
        net_returns=net,
        exposures=pos,
        total_return=float(equity[-1] - 1.0),
        annualized_sharpe=sharpe,
        max_drawdown=max_dd,
        turnover=float(np.sum(turnover)),
        fee_paid_as_equity_fraction=float(np.sum(fee)),
    )
