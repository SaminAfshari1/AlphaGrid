from pathlib import Path
import json
import numpy as np
import pandas as pd

from alphagrid.portfolio import (
    PortfolioResult,
    backtest_portfolio,
)

ROOT = Path("reports/crypto10_v180_bear_market_run2")
OUT = Path("reports/crypto10_v184_reentry")

# Fixed experimental policy, not selected using test returns.
LOOKBACK = 24
STRESS_DECLINE = -0.08
STRESS_CAP = 0.10


def simulate(signals, returns, *, supervisor=True, **kwargs):
    """Original execution mechanics plus optional hourly risk checks."""
    sig = np.asarray(signals, dtype=float)
    ret = np.asarray(returns, dtype=float)

    if sig.ndim != 2 or sig.shape != ret.shape or len(sig) < 2:
        raise ValueError("Invalid signal and return shapes")

    n, a = sig.shape
    executed = np.zeros((n, a))
    net = np.empty(n)
    gross_history = np.empty(n)
    turnover_history = np.empty(n)
    cost_history = np.empty(n)
    risk_events = []

    prev = np.zeros(a)
    recovery_target = None
    total_turnover = 0.0
    total_costs = 0.0
    events = 0

    fee = kwargs["fee_bps"]
    spread = kwargs["spread_bps"]
    slippage = kwargs["slippage_bps"]
    threshold = kwargs["threshold"]
    max_exposure = kwargs["max_exposure"]
    frequency = kwargs["frequency"]
    cadence = kwargs["rebalance_every"]

    cost_rate = (fee + spread + slippage) / 10000

    for t in range(n):
        eligible = t > 0 and (t - 1) % cadence == 0

        requested = (
            sig[t - 1] * max_exposure
            if eligible else prev.copy()
        )

        if threshold:
            actual = np.where(
                np.abs(requested - prev) >= threshold,
                requested,
                prev,
            )
        else:
            actual = requested.copy()

        if actual.sum() > 1:
            actual /= actual.sum()

        actual = np.maximum(actual, 0.0)

        if actual.sum() > 1:
            actual /= actual.sum()

        # Only historical returns are visible.
        # The current bar's return ret[t] is never used.
        stress = False
        market_change = np.nan

        if supervisor and t >= LOOKBACK:
            past = ret[t - LOOKBACK:t]
            equal_market = past.mean(axis=1)
            market_change = float(
                np.prod(1 + equal_market) - 1
            )
            stress = market_change <= STRESS_DECLINE

        # A regular specialist decision replaces any stale
        # emergency recovery target.
        if supervisor and eligible:
            recovery_target = None

        if stress and actual.sum() > STRESS_CAP:
            before = float(actual.sum())

            # Preserve the allocation that was approved before
            # emergency risk reduction.
            if recovery_target is None:
                recovery_target = actual.copy()

            actual *= STRESS_CAP / before

            risk_events.append({
                "bar": t,
                "market_24h_return": market_change,
                "exposure_before": before,
                "exposure_after": float(actual.sum()),
                "normal_rebalance": eligible,
            })

        elif (
            supervisor
            and not stress
            and recovery_target is not None
            and not eligible
        ):
            # Restore at most five percentage points of
            # total portfolio exposure per complete bar.
            missing = np.maximum(
                recovery_target - actual, 0.0
            )
            missing_total = float(missing.sum())

            if missing_total > 1e-10:
                step = min(
                    0.05,
                    missing_total,
                    max(0.0, 1.0 - actual.sum()),
                )

                if step > 0:
                    actual += missing * (step / missing_total)

            if np.all(
                actual >= recovery_target - 1e-8
            ):
                recovery_target = None

        # Match the original transaction-cost solver.
        q = 1.0

        for _ in range(100):
            turnover = float(
                np.abs(q * actual - prev).sum()
            )

            new_q = 1.0 - cost_rate * turnover

            if new_q <= 0:
                raise ValueError(
                    "Transaction costs exhaust portfolio"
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
            np.abs(q * actual - prev).sum()
        )

        cost = 1.0 - q
        gross = float(actual @ ret[t])
        wealth_factor = q * (1.0 + gross)

        if wealth_factor <= 0:
            raise ValueError("Non-positive portfolio value")

        net[t] = wealth_factor - 1.0
        gross_history[t] = gross
        turnover_history[t] = turnover
        cost_history[t] = cost
        executed[t] = actual

        total_turnover += turnover
        total_costs += cost
        events += int(turnover > 1e-10)

        prev = (
            actual * (1.0 + ret[t])
            / (1.0 + gross)
        )

    equity = np.r_[1.0, np.cumprod(1 + net)]
    peak = np.maximum.accumulate(equity)

    std = float(net.std())
    per_year = 8760 if frequency == "hourly" else 252

    sharpe = (
        float(net.mean() / std * np.sqrt(per_year))
        if std > 1e-12 else 0.0
    )

    result = PortfolioResult(
        equity,
        net,
        executed,
        total_turnover,
        total_costs,
        float(np.max(1 - equity / peak)),
        sharpe,
        events,
        per_year,
        gross_history,
        turnover_history,
        cost_history,
    )

    return result, risk_events


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    trace_dir = ROOT / "decision_traces"
    manifest = json.loads(
        (trace_dir / "manifest.json").read_text()
    )

    rows = []
    all_baseline = []
    all_supervised = []

    for entry in manifest:
        if entry["model"] != "adaptive_specialised":
            continue

        with np.load(
            trace_dir / entry["file"],
            allow_pickle=False
        ) as data:
            signals = data["target_allocations"]
            returns = data["next_returns"]

        kwargs = {
            "fee_bps": entry["fee_bps"],
            "spread_bps": entry["spread_bps"],
            "slippage_bps": entry["slippage_bps"],
            "threshold": entry["threshold"],
            "max_exposure": entry["max_exposure"],
            "frequency": entry["frequency"],
            "rebalance_every": entry["rebalance_every"],
        }

        original = backtest_portfolio(
            signals, returns, **kwargs
        )

        baseline, _ = simulate(
            signals, returns,
            supervisor=False, **kwargs
        )

        # Verify that disabling the new component
        # reproduces the original simulator exactly.
        np.testing.assert_allclose(
            baseline.net_returns,
            original.net_returns,
            rtol=1e-10,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            baseline.exposures,
            original.exposures,
            rtol=1e-10,
            atol=1e-12,
        )

        improved, risk_events = simulate(
            signals, returns,
            supervisor=True, **kwargs
        )

        # Causality check: changing only the final
        # return cannot change any earlier allocations.
        changed = returns.copy()
        changed[-1] = np.maximum(
            -0.99, changed[-1] + 0.01
        )

        future_check, _ = simulate(
            signals, changed,
            supervisor=True, **kwargs
        )

        np.testing.assert_allclose(
            improved.exposures,
            future_check.exposures,
            rtol=1e-10,
            atol=1e-12,
        )

        fold = entry["fold"]

        for label, result in (
            ("Original", original),
            ("Risk supervisor", improved),
        ):
            rows.append({
                "fold": fold,
                "model": label,
                "return_pct": 100 * (
                    result.equity[-1] - 1
                ),
                "drawdown_pct": 100 * result.max_drawdown,
                "turnover": result.turnover,
                "events": int((result.turnover_by_bar > 1e-10).sum()),
                "risk_interventions": (
                    len(risk_events)
                    if label == "Risk supervisor"
                    else 0
                ),
            })

        all_baseline.extend(original.net_returns)
        all_supervised.extend(improved.net_returns)

        if risk_events:
            pd.DataFrame(risk_events).to_csv(
                OUT / f"fold{fold}_risk_events.csv",
                index=False,
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(
        OUT / "fold_comparison.csv",
        index=False,
    )

    print("\n=== FOLD COMPARISON ===")
    print(summary.round(3).to_string(index=False))

    print("\n=== COMPOUNDED HISTORICAL RETURNS ===")
    for name, values in (
        ("Original", all_baseline),
        ("Risk supervisor", all_supervised),
    ):
        compounded = np.prod(
            1 + np.asarray(values)
        ) - 1

        print(f"{name:18} {100*compounded:+.3f}%")

    print("\nVerification passed:")
    print("Disabled supervisor matches original engine.")
    print("No future return influences past allocations.")
    print("\nSaved:", OUT)


if __name__ == "__main__":
    main()
