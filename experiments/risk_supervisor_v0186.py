from pathlib import Path
import json
import runpy

import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio


def simulate(
    signals, returns, *,
    fee_bps=10,
    spread_bps=0,
    slippage_bps=5,
    threshold=0,
    max_exposure=1.0,
    frequency="hourly",
    rebalance_every=168,
    enabled=True
):

    sig = np.asarray(signals, dtype=float)
    ret = np.asarray(returns, dtype=float)

    assert sig.shape == ret.shape
    assert sig.ndim == 2
    assert np.isfinite(sig).all()
    assert np.isfinite(ret).all()
    assert (sig >= 0).all()
    assert (ret > -1).all()
    assert (sig.sum(axis=1) <= 1 + 1e-9).all()

    n, a = sig.shape

    instructions = np.zeros_like(sig)

    previous = np.zeros(a)
    market = ret.mean(axis=1)

    state = "normal"
    confirmation = 0
    events = []

    for t in range(1, n):

        latest = sig[t-1] * max_exposure

        eligible = (
            (t-1) % rebalance_every == 0
        )

        requested = (
            latest.copy()
            if eligible
            else previous.copy()
        )

        actual = np.where(
            np.abs(requested - previous) >= threshold,
            requested,
            previous
        )

        if actual.sum() > 1:
            actual /= actual.sum()

        if enabled and t >= 24:

            # Use completed returns only.
            trend24 = np.prod(
                1 + market[t-24:t]
            ) - 1

            trend6 = np.prod(
                1 + market[t-6:t]
            ) - 1

            if trend24 <= -0.08:

                if state != "protection":
                    events.append({
                        "bar": t,
                        "event": "emergency"
                    })

                state = "protection"
                confirmation = 0

            elif state == "protection":

                if trend24 > 0 and trend6 >= 0:
                    confirmation += 1
                else:
                    confirmation = 0

                if confirmation >= 12:
                    state = "recovery"

                    events.append({
                        "bar": t,
                        "event": "recovery_started"
                    })

            if state == "protection":

                # Never retain positions the latest
                # AI signal explicitly wants reduced.
                actual = np.minimum(actual, latest)

                exposure = actual.sum()

                if exposure > 0.10:
                    actual *= 0.10 / exposure

            elif state == "recovery":

                # Re-entry always uses fresh signals.
                actual = np.minimum(
                    previous, latest
                )

                missing = np.maximum(
                    latest - actual, 0
                )

                amount = min(
                    0.05,
                    missing.sum(),
                    max(0.0, 1 - actual.sum())
                )

                if missing.sum() > 1e-12:
                    actual += (
                        amount * missing / missing.sum()
                    )

                if np.allclose(
                    actual, latest, atol=1e-8
                ):
                    state = "normal"
                    confirmation = 0

                    events.append({
                        "bar": t,
                        "event": "recovery_completed"
                    })

        # Prepare execution instructions for the
        # existing one-bar-lag portfolio engine.
        if actual.sum() > 1:
            actual /= actual.sum()

        instructions[t-1] = actual

        gross = actual @ ret[t]

        previous = (
            actual * (1 + ret[t])
            / (1 + gross)
        )

    # Reuse AlphaGrid's existing transaction-cost
    # solver, equity accounting and risk metrics.
    result = backtest_portfolio(
        instructions,
        ret,
        fee_bps=fee_bps,
        spread_bps=spread_bps,
        slippage_bps=slippage_bps,
        threshold=0,
        max_exposure=1.0,
        frequency=frequency,
        rebalance_every=1
    )

    return result, events


def verify():

    rng = np.random.default_rng(42)

    signals = rng.uniform(
        0, 0.25, size=(300, 3)
    )

    returns = rng.normal(
        0, 0.005, size=(300, 3)
    )

    for cadence in (4, 24, 168):

        settings = dict(
            threshold=0.02,
            rebalance_every=cadence
        )

        original = backtest_portfolio(
            signals, returns, **settings
        )

        disabled, _ = simulate(
            signals, returns,
            enabled=False,
            **settings
        )

        np.testing.assert_allclose(
            original.equity,
            disabled.equity,
            atol=1e-10,
            rtol=1e-10
        )

    signals = np.full((240, 3), 0.20)
    returns = np.zeros_like(signals)

    returns[24] = -0.12
    returns[30:55] = 0.015

    original, _ = simulate(signals, returns)

    changed = returns.copy()
    changed[50:] = -0.01

    modified, _ = simulate(signals, changed)

    np.testing.assert_allclose(
        original.exposures[:51],
        modified.exposures[:51]
    )

    signals[30:] = 0

    reversal, _ = simulate(
        signals, returns
    )

    assert reversal.exposures[45].sum() < 1e-8

    print("PASS: Baseline execution parity")
    print("PASS: Future-return independence")
    print("PASS: Fresh-signal recovery")


def main():

    verify()

    old = runpy.run_path(
        "experiments/risk_supervisor_v0182.py"
    )["simulate"]

    rows = []

    datasets = {
        "bear_market":
            "reports/crypto10_v180_bear_market_run2",

        "development":
            "reports/crypto10_v176_specialised_validation"
    }

    for dataset, directory in datasets.items():

        root = Path(directory) / "decision_traces"

        manifest = json.loads(
            (root / "manifest.json").read_text()
        )

        for entry in manifest:

            if entry["model"] != "adaptive_specialised":
                continue

            with np.load(
                root / entry["file"],
                allow_pickle=False
            ) as data:

                signals = data["target_allocations"]
                returns = data["next_returns"]

            settings = {
                key: entry[key]
                for key in (
                    "fee_bps",
                    "spread_bps",
                    "slippage_bps",
                    "threshold",
                    "frequency",
                    "max_exposure",
                    "rebalance_every"
                )
            }

            baseline = backtest_portfolio(
                signals, returns, **settings
            )

            exit_only, _ = old(
                signals, returns, **settings
            )

            recovery, _ = simulate(
                signals, returns, **settings
            )

            for name, result in [
                ("original", baseline),
                ("exit_only", exit_only),
                ("confirmed_recovery", recovery)
            ]:

                rows.append({
                    "dataset": dataset,
                    "fold": entry["fold"],
                    "model": name,
                    "return_pct":
                        100 * result.total_return,
                    "drawdown_pct":
                        100 * result.max_drawdown,
                    "turnover": result.turnover,
                    "exposure_pct":
                        100 * result.exposures.sum(
                            axis=1
                        ).mean()
                })

    df = pd.DataFrame(rows)

    print("\n=== FOLD RESULTS ===")
    print(df.round(3).to_string(index=False))

    summary = []

    for (dataset, model), g in df.groupby(
        ["dataset", "model"]
    ):

        summary.append({
            "dataset": dataset,
            "model": model,
            "compounded_pct": 100 * (
                np.prod(1 + g.return_pct / 100) - 1
            ),
            "worst_fold_drawdown":
                g.drawdown_pct.max(),
            "exposure_pct":
                g.exposure_pct.mean(),
            "turnover":
                g.turnover.sum()
        })

    summary = pd.DataFrame(summary)

    print("\n=== AGGREGATE RESULTS ===")
    print(summary.round(3).to_string(index=False))

    out = Path("reports/crypto10_v186_recovery")
    out.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        out / "fold_results.csv", index=False
    )

    summary.to_csv(
        out / "summary.csv", index=False
    )

    print("\nSaved:", out)


if __name__ == "__main__":
    main()
