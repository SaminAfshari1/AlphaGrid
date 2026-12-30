from pathlib import Path
import runpy
import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio

old = runpy.run_path(
    "experiments/risk_supervisor_v0182.py"
)["simulate"]

new = runpy.run_path(
    "experiments/risk_supervisor_v0184.py"
)["simulate"]

confirmed_controller = runpy.run_path(
    "experiments/risk_supervisor_v0186.py"
)["simulate"]

N = 240
A = 3

settings = dict(
    fee_bps=10,
    spread_bps=2,
    slippage_bps=5,
    threshold=0,
    max_exposure=1.0,
    frequency="hourly",
    rebalance_every=168
)

def scenario(name):
    signals = np.full((N, A), 0.20)
    returns = np.zeros((N, A))

    if name == "rapid_recovery":
        returns[24] = -0.12
        returns[30:55] = 0.015

    elif name == "prolonged_decline":
        returns[24] = -0.12
        returns[30:90] = -0.005

    elif name == "false_recovery":
        returns[24] = -0.12
        returns[30:45] = 0.015
        returns[46] = -0.15
        returns[47:80] = -0.003

    elif name == "gradual_recovery":
        returns[24] = -0.12
        returns[35:150] = 0.002

    elif name == "bull_market":
        returns[:] = 0.001

    elif name == "sideways_market":
        rng = np.random.default_rng(42)
        returns[:] = rng.normal(
            0, 0.003, size=(N, A)
        )

    elif name == "signal_reversal":
        returns[24] = -0.12
        returns[30:55] = 0.015
        signals[30:] = 0

    return signals, returns


scenarios = [
    "rapid_recovery",
    "prolonged_decline",
    "false_recovery",
    "gradual_recovery",
    "bull_market",
    "sideways_market",
    "signal_reversal"
]

rows = []

for name in scenarios:

    signals, returns = scenario(name)

    original = backtest_portfolio(
        signals, returns, **settings
    )

    exit_only, old_events = old(
        signals, returns, **settings
    )

    reentry, new_events = new(
        signals, returns, **settings
    )

    if name == "rapid_recovery":

        np.testing.assert_allclose(
            [
                original.total_return,
                exit_only.total_return,
                reentry.total_return
            ],
            [0.16480, -0.03373, 0.09551],
            atol=0.0002,
            rtol=0
        )

    confirmed, confirmed_events = confirmed_controller(
        signals, returns, **settings
    )

    for model, result, events in [
        ("original", original, []),
        ("exit_only", exit_only, old_events),
        ("exit_reentry", reentry, new_events),
        ("confirmed_recovery", confirmed, confirmed_events)
    ]:

        rows.append({
            "scenario": name,
            "model": model,
            "return_pct": 100 * result.total_return,
            "drawdown_pct": 100 * result.max_drawdown,
            "exposure_pct": 100 * (
                result.exposures.sum(axis=1).mean()
            ),
            "exposure_bar45": 100 * (
                result.exposures[45].sum()
            ),
            "turnover": result.turnover,
            "interventions": len(events)
        })

df = pd.DataFrame(rows)

print("\n=== STRESS TEST RETURNS (%) ===")
print(
    df.pivot(
        index="scenario",
        columns="model",
        values="return_pct"
    ).round(2).to_string()
)

print("\n=== MAXIMUM DRAWDOWNS (%) ===")
print(
    df.pivot(
        index="scenario",
        columns="model",
        values="drawdown_pct"
    ).round(2).to_string()
)

print("\n=== DETAILED RESULTS ===")
print(df.round(3).to_string(index=False))

out = Path("reports/v0186_stress_tests")
out.mkdir(parents=True, exist_ok=True)

df.to_csv(out / "results.csv", index=False)

print("\nSaved:", out)
