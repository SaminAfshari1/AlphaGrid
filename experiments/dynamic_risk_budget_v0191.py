from pathlib import Path
import json
import runpy

import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio

supervisor = runpy.run_path(
    "experiments/risk_supervisor_v0182.py"
)["simulate"]

LOOKBACK = 168
TARGET_VOL = 0.20
MAX_TARGET = 0.50
WARMUP_TARGET = 0.25


def fixed_budget(signals, cap):

    exposure = signals.sum(
        axis=1, keepdims=True
    )

    scale = np.minimum(
        1.0,
        cap / np.maximum(exposure, 1e-12)
    )

    return signals * scale


def volatility_budget(signals, returns):

    positions = np.zeros_like(signals)

    for t, weights in enumerate(signals):

        exposure = weights.sum()

        if exposure <= 1e-12:
            continue

        if t < LOOKBACK:

            scale = min(
                1.0,
                WARMUP_TARGET / exposure
            )

        else:

            # Strictly historical returns.
            history = returns[t-LOOKBACK:t]

            covariance = np.cov(
                history,
                rowvar=False
            )

            variance = max(
                float(
                    weights @ covariance @ weights
                ),
                0.0
            )

            volatility = np.sqrt(
                variance * 8760
            )

            scale = min(
                1.0,
                MAX_TARGET / exposure,
                TARGET_VOL / max(volatility, 1e-12)
            )

        positions[t] = weights * scale

    assert np.isfinite(positions).all()
    assert (positions >= 0).all()

    assert (
        positions.sum(axis=1)
        <= MAX_TARGET + 1e-9
    ).all()

    return positions


def verify():

    rng = np.random.default_rng(42)

    signals = np.full((300, 3), 1/3)

    returns = rng.normal(
        0, 0.01, size=(300, 3)
    )

    original = volatility_budget(
        signals, returns
    )

    changed = returns.copy()
    changed[200:] *= 10

    modified = volatility_budget(
        signals, changed
    )

    np.testing.assert_allclose(
        original[:201],
        modified[:201]
    )

    print("PASS: Future-return independence")
    print("PASS: Target exposure constraints")


verify()

datasets = {
    "bear_market":
        "reports/crypto10_v180_bear_market_run2",

    "development":
        "reports/crypto10_v176_specialised_validation"
}

rows = []

for dataset, directory in datasets.items():

    root = Path(directory) / "decision_traces"

    manifest = json.loads(
        (root / "manifest.json").read_text()
    )

    for entry in manifest:

        if entry["model"] != "torch_mlp":
            continue

        with np.load(
            root / entry["file"],
            allow_pickle=False
        ) as d:

            signals = d["target_allocations"]
            returns = d["next_returns"]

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

        equal = np.full_like(
            signals,
            1 / signals.shape[1]
        )

        candidates = {
            "mlp_original":
                (signals, False),

            "mlp_supervised":
                (signals, True),

            "mlp_fixed_budget":
                (fixed_budget(signals, MAX_TARGET), True),

            "mlp_dynamic_budget":
                (volatility_budget(signals, returns), True),

            "equal_original":
                (equal, False),

            "equal_fixed_budget":
                (fixed_budget(equal, MAX_TARGET), True),

            "equal_dynamic_budget":
                (volatility_budget(equal, returns), True)
        }

        for name, (positions, protected) in candidates.items():

            if protected:

                result, events = supervisor(
                    positions,
                    returns,
                    **settings
                )

            else:

                result = backtest_portfolio(
                    positions,
                    returns,
                    **settings
                )

            rows.append({
                "dataset": dataset,
                "fold": entry["fold"],
                "model": name,
                "hours": len(returns),
                "return_pct":
                    100 * result.total_return,
                "drawdown_pct":
                    100 * result.max_drawdown,
                "target_pct":
                    100 * positions.sum(axis=1).mean(),
                "invested_pct":
                    100 * result.exposures.sum(axis=1).mean(),
                "turnover":
                    result.turnover
            })

df = pd.DataFrame(rows)

summary = []

for (dataset, model), g in df.groupby(
    ["dataset", "model"]
):

    compounded = (
        np.prod(1 + g.return_pct / 100) - 1
    )

    monthly = (
        (1 + compounded)
        ** (720 / g.hours.sum()) - 1
    )

    summary.append({
        "dataset": dataset,
        "model": model,
        "compounded_pct":
            100 * compounded,
        "monthly_pct":
            100 * monthly,
        "worst_fold_drawdown":
            g.drawdown_pct.max(),
        "target_pct":
            g.target_pct.mean(),
        "invested_pct":
            g.invested_pct.mean(),
        "turnover":
            g.turnover.sum(),
        "positive_folds":
            int((g.return_pct > 0).sum())
    })

summary = pd.DataFrame(summary)

for dataset in datasets:

    print(f"\n=== {dataset.upper()} ===")

    print(
        summary[summary.dataset == dataset]
        .sort_values("compounded_pct", ascending=False)
        .round(3)
        .to_string(index=False)
    )

out = Path("reports/crypto10_v191_risk_budget")
out.mkdir(parents=True, exist_ok=True)

df.to_csv(out / "fold_results.csv", index=False)
summary.to_csv(out / "summary.csv", index=False)

print("\nSaved:", out)
