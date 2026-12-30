from pathlib import Path
import json
import runpy

import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio

supervisor = runpy.run_path(
    "experiments/risk_supervisor_v0182.py"
)["simulate"]

datasets = {
    "bear_market":
        "reports/crypto10_v180_bear_market_run2",

    "development":
        "reports/crypto10_v176_specialised_validation"
}

rows = []


def scale_targets(targets, multiplier):

    positions = targets * multiplier

    total = positions.sum(
        axis=1, keepdims=True
    )

    positions = positions / np.maximum(
        total, 1.0
    )

    assert np.isfinite(positions).all()
    assert (positions >= 0).all()
    assert (
        positions.sum(axis=1) <= 1 + 1e-9
    ).all()

    return positions


def record(dataset, fold, name, signals, result):

    target = signals.sum(axis=1)
    invested = result.exposures.sum(axis=1)
    active = target > 1e-8

    rows.append({
        "dataset": dataset,
        "fold": fold,
        "model": name,
        "hours": len(target),
        "return_pct":
            100 * result.total_return,
        "drawdown_pct":
            100 * result.max_drawdown,
        "target_pct":
            100 * target.mean(),
        "invested_pct":
            100 * invested.mean(),
        "active_signal_hours_pct":
            100 * active.mean(),
        "target_when_active_pct":
            100 * target[active].mean()
            if active.any() else 0,
        "turnover":
            result.turnover
    })


for dataset, directory in datasets.items():

    root = Path(directory) / "decision_traces"

    manifest = json.loads(
        (root / "manifest.json").read_text()
    )

    for entry in manifest:

        with np.load(
            root / entry["file"],
            allow_pickle=False
        ) as d:

            targets = d["target_allocations"]
            returns = d["next_returns"]

        settings = {
            k: entry[k]
            for k in (
                "fee_bps",
                "spread_bps",
                "slippage_bps",
                "threshold",
                "frequency",
                "max_exposure",
                "rebalance_every"
            )
        }

        model = entry["model"]
        fold = entry["fold"]

        original = backtest_portfolio(
            targets, returns, **settings
        )

        record(
            dataset, fold, model,
            targets, original
        )

        if model != "adaptive_specialised":
            continue

        for multiplier in (1, 2, 4):

            positions = scale_targets(
                targets, multiplier
            )

            result, events = supervisor(
                positions,
                returns,
                **settings
            )

            record(
                dataset,
                fold,
                f"specialist_risk_{multiplier}x",
                positions,
                result
            )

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
        "active_signal_hours_pct":
            g.active_signal_hours_pct.mean(),
        "target_when_active_pct":
            g.target_when_active_pct.mean(),
        "turnover":
            g.turnover.sum(),
        "positive_folds":
            int((g.return_pct > 0).sum())
    })

summary = pd.DataFrame(summary)

print("\n=== BEAR MARKET RESULTS ===")

print(
    summary[summary.dataset == "bear_market"]
    .sort_values("compounded_pct", ascending=False)
    .round(3)
    .to_string(index=False)
)

print("\n=== DEVELOPMENT RESULTS ===")

print(
    summary[summary.dataset == "development"]
    .sort_values("compounded_pct", ascending=False)
    .round(3)
    .to_string(index=False)
)

print("\n=== ORIGINAL SPECIALIST BY FOLD ===")

print(
    df[df.model == "adaptive_specialised"]
    .round(3)
    .to_string(index=False)
)

out = Path("reports/crypto10_v190_capital")

out.mkdir(parents=True, exist_ok=True)

df.to_csv(out / "fold_results.csv", index=False)
summary.to_csv(out / "summary.csv", index=False)

print("\nSaved:", out)
