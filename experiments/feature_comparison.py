from pathlib import Path
import json
import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio

sources = {
    "extended": Path(
        "reports/crypto10_v174_control/decision_traces"
    ),
    "advanced": Path(
        "reports/crypto10_v173_advanced/decision_traces"
    )
}

rows = []
reference = {}

for feature_set, root in sources.items():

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
            timestamps = d["timestamps_utc"]

        key = (
            entry["model"],
            entry["fold"]
        )

        if key in reference:

            old_time, old_returns = reference[key]

            np.testing.assert_array_equal(
                timestamps, old_time
            )

            np.testing.assert_array_equal(
                returns, old_returns
            )

        else:

            reference[key] = (
                timestamps.copy(),
                returns.copy()
            )

        result = backtest_portfolio(
            targets,
            returns,
            fee_bps=entry["fee_bps"],
            spread_bps=entry["spread_bps"],
            slippage_bps=entry["slippage_bps"],
            threshold=entry["threshold"],
            rebalance_every=entry["rebalance_every"],
            max_exposure=entry["max_exposure"],
            frequency=entry["frequency"]
        )

        rows.append({
            "feature_set": feature_set,
            "model": entry["model"],
            "fold": entry["fold"],
            "hours": len(returns),
            "return_pct": 100 * result.total_return,
            "drawdown_pct": 100 * result.max_drawdown,
            "exposure_pct": 100 * result.exposures.sum(
                axis=1
            ).mean(),
            "turnover": result.turnover,
            "sharpe": result.sharpe,
            "threshold": entry["threshold"],
            "cadence": entry["rebalance_every"]
        })

df = pd.DataFrame(rows)

summary = []

for (feature_set, model), g in df.groupby(
    ["feature_set", "model"]
):

    compounded = np.prod(
        1 + g.return_pct / 100
    ) - 1

    without_best = np.prod(
        1 + g.drop(
            g.return_pct.idxmax()
        ).return_pct / 100
    ) - 1

    months = g.hours.sum() / 720

    summary.append({
        "feature_set": feature_set,
        "model": model,
        "return_pct": 100 * compounded,
        "monthly_pct": 100 * (
            (1 + compounded)**(1 / months) - 1
        ),
        "avg_drawdown": g.drawdown_pct.mean(),
        "worst_drawdown": g.drawdown_pct.max(),
        "exposure_pct": g.exposure_pct.mean(),
        "turnover": g.turnover.sum(),
        "avg_sharpe": g.sharpe.mean(),
        "positive_folds": int(
            (g.return_pct > 0).sum()
        ),
        "without_best_pct": 100 * without_best
    })

summary = pd.DataFrame(summary).sort_values(
    "return_pct",
    ascending=False
)

print("\nFEATURE COMPARISON")
print(summary.round(3).to_string(index=False))

print("\nMLP FOLD COMPARISON")
print(
    df[df.model == "torch_mlp"]
    .round(3).to_string(index=False)
)

print("\nBOOSTED FOLD COMPARISON")
print(
    df[df.model == "boosted"]
    .round(3).to_string(index=False)
)

print("\nRETURN DIFFERENCE BY MODEL")

comparison = summary.pivot(
    index="model",
    columns="feature_set",
    values="return_pct"
)

comparison["improvement_pp"] = (
    comparison["advanced"]
    - comparison["extended"]
)

print(comparison.round(3).to_string())

out = Path(
    "reports/crypto10_v174_feature_comparison"
)

out.mkdir(parents=True, exist_ok=True)

df.to_csv(
    out / "fold_results.csv",
    index=False
)

summary.to_csv(
    out / "summary.csv",
    index=False
)

comparison.to_csv(
    out / "feature_comparison.csv"
)
