from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio

root = Path(
    "reports/crypto10_v14_multi_agent/traces"
)

files = sorted(root.glob("fold_*.npz"))

assert len(files) == 6, (
    f"Expected six folds, found {len(files)}"
)

thresholds = [0.005, 0.01, 0.02, 0.05, 0.10]
cadences = [4, 12, 24, 168]
costs = [0, 10, 17, 30]

rows = []

for file in files:

    with np.load(file, allow_pickle=False) as d:

        targets = d["targets"]
        returns = d["returns"]

        for threshold, cadence, cost in product(
            thresholds, cadences, costs
        ):

            result = backtest_portfolio(
                targets,
                returns,
                fee_bps=cost,
                spread_bps=0,
                slippage_bps=0,
                threshold=threshold,
                rebalance_every=cadence,
                frequency="hourly"
            )

            rows.append({
                "fold": file.stem,
                "threshold": threshold,
                "cadence": cadence,
                "cost_bps": cost,
                "hours": len(returns),
                "return_pct":
                    100 * result.total_return,
                "drawdown_pct":
                    100 * result.max_drawdown,
                "exposure_pct":
                    100 * result.exposures.sum(
                        axis=1
                    ).mean(),
                "turnover": result.turnover
            })

df = pd.DataFrame(rows)

summary = []

for keys, g in df.groupby(
    ["threshold", "cadence", "cost_bps"]
):

    threshold, cadence, cost = keys

    compounded = np.prod(
        1 + g.return_pct / 100
    ) - 1

    monthly = (
        (1 + compounded)
        ** (720 / g.hours.sum()) - 1
    )

    summary.append({
        "threshold": threshold,
        "cadence": cadence,
        "cost_bps": cost,
        "return_pct": 100 * compounded,
        "monthly_pct": 100 * monthly,
        "avg_drawdown":
            g.drawdown_pct.mean(),
        "worst_drawdown":
            g.drawdown_pct.max(),
        "exposure_pct":
            g.exposure_pct.mean(),
        "turnover": g.turnover.sum(),
        "positive_folds":
            int((g.return_pct > 0).sum())
    })

summary = pd.DataFrame(summary)

baseline = summary[
    summary.cost_bps == 17
].sort_values(
    "return_pct", ascending=False
)

print("\nEXECUTION COMPARISON AT 17 BPS")
print(baseline.round(3).to_string(index=False))

print("\nTRANSACTION COST SENSITIVITY")

table = summary.pivot(
    index=["threshold", "cadence"],
    columns="cost_bps",
    values="return_pct"
)

print(table.round(2).to_string())

out = Path("reports/crypto10_v15_execution")
out.mkdir(parents=True, exist_ok=True)

df.to_csv(out / "fold_results.csv", index=False)
summary.to_csv(out / "summary.csv", index=False)

print("\nSaved:", out)
