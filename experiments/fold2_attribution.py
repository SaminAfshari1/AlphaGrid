from pathlib import Path
import json
import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio

root = Path("reports/crypto10_v180_bear_market_run2")
trace_dir = root / "decision_traces"

manifest = json.loads(
    (trace_dir / "manifest.json").read_text()
)

entry = next(
    e for e in manifest
    if e["fold"] == 2
    and e["model"] == "adaptive_specialised"
)

with np.load(
    trace_dir / entry["file"],
    allow_pickle=False
) as d:
    targets = d["target_allocations"]
    returns = d["next_returns"]
    timestamps = pd.to_datetime(
        d["timestamps_utc"], utc=True
    )

result = backtest_portfolio(
    targets,
    returns,
    fee_bps=entry["fee_bps"],
    spread_bps=entry["spread_bps"],
    slippage_bps=entry["slippage_bps"],
    threshold=entry["threshold"],
    rebalance_every=entry["rebalance_every"],
    frequency=entry["frequency"],
    max_exposure=entry["max_exposure"],
)

assets = [
    "BTC", "ETH", "SOL", "BNB", "XRP",
    "ADA", "LINK", "AVAX", "DOT", "DOGE"
]

assert returns.shape[1] == len(assets)
assert result.exposures.shape == returns.shape
assert len(timestamps) == len(returns)

# Gross contribution is calculated from executed,
# post-trade portfolio weights.
contribution = result.exposures * returns

bar = pd.DataFrame({
    "timestamp": timestamps,
    "net_return": result.net_returns,
    "gross_return": result.gross_returns,
    "exposure": result.exposures.sum(axis=1),
    "turnover": result.turnover_by_bar,
    "cost": result.costs_by_bar,
    "equity": result.equity[1:],
})

for j, asset in enumerate(assets):
    bar[f"{asset}_contribution"] = contribution[:, j]
    bar[f"{asset}_weight"] = result.exposures[:, j]

# Validate attribution against the simulator.
np.testing.assert_allclose(
    contribution.sum(axis=1),
    result.gross_returns,
    atol=1e-10,
)

bar["week"] = (
    bar["timestamp"]
    .dt.to_period("W")
    .astype(str)
)

weekly = []

for week, g in bar.groupby("week", sort=True):
    weekly.append({
        "week": week,
        "net_return_pct": 100 * (
            np.prod(1 + g["net_return"]) - 1
        ),
        "average_exposure_pct": 100 * g["exposure"].mean(),
        "maximum_exposure_pct": 100 * g["exposure"].max(),
        "turnover": g["turnover"].sum(),
    })

weekly = pd.DataFrame(weekly)

asset_summary = pd.DataFrame({
    "asset": assets,
    "gross_contribution_pp": [
        100 * bar[f"{a}_contribution"].sum()
        for a in assets
    ],
    "average_weight_pct": [
        100 * bar[f"{a}_weight"].mean()
        for a in assets
    ],
}).sort_values("gross_contribution_pp")

worst_hours = bar.nsmallest(
    15, "net_return"
)[[
    "timestamp",
    "net_return",
    "exposure",
    "turnover",
    "cost",
]].copy()

worst_hours["net_return"] *= 100
worst_hours["exposure"] *= 100

print("\n=== WORST WEEKS ===")
print(
    weekly.sort_values("net_return_pct")
    .round(3).head(12).to_string(index=False)
)

print("\n=== ASSET ATTRIBUTION ===")
print(asset_summary.round(3).to_string(index=False))

print("\n=== WORST HOURS ===")
print(worst_hours.round(3).to_string(index=False))

print("\n=== EXPOSURE DISTRIBUTION ===")
print(
    bar["exposure"]
    .mul(100)
    .describe(percentiles=[.5, .75, .9, .95, .99])
    .round(3)
)

out = Path("reports/crypto10_v181_failure_audit")
out.mkdir(parents=True, exist_ok=True)

bar.to_csv(out / "fold2_hourly.csv", index=False)
weekly.to_csv(out / "fold2_weekly.csv", index=False)
asset_summary.to_csv(
    out / "fold2_asset_attribution.csv", index=False
)

print("\nSaved detailed attribution in:", out)
