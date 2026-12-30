from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from alphagrid.portfolio import (
    align_assets,
    make_multi_dataset,
    backtest_portfolio
)

from alphagrid.final_holdout import (
    _load_frozen_model
)

ROOT = Path("reports/crypto10_v200_frozen")
OUT = Path("reports/crypto10_v201_final_holdout")

assert not OUT.exists(), (
    "Final evaluation directory already exists. "
    "Do not overwrite the original results."
)


def file_hash(path):
    return sha256(
        Path(path).read_bytes()
    ).hexdigest()


plan = json.loads(
    (ROOT / "final_holdout_plan.json").read_text()
)

protocol = json.loads(
    (ROOT / "research_protocol.json").read_text()
)

# Confirm that the frozen model and code are unchanged.

for path, expected in protocol["code_sha256"].items():

    assert file_hash(path) == expected, (
        f"Frozen source changed: {path}"
    )

assert plan["model_sha256"] == protocol["model_sha256"]

assert plan["source_sha256"] == protocol["data_sha256"]

assert plan["reserved_observations"] == 4320

asset_paths = {
    symbol: Path(
        f"data/ohlcv/{symbol.lower()}_2023_2025_h1.csv"
    )
    for symbol in plan["assets"]
}

for symbol, path in asset_paths.items():

    assert file_hash(path) == plan["source_sha256"][symbol]


# Load the exact previously tested allocation functions
# without rerunning the development experiment.

budget_path = Path(
    "experiments/dynamic_risk_budget_v0191.py"
)

source = budget_path.read_text()

prefix, separator, _ = source.partition(
    "\nverify()\n"
)

assert separator, "Expected experiment entry point not found"

namespace = {}

exec(
    compile(prefix, str(budget_path), "exec"),
    namespace
)

assert namespace["LOOKBACK"] == protocol["volatility_lookback"]
assert namespace["TARGET_VOL"] == protocol["annualised_volatility_target"]
assert namespace["MAX_TARGET"] == protocol["maximum_target_exposure"]
assert namespace["WARMUP_TARGET"] == protocol["warmup_target_exposure"]

fixed_budget = namespace["fixed_budget"]
dynamic_budget = namespace["volatility_budget"]
supervisor = namespace["supervisor"]

namespace["verify"]()

prices = align_assets(
    asset_paths,
    frequency=plan["frequency"]
)

data = make_multi_dataset(
    prices,
    frequency=plan["frequency"],
    feature_set=plan["feature_set"]
)

cut = plan["holdout_start_index"]

assert len(data.next_returns) == plan["total_feature_observations"]

assert len(data.next_returns) - cut == 4320

assert (
    pd.Timestamp(data.timestamp[cut]).isoformat()
    == plan["holdout_start_utc"]
)

assert (
    pd.Timestamp(data.timestamp[-1]).isoformat()
    == plan["holdout_end_utc"]
)

model = _load_frozen_model(
    ROOT / plan["model_artifact"],
    plan,
    len(data.assets),
    data.features.shape[-1]
)

holdout = data.window(
    cut,
    len(data.next_returns)
)

settings = {
    **plan["fees"],
    "threshold":
        plan["threshold_selected_on_validation"],
    "rebalance_every":
        plan["rebalance_bars_selected_on_validation"],
    "max_exposure":
        plan["max_exposure"],
    "frequency":
        plan["frequency"]
}

print("\nPASS: Frozen source hashes verified")
print("PASS: Frozen model and data verified")
print("PASS: Holdout chronology verified")

# Mark the start of the one-time evaluation.
OUT.mkdir(exist_ok=False)

print("\n=== FINAL RESERVED EVALUATION ===")

signals = model.positions(
    holdout.features
)

returns = holdout.next_returns

equal = np.full_like(
    signals,
    1 / signals.shape[1]
)

cap = protocol["maximum_target_exposure"]

candidates = {
    "mlp_dynamic_budget":
        (dynamic_budget(signals, returns), True),

    "mlp_original":
        (signals, False),

    "mlp_fixed_budget":
        (fixed_budget(signals, cap), True),

    "mlp_supervised":
        (signals, True),

    "equal_original":
        (equal, False),

    "equal_fixed_budget":
        (fixed_budget(equal, cap), True),

    "equal_dynamic_budget":
        (dynamic_budget(equal, returns), True),

    "cash":
        (np.zeros_like(signals), False)
}

declared = [
    protocol["primary_candidate"],
    *protocol["comparators"]
]

assert set(candidates) == set(declared)

rows = []
curves = {}

for name in declared:

    positions, protected = candidates[name]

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

    total = result.total_return

    rows.append({
        "model": name,
        "primary":
            name == protocol["primary_candidate"],
        "return_pct":
            100 * total,
        "monthly_pct":
            100 * (
                (1 + total)**(720 / len(returns)) - 1
            ),
        "drawdown_pct":
            100 * result.max_drawdown,
        "invested_pct":
            100 * result.exposures.sum(axis=1).mean(),
        "turnover":
            result.turnover,
        "trades":
            result.trades,
        "sharpe":
            result.sharpe,
        "final_value":
            1000 * (1 + total)
    })

    curves[name] = result.equity * 1000

df = pd.DataFrame(rows)

print(
    df.round(3).to_string(index=False)
)

df.to_csv(
    OUT / "summary.csv",
    index=False
)

pd.DataFrame(curves).to_csv(
    OUT / "equity.csv",
    index=False
)

metadata = {
    "start_utc": plan["holdout_start_utc"],
    "end_utc": plan["holdout_end_utc"],
    "observations": len(returns),
    "starting_capital": 1000,
    "plan_sha256":
        file_hash(ROOT / "final_holdout_plan.json"),
    "protocol_sha256":
        file_hash(ROOT / "research_protocol.json"),
    "primary_candidate":
        protocol["primary_candidate"],
    "results": rows,
    "warning": (
        "Historical simulation, not live trading. "
        "Do not retune against this period and "
        "continue calling it an untouched test."
    )
}

(OUT / "evaluation.json").write_text(
    json.dumps(metadata, indent=2)
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(12, 7))

for name, curve in curves.items():

    ax.plot(
        np.arange(len(curve)) / 24,
        curve,
        label=name,
        linewidth=(
            2.5 if name == protocol["primary_candidate"]
            else 1.2
        )
    )

ax.set_title("AlphaGrid — Frozen historical evaluation")

ax.set_xlabel("Test days")
ax.set_ylabel("Hypothetical portfolio value ($)")
ax.legend(fontsize=9)
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "final_holdout_equity.png",
    dpi=200
)

plt.close(fig)

print("\nSaved:", OUT)
print("FINAL HOLDOUT COMPLETE")
print("Do not use these results to retune the frozen model.")
