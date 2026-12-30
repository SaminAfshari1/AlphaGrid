from pathlib import Path
from hashlib import sha256
import json

from alphagrid.portfolio import (
    align_assets,
    make_multi_dataset
)

from alphagrid.multi_experiment import (
    MultiExperimentConfig
)

from alphagrid.final_holdout import (
    freeze_final_model
)

BASELINE = Path(
    "reports/crypto10_v176_specialised_validation"
)

OUTPUT = Path(
    "reports/crypto10_v200_frozen"
)


def file_hash(path):
    return sha256(
        Path(path).read_bytes()
    ).hexdigest()


baseline = json.loads(
    (BASELINE / "portfolio_summary.json").read_text()
)

configuration = baseline["configuration"].copy()

assert configuration["reserve_last_obs"] == 4320

configuration.update({
    "models": ("torch_mlp", "equal_weight", "cash"),
    "focus_model": "torch_mlp",
    "freeze_final": True
})

cfg = MultiExperimentConfig(**configuration)

cfg.validate()

asset_paths = {
    symbol: Path(
        f"data/ohlcv/{symbol.lower()}_2023_2025_h1.csv"
    )
    for symbol in baseline["assets"]
}

hashes = {
    symbol: file_hash(path)
    for symbol, path in asset_paths.items()
}

assert hashes == baseline["source_hashes"], (
    "Historical data differs from the original experiment"
)

prices = align_assets(
    asset_paths,
    frequency=cfg.frequency
)

data = make_multi_dataset(
    prices,
    frequency=cfg.frequency,
    feature_set=cfg.feature_set
)

OUTPUT.mkdir(parents=True, exist_ok=False)

source_files = sorted(
    Path("src/alphagrid").glob("*.py")
)

source_files.extend([
    Path("experiments/risk_supervisor_v0182.py"),
    Path("experiments/dynamic_risk_budget_v0191.py"),
    Path(__file__)
])

protocol = {
    "primary_candidate": "mlp_dynamic_budget",
    "comparators": [
        "mlp_original",
        "mlp_fixed_budget",
        "mlp_supervised",
        "equal_original",
        "equal_fixed_budget",
        "equal_dynamic_budget",
        "cash"
    ],
    "frequency": "hourly",
    "volatility_lookback": 168,
    "annualised_volatility_target": 0.20,
    "maximum_target_exposure": 0.50,
    "warmup_target_exposure": 0.25,
    "risk_controller": "v0182",
    "reserved_observations": 4320,
    "data_sha256": hashes,
    "code_sha256": {
        str(path): file_hash(path)
        for path in source_files
    },
    "selection_rule": (
        "Primary candidate chosen before holdout "
        "evaluation. Report all comparators. "
        "Do not retune using holdout outcomes."
    )
}

print("\n=== FREEZING RELEASE CANDIDATE ===")

plan = freeze_final_model(
    OUTPUT,
    cfg,
    data,
    hashes,
    prices,
    data_source=baseline["data_source"]
)

protocol["model_sha256"] = plan["model_sha256"]

(OUTPUT / "research_protocol.json").write_text(
    json.dumps(protocol, indent=2)
)

print("\n=== FROZEN CONFIGURATION ===")

for key in (
    "model",
    "train_observations",
    "validation_observations",
    "reserved_observations",
    "holdout_start_utc",
    "holdout_end_utc",
    "threshold_selected_on_validation",
    "rebalance_bars_selected_on_validation"
):
    print(f"{key}: {plan[key]}")

print("\nPASS: Original historical data hashes verified")
print("PASS: Final model frozen")
print("PASS: Research protocol recorded")
print("Holdout returns have NOT been evaluated.")
print("\nSaved:", OUTPUT)
