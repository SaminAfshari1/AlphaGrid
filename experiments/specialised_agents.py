from pathlib import Path
import json
import numpy as np
import pandas as pd

from alphagrid.portfolio import backtest_portfolio
from alphagrid.adaptive import regime_positions

sources = {
    "price": Path(
        "reports/crypto10_v174_control/decision_traces"
    ),
    "advanced": Path(
        "reports/crypto10_v173_advanced/decision_traces"
    )
}

groups = {
    "mixed_intelligence": (
        "advanced_mlp",
        "price_boosted",
        "advanced_cs",
        "regime",
        "cash"
    ),
    "defensive_intelligence": (
        "price_boosted",
        "advanced_cs",
        "cash"
    ),
    "neural_intelligence": (
        "advanced_mlp",
        "advanced_cs",
        "cash"
    ),
    "attention_specialist": (
        "advanced_cs",
        "regime",
        "cash"
    ),
    "full_intelligence": (
        "price_mlp",
        "price_boosted",
        "price_cs",
        "advanced_mlp",
        "advanced_boosted",
        "advanced_cs",
        "regime",
        "cash"
    )
}

manifests = {
    name: json.loads(
        (root / "manifest.json").read_text()
    )
    for name, root in sources.items()
}

model_names = {
    "torch_mlp": "mlp",
    "boosted": "boosted",
    "torch_cs": "cs"
}

folds = sorted({
    e["fold"]
    for e in manifests["price"]
})

rows = []

out = Path(
    "reports/crypto10_v175_specialised"
)

out.mkdir(parents=True, exist_ok=True)

trace_dir = out / "traces"
trace_dir.mkdir(exist_ok=True)

for fold in folds:

    targets = {}
    settings = {}
    reference_returns = None
    reference_time = None
    costs = None

    for source, root in sources.items():

        for entry in manifests[source]:

            if entry["fold"] != fold:
                continue

            model = entry["model"]

            if model not in model_names:
                continue

            name = (
                source + "_" + model_names[model]
            )

            with np.load(
                root / entry["file"],
                allow_pickle=False
            ) as d:

                positions = d["target_allocations"]
                returns = d["next_returns"]
                timestamps = d["timestamps_utc"]

            entry_costs = {
                k: entry[k]
                for k in (
                    "fee_bps",
                    "spread_bps",
                    "slippage_bps",
                    "frequency",
                    "max_exposure"
                )
            }

            if reference_returns is None:

                reference_returns = returns.copy()
                reference_time = timestamps.copy()
                costs = entry_costs

            else:

                np.testing.assert_array_equal(
                    returns, reference_returns
                )

                np.testing.assert_array_equal(
                    timestamps, reference_time
                )

                assert costs == entry_costs

            targets[name] = positions

            settings[name] = (
                entry["threshold"],
                entry["rebalance_every"]
            )

    returns = reference_returns

    targets["regime"] = regime_positions(
        returns
    )

    targets["cash"] = np.zeros_like(
        returns
    )

    settings["regime"] = (.05, 24)
    settings["cash"] = (0, 24)

    def simulate(positions, threshold, cadence):

        return backtest_portfolio(
            positions,
            returns,
            threshold=threshold,
            rebalance_every=cadence,
            **costs
        )

    def record(name, result):

        rows.append({
            "model": name,
            "fold": fold,
            "hours": len(returns),
            "return_pct": 100 * result.total_return,
            "drawdown_pct": 100 * result.max_drawdown,
            "exposure_pct": 100 * result.exposures.sum(
                axis=1
            ).mean(),
            "turnover": result.turnover,
            "sharpe": result.sharpe
        })

    scores = {}

    for name, positions in targets.items():

        threshold, cadence = settings[name]

        result = simulate(
            positions, threshold, cadence
        )

        record(name, result)

        # Only completed historical returns
        # contribute to the agent score.

        past = pd.Series(
            result.net_returns
        ).shift(1)

        scores[name] = (
            past.rolling(336).mean() * 336
            -
            past.rolling(336).std() * np.sqrt(336)
        ).fillna(0).to_numpy()

    for group, names in groups.items():

        z = np.column_stack([
            scores[name]
            for name in names
        ]) / .03

        z -= z.max(
            axis=1,
            keepdims=True
        )

        weights = np.exp(z)

        weights /= weights.sum(
            axis=1,
            keepdims=True
        )

        agents = np.stack([
            targets[name]
            for name in names
        ], axis=1)

        combined = (
            weights[:, :, None] * agents
        ).sum(axis=1)

        assert np.isfinite(combined).all()
        assert (combined >= 0).all()

        assert (
            combined.sum(axis=1) <= 1 + 1e-9
        ).all()

        for threshold in (.005, .05):

            result = simulate(
                combined,
                threshold,
                24
            )

            name = (
                f"{group}_{threshold * 100:g}pct"
            )

            record(name, result)

        np.savez_compressed(
            trace_dir / f"{group}_fold_{fold}.npz",
            targets=combined,
            returns=returns,
            timestamps=reference_time,
            agent_weights=weights,
            agent_names=np.array(names)
        )

    equal = np.full_like(
        returns,
        1 / returns.shape[1]
    )

    record(
        "equal_weight_daily",
        simulate(equal, 0, 24)
    )

df = pd.DataFrame(rows)

summary = []

for name, g in df.groupby("model"):

    compounded = np.prod(
        1 + g.return_pct / 100
    ) - 1

    months = g.hours.sum() / 720

    without_best = np.prod(
        1 + g.drop(
            g.return_pct.idxmax()
        ).return_pct / 100
    ) - 1

    summary.append({
        "model": name,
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

print("\nSPECIALISED INTELLIGENCE RESULTS")

print(
    summary.round(3).to_string(index=False)
)

df.to_csv(
    out / "fold_results.csv",
    index=False
)

summary.to_csv(
    out / "summary.csv",
    index=False
)

print("\nSaved results to:", out)
