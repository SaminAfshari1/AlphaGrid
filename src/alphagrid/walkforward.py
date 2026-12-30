"""Pre-committed expanding-window evaluation across disjoint future periods.

This is not a statistical proof of profitability. Each fold trains a *new*
model using past information only. Held-out observations are not used to choose
models or parameters, and folds use non-overlapping out-of-sample periods.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median

import numpy as np
import pandas as pd

from .backtest import backtest
from .data import load_prices
from .evolution import EvolutionConfig, evolve
from .features import Dataset, make_dataset


@dataclass(frozen=True)
class WalkForwardConfig:
    train_observations: int = 1500
    validation_observations: int = 500
    test_observations: int = 500
    seed: int = 42
    population: int = 12
    generations: int = 5
    fee_bps: float = 10.0

    def validate(self):
        if min(self.train_observations, self.validation_observations, self.test_observations) < 20:
            raise ValueError("Train/validation/test observations must each be >=20")
        EvolutionConfig(seed=self.seed, population=self.population, elite=min(5, self.population - 1),
                        generations=self.generations, fee_bps=self.fee_bps).validate()


def _slice(ds: Dataset, a: int, b: int) -> Dataset:
    return Dataset(ds.timestamp[a:b], ds.features[a:b], ds.next_returns[a:b])


def _compounded(returns: list[float]) -> float:
    return float(np.prod(1.0 + np.asarray(returns, dtype=float)) - 1.0)


def run_walkforward(csv_path: Path, output: Path, *, config: WalkForwardConfig | None = None) -> dict:
    config = config or WalkForwardConfig()
    config.validate()
    csv_path, output = Path(csv_path), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Walk-forward output directory must be new or empty")
    frame = load_prices(csv_path)
    dataset = make_dataset(frame)
    n = len(dataset.next_returns)
    initial_test = config.train_observations + config.validation_observations
    if n < initial_test + config.test_observations:
        raise ValueError(f"Need >= {initial_test + config.test_observations} feature observations, have {n}; "
                         "download more months or reduce window sizes")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    chart_rows = []
    agent_compound = 1.0
    baseline_compound = 1.0
    for fold, test_start in enumerate(range(initial_test, n - config.test_observations + 1,
                                            config.test_observations), start=1):
        val_start = test_start - config.validation_observations
        train = _slice(dataset, 0, val_start)  # expanding train window
        val = _slice(dataset, val_start, test_start)
        test = _slice(dataset, test_start, test_start + config.test_observations)
        evo_config = EvolutionConfig(seed=config.seed, population=config.population,
                                     elite=min(5, config.population - 1),
                                     generations=config.generations, fee_bps=config.fee_bps)
        champion, _ = evolve(train, val, evo_config)
        # Both strategies start flat and pay the opening transaction fee on each fold.
        agent = backtest(champion.positions(test.features), test.next_returns, config.fee_bps)
        baseline = backtest(np.ones(len(test.next_returns)), test.next_returns, config.fee_bps)
        agent_compound *= 1.0 + agent.total_return
        baseline_compound *= 1.0 + baseline.total_return
        first, last = pd.Timestamp(test.timestamp[0]), pd.Timestamp(test.timestamp[-1])
        rows.append({
            "fold": fold,
            "seed": evo_config.seed,
            "test_start_utc": first.isoformat(),
            "test_end_utc": last.isoformat(),
            "train_n": len(train.next_returns),
            "validation_n": len(val.next_returns),
            "test_n": len(test.next_returns),
            "agent_total_return": round(agent.total_return, 8),
            "buy_hold_total_return": round(baseline.total_return, 8),
            "agent_max_drawdown": round(agent.max_drawdown, 8),
            "buy_hold_max_drawdown": round(baseline.max_drawdown, 8),
            "agent_turnover": round(agent.turnover, 8),
        })
        chart_rows.append({"fold": fold, "agent": agent.total_return * 100,
                           "buy_hold": baseline.total_return * 100})
    with (output / "walkforward_folds.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    a = [row["agent_total_return"] for row in rows]
    b = [row["buy_hold_total_return"] for row in rows]
    summary = {
        "project": "AlphaGrid Rebuild v0.4.1",
        "data_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "data_csv": str(csv_path),
        "configuration": asdict(config),
        "feature_observations_total": n,
        "fold_count": len(rows),
        "out_of_sample_observations": sum(row["test_n"] for row in rows),
        "unused_tail_observations": n - (initial_test + len(rows) * config.test_observations),
        "fold_agent_mean_return": round(mean(a), 8),
        "fold_agent_median_return": round(median(a), 8),
        "fold_buy_hold_mean_return": round(mean(b), 8),
        "folds_outperforming_buy_hold": sum(x > y for x, y in zip(a, b)),
        "compounded_agent_oos_return": round(agent_compound - 1.0, 8),
        "compounded_buy_hold_oos_return": round(baseline_compound - 1.0, 8),
        "fold_returns": rows,
        "caveats": [
            "Each fold retrains a new model using only earlier observations.",
            "Non-overlapping equal-length future test windows; no test data used in selection.",
            "Both strategies start flat in every fold and pay the initial entry fee.",
            "Compounded OOS folds assume reinvestment, zero exposure between any omitted periods.",
            "No slippage, spread, market impact, financing or deployment delay modelled.",
            "Window sizes, seeds, fees and model settings must be selected before viewing test returns.",
            "Research prototype only: no inference about investable returns.",
        ],
    }
    (output / "walkforward_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Chart only the fold returns: avoids drawing a misleading continuous equity curve.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.arange(len(chart_rows))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(xs - 0.19, [row["agent"] for row in chart_rows], width=0.38, label="Evolved policy")
    ax.bar(xs + 0.19, [row["buy_hold"] for row in chart_rows], width=0.38, label="Buy-and-hold")
    ax.set(xticks=xs, xticklabels=[f"Fold {x['fold']}" for x in chart_rows],
           xlabel="Chronological out-of-sample window", ylabel="Total return (%)",
           title="Walk-forward held-out return by period")
    ax.axhline(0, linewidth=0.8)
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "walkforward_folds.png", dpi=140)
    plt.close(fig)
    return summary
