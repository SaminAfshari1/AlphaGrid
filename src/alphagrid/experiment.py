"""End-to-end reproducible experiment and transparent report export."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import backtest
from .data import load_prices, synthetic_prices, validate_prices
from .evolution import EvolutionConfig, evolve
from .features import chronological_split, make_dataset


def run_experiment(
    output: Path,
    *,
    csv_path: Path | None = None,
    seed: int = 42,
    periods: int = 2500,
    population: int = 24,
    generations: int = 12,
    fee_bps: float = 10.0,
) -> dict:
    """Train on chronological train, select on validation, report on held-out test."""
    output.mkdir(parents=True, exist_ok=True)
    frame = load_prices(csv_path) if csv_path else synthetic_prices(seed=seed, periods=periods)
    validate_prices(frame)
    dataset = make_dataset(frame)
    train, val, test = chronological_split(dataset)
    config = EvolutionConfig(seed=seed, population=population, generations=generations, fee_bps=fee_bps)
    champion, history = evolve(train, val, config)
    # Export weights as a local experiment artefact for independent reruns.
    np.savez_compressed(output / "selected_policy.npz", parameters=champion.parameters)
    results = {}
    for split_name, split in (("train", train), ("validation", val), ("test", test)):
        exposure = champion.positions(split.features)
        agent = backtest(exposure, split.next_returns, fee_bps)
        baseline = backtest(np.ones(len(split.next_returns)), split.next_returns, fee_bps)
        results[split_name] = {"agent": agent.metrics(), "buy_hold": baseline.metrics(), "observations": len(split.next_returns)}
        if split_name == "test":
            pd.DataFrame({
                "timestamp": pd.to_datetime(split.timestamp, utc=True),
                "agent_equity": agent.equity[1:],
                "buy_hold_equity": baseline.equity[1:],
                "agent_exposure": exposure,
            }).to_csv(output / "test_equity.csv", index=False)
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.plot(pd.to_datetime(split.timestamp, utc=True), agent.equity[1:], label="Evolutionary MLP")
            ax.plot(pd.to_datetime(split.timestamp, utc=True), baseline.equity[1:], label="Buy and hold")
            ax.set(title="Held-out test: equity (starts at 1.0)", xlabel="Date", ylabel="Equity multiple")
            ax.grid(alpha=0.2)
            ax.legend()
            fig.autofmt_xdate()
            fig.tight_layout()
            fig.savefig(output / "test_equity.png", dpi=140)
            plt.close(fig)
    data_bytes = Path(csv_path).read_bytes() if csv_path else None
    summary = {
        "project": "AlphaGrid Rebuild v0.4.1",
        "source": str(csv_path) if csv_path else "synthetic; not real market evidence",
        "data_provenance": {
            "csv_sha256": hashlib.sha256(data_bytes).hexdigest() if data_bytes is not None else None,
            "observations": len(frame),
            "first_timestamp_utc": frame.iloc[0]["timestamp"].isoformat(),
            "last_timestamp_utc": frame.iloc[-1]["timestamp"].isoformat(),
        },
        "synthetic": csv_path is None,
        "seed": seed,
        "fee_bps_per_unit_turnover": fee_bps,
        "assumptions": [
            "Hourly bar closes, decision at time t and position for t to t+1",
            "Long-only exposure between zero and one; no leverage or shorting",
            "No slippage, market impact, borrow costs or financing costs",
            "Positions computed from past/current features, not future returns",
            "No hyperparameter tuning on the held-out test segment",
        ],
        "config": asdict(config),
        "splits": results,
        "training_history": history,
        "warning": "Research prototype only. Past or synthetic performance is not investment evidence.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
