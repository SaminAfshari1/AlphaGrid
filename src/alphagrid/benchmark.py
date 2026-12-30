"""Repeat evolutionary model fitting on the same input data across random seeds.

This is a robustness/sensitivity check, NOT independent validation on new
market histories: all test windows are identical, and no seed should be chosen
for publication based on its held-out test result.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

from .experiment import run_experiment


def run_benchmark(
    csv_path: Path, output: Path, *, seeds: tuple[int, ...] = (1, 2, 3, 4, 42),
    population: int = 24, generations: int = 12, fee_bps: float = 10.0,
) -> dict:
    """Run the same historical dataset independently with several evolution seeds."""
    csv_path = Path(csv_path)
    output = Path(output)
    if len(seeds) < 2 or len(seeds) != len(set(seeds)):
        raise ValueError("Provide at least 2 unique seeds")
    if output.exists() and (output / "benchmark_summary.json").exists():
        raise FileExistsError("Benchmark output already contains results: choose a new output folder")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    for seed in seeds:
        run_output = output / f"seed_{seed}"
        if run_output.exists():
            raise FileExistsError(f"Seed output folder already exists: {run_output}")
        result = run_experiment(
            run_output, csv_path=csv_path, seed=seed, population=population,
            generations=generations, fee_bps=fee_bps,
        )
        row = {
            "seed": seed,
            "test_observations": result["splits"]["test"]["observations"],
            "train_observations": result["splits"]["train"]["observations"],
            "validation_observations": result["splits"]["validation"]["observations"],
            "agent_test_return": result["splits"]["test"]["agent"]["total_return"],
            "buy_hold_test_return": result["splits"]["test"]["buy_hold"]["total_return"],
            "agent_test_max_drawdown": result["splits"]["test"]["agent"]["max_drawdown"],
            "agent_test_turnover": result["splits"]["test"]["agent"]["total_turnover"],
        }
        rows.append(row)
    with (output / "benchmark_runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    agent_returns = [r["agent_test_return"] for r in rows]
    baseline = rows[0]["buy_hold_test_return"]
    summary = {
        "project": "AlphaGrid Rebuild v0.4.1",
        "data_csv": str(csv_path),
        "data_sha256": csv_hash,
        "seeds": list(seeds),
        "run_count": len(rows),
        "splits": {
            "train_observations": rows[0]["train_observations"],
            "validation_observations": rows[0]["validation_observations"],
            "test_observations": rows[0]["test_observations"],
        },
        "test_agent_return_mean": round(mean(agent_returns), 6),
        "test_agent_return_std": round(stdev(agent_returns), 6),
        "test_agent_return_min": min(agent_returns),
        "test_agent_return_max": max(agent_returns),
        "test_buy_hold_return": baseline,
        "test_outperform_count": sum(value > baseline for value in agent_returns),
        "evaluation_note": (
            "All seeds share the same dataset and hold-out window; these are not "
            "independent market samples. Do not select the best seed based on "
            "its test result. No walk-forward or multi-year performance implied."
        ),
    }
    (output / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
