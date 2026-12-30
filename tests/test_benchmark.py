"""Robustness benchmarking tests; no remote calls."""

import csv
import json

import pytest

from alphagrid.benchmark import run_benchmark
from alphagrid.data import synthetic_prices


def test_benchmark_repeats_same_dataset_and_writes_results(tmp_path):
    path = tmp_path / "prices.csv"
    synthetic_prices(seed=10, periods=150).to_csv(path, index=False)
    summary = run_benchmark(path, tmp_path / "benchmark", seeds=(1, 2), population=6, generations=2)
    assert summary["seeds"] == [1, 2]
    assert summary["run_count"] == 2
    assert summary["splits"]["test_observations"] >= 10
    assert 0 <= summary["test_outperform_count"] <= 2
    with (tmp_path / "benchmark" / "benchmark_runs.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["buy_hold_test_return"] == rows[1]["buy_hold_test_return"]
    assert (tmp_path / "benchmark" / "seed_1" / "test_equity.png").exists()
    assert (tmp_path / "benchmark" / "seed_2" / "selected_policy.npz").exists()
    assert json.loads((tmp_path / "benchmark" / "benchmark_summary.json").read_text()) == summary


def test_benchmark_rejects_duplicate_and_single_seed(tmp_path):
    for invalid in [(1,), (1, 1)]:
        with pytest.raises(ValueError, match="unique seeds"):
            run_benchmark(tmp_path / "not_used.csv", tmp_path / "output", seeds=invalid)
