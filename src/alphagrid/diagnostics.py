"""Out-of-sample EXECUTION sensitivity with frozen, saved policy decisions.

No model training or model selection occurs in this module. Comparing sweeps on
already-seen test windows is exploratory sensitivity analysis, NOT unbiased
hyperparameter selection. Reserve a new untouched period to confirm changes.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from .portfolio import backtest_portfolio


def _valid_cost_grid(values: tuple[float, ...]) -> tuple[float, ...]:
    if not values or len(set(values)) != len(values) or any(not math.isfinite(v) or v < 0 or v > 1000 for v in values):
        raise ValueError("Cost scenarios must be distinct finite basis points in [0,1000]")
    return values


def _valid_threshold_grid(values: tuple[float, ...]) -> tuple[float, ...]:
    if not values or len(set(values)) != len(values) or any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("Thresholds must be distinct fractions in [0,1]")
    return values


def _valid_rebalance_grid(values: tuple[int, ...]) -> tuple[int, ...]:
    if not values or len(set(values)) != len(values) or any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in values):
        raise ValueError("Rebalance intervals must be distinct positive integer bars")
    return values


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("No sensitivity results generated")
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str, float | int], list[dict]] = {}
    for row in rows:
        key = (row["model"], row["kind"], row["setting"])
        groups.setdefault(key, []).append(row)
    results = []
    for (model, kind, setting), records in sorted(groups.items()):
        r = np.array([x["net_return"] for x in records], dtype=float)
        gross = np.array([x["gross_return"] for x in records], dtype=float)
        results.append({
            "model": model, "kind": kind, "setting": setting,
            "fold_count": len(records),
            "compounded_net_return": round(float(np.prod(1 + r) - 1), 8),
            "compounded_gross_return": round(float(np.prod(1 + gross) - 1), 8),
            "mean_fold_return": round(float(r.mean()), 8),
            "positive_folds": int((r > 0).sum()),
            "total_turnover": round(float(sum(x["turnover"] for x in records)), 6),
            "total_rebalances": int(sum(x["rebalancing_events"] for x in records)),
            "sum_fractional_costs": round(float(sum(x["fractional_cost_sum"] for x in records)), 8),
        })
    return results


def audit_decisions(source_report: Path, destination: Path, *,
                    cost_scenarios: tuple[float, ...] = (0., 5., 15., 30.),
                    thresholds: tuple[float, ...] = (0., 0.02, 0.05, 0.10),
                    rebalance_bars: tuple[int, ...] = (1, 4, 24, 168)) -> dict:
    """Replay every saved test-period decision against fee/threshold/cadence grids.

    Cost scenarios specify COMBINED fee+slippage bps. Each replay maintains
    identical initial capital, returns and raw model decisions. Threshold and
    interval sweeps intentionally alter executed orders, not model predictions.
    """
    source_report, destination = Path(source_report), Path(destination)
    costs = _valid_cost_grid(tuple(float(x) for x in cost_scenarios))
    levels = _valid_threshold_grid(tuple(float(x) for x in thresholds))
    intervals = _valid_rebalance_grid(tuple(int(x) for x in rebalance_bars))
    meta_file = source_report / "decision_traces" / "manifest.json"
    if not meta_file.is_file():
        raise FileNotFoundError(f"No saved decision traces: {meta_file}")
    manifest = json.loads(meta_file.read_text(encoding="utf-8"))
    if not manifest or not isinstance(manifest, list):
        raise ValueError("Empty or invalid trace manifest")
    if source_report.resolve() != destination.resolve() and destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Audit output must be a new/empty directory")
    destination.mkdir(parents=True, exist_ok=True)
    rows = []
    for entry in manifest:
        filename = Path(entry["file"])
        if filename.name != str(filename) or filename.suffix != ".npz":
            raise ValueError("Invalid trace filename")
        with np.load(meta_file.parent / filename, allow_pickle=False) as trace:
            signals = trace["target_allocations"]
            returns = trace["next_returns"]
        baseline_cost = entry["fee_bps"] + entry["slippage_bps"] + entry.get("spread_bps", 0.0)
        baseline_threshold = float(entry["threshold"])
        baseline_interval = int(entry["rebalance_every"])

        cases = (
            [("combined_cost_bps", cost, cost, baseline_threshold, baseline_interval) for cost in costs] +
            [("threshold_fraction", threshold, baseline_cost, threshold, baseline_interval) for threshold in levels] +
            [("rebalance_bars", interval, baseline_cost, baseline_threshold, interval) for interval in intervals] +
            [("baseline", 0, baseline_cost, baseline_threshold, baseline_interval)]
        )
        for kind, setting, combined_cost, threshold, interval in cases:
            result = backtest_portfolio(signals, returns, fee_bps=combined_cost,
                                        slippage_bps=0, threshold=threshold,
                                        max_exposure=float(entry["max_exposure"]),
                                        rebalance_every=interval, frequency=entry["frequency"])
            gross = float(np.prod(1 + result.gross_returns) - 1)
            rows.append({
                "fold": entry["fold"], "model": entry["model"],
                "kind": kind, "setting": setting,
                "net_return": round(result.total_return, 10),
                "gross_return": round(gross, 10),
                "gross_minus_net_pp": round((gross - result.total_return) * 100, 6),
                "turnover": round(result.turnover, 6),
                "fractional_cost_sum": round(result.cost_fraction_sum, 10),
                "rebalancing_events": result.trades,
                "max_drawdown": round(result.max_drawdown, 8),
            })
    aggregates = _aggregate(rows)
    _write_csv(destination / "execution_sensitivity_folds.csv", rows)
    _write_csv(destination / "execution_sensitivity_aggregate.csv", aggregates)
    result_summary = {
        "report_type": "frozen-decision execution sensitivity (not hyperparameter selection)",
        "source_report": str(source_report),
        "input_traces": len(manifest),
        "cost_scenarios_combined_bps": costs,
        "thresholds_fraction": levels,
        "rebalance_intervals_bars": intervals,
        "models": sorted({entry["model"] for entry in manifest}),
        "aggregate": aggregates,
        "warning": "These are counterfactual held-out tests on the SAME model decisions. Choosing the best cost/threshold/cadence from these held-out outcomes leaks test information. Fix settings on validation and confirm on a new untouched period.",
        "cost_difference": "Gross-minus-net is a percentage-point return difference under fixed executed targets, not a sum of cash fees; source costs are charged on changing portfolio value.",
    }
    (destination / "execution_sensitivity_summary.json").write_text(
        json.dumps(result_summary, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for name in result_summary["models"]:
        points = sorted((r for r in aggregates if r["model"] == name and r["kind"] == "combined_cost_bps"),
                        key=lambda x: x["setting"])
        ax.plot([p["setting"] for p in points],
                [100 * p["compounded_net_return"] for p in points], marker="o", label=name)
    ax.set(xlabel="Combined transaction costs per traded weight (basis points)",
           ylabel="Compounded held-out return (%)", title="Fee sensitivity · frozen decisions")
    ax.axhline(0, linewidth=0.8, color="gray")
    ax.grid(alpha=0.2)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(destination / "cost_sensitivity.png", dpi=140)
    plt.close(fig)
    return result_summary
