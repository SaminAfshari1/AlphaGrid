"""Expanding-window, multi-asset comparative research and transparent reporting."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
import hashlib
import html
import json
import base64
import csv

import numpy as np
import pandas as pd

from .diagnostics import audit_decisions
from .portfolio import (MultiAssetData, align_assets, backtest_portfolio,
                        make_multi_dataset, synthetic_multi_prices)
from .strategies import (PortfolioEvolutionConfig, fit_evolution, cash,
                         equal_weight, momentum, inverse_volatility)

MODEL_NAMES = ("evolution", "equal_weight", "momentum", "inverse_volatility", "cash", "torch_mlp", "torch_pg", "torch_mh", "boosted", "adaptive_risk", "torch_cs", "adaptive_multi", "adaptive_specialised")


@dataclass(frozen=True)
class MultiExperimentConfig:
    frequency: str = "hourly"
    train_observations: int = 700
    validation_observations: int = 200
    test_observations: int = 200
    population: int = 8
    generations: int = 3
    seed: int = 42
    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    spread_bps: float = 0.0
    feature_set: str = "basic"
    torch_edge_candidates_bps: tuple[float, ...] = (0.0,)
    freeze_final: bool = False
    threshold: float = 0.01
    max_exposure: float = 1.0
    starting_capital: float = 1000.0
    currency: str = "USD"
    models: tuple[str, ...] = ("evolution", "equal_weight", "momentum", "inverse_volatility", "cash")
    torch_epochs: int = 40
    rebalance_every: int = 1
    turnover_penalty: float = 0.20
    reserve_last_obs: int = 0
    focus_model: str = "evolution"
    # If enabled: parameter selection is performed on VALIDATION windows,
    # never by choosing the best test-period sensitivity result.
    tune_execution: bool = False
    validation_thresholds: tuple[float, ...] = (0.02, 0.05, 0.10)
    validation_rebalances: tuple[int, ...] = (1, 4, 24)

    def validate(self) -> None:
        if "adaptive_specialised" in self.models:
            if self.feature_set != "advanced":
                raise ValueError(
                    "Specialised controller requires advanced features"
                )
            if self.freeze_final:
                raise ValueError(
                    "Specialised holdout persistence not implemented"
                )
        if self.feature_set not in {"basic", "extended", "advanced"}:
            raise ValueError("Invalid feature set")
        if (not self.torch_edge_candidates_bps or any(not np.isfinite(e) or e < 0 for e in self.torch_edge_candidates_bps)):
            raise ValueError("torch edge candidates must be finite non-negative bps")
        if self.freeze_final and (self.reserve_last_obs < 30 or "torch_mlp" not in self.models or self.focus_model != "torch_mlp"):
            raise ValueError("freeze_final requires >=30 reserved observations, torch_mlp and focus_model=torch_mlp")
        if self.frequency not in {"hourly", "daily"}:
            raise ValueError("frequency must be hourly or daily")
        if min(self.train_observations, self.validation_observations, self.test_observations) < 30:
            raise ValueError("Each chronological window needs >=30 observations")
        if not self.models or len(self.models) != len(set(self.models)) or any(m not in MODEL_NAMES for m in self.models):
            raise ValueError(f"Invalid models: choose from {MODEL_NAMES}")
        if not np.isfinite(self.starting_capital) or self.starting_capital <= 0 or self.starting_capital > 1e12:
            raise ValueError("starting capital must be positive and finite")
        if not self.currency.isalpha() or len(self.currency) != 3:
            raise ValueError("currency must be a three-letter code")
        if self.torch_epochs < 1:
            raise ValueError("torch epochs must be positive")
        if self.focus_model not in self.models and self.focus_model != "evolution":
            raise ValueError("Focus model must be included in models")
        if not isinstance(self.reserve_last_obs, int) or self.reserve_last_obs < 0:
            raise ValueError("reserve_last_obs must be non-negative")
        if not isinstance(self.rebalance_every, int) or self.rebalance_every < 1:
            raise ValueError("rebalance_every must be a positive integer")
        if not np.isfinite(self.turnover_penalty) or not 0 <= self.turnover_penalty <= 100:
            raise ValueError("turnover_penalty must be between 0 and 100")
        if not self.validation_thresholds or any(not np.isfinite(x) or not 0 <= x <= 1 for x in self.validation_thresholds):
            raise ValueError("Validation thresholds must be [0,1]")
        if not self.validation_rebalances or any(not isinstance(x, int) or x < 1 for x in self.validation_rebalances):
            raise ValueError("Validation rebalance bars must be positive integers")
        PortfolioEvolutionConfig(seed=self.seed, population=self.population,
                                 generations=self.generations, fee_bps=self.fee_bps,
                                 slippage_bps=self.slippage_bps, spread_bps=self.spread_bps, threshold=self.threshold,
                                 max_exposure=self.max_exposure,
                                 rebalance_every=self.rebalance_every,
                                 turnover_penalty=self.turnover_penalty).validate()
        if self.slippage_bps < 0 or self.spread_bps < 0 or self.fee_bps < 0 or not 0 <= self.threshold <= 1 or not 0 < self.max_exposure <= 1:
            raise ValueError("Invalid execution parameters")


def _append_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _dashboard(output: Path, summary: dict) -> None:
    # Self-contained, offline HTML with auditable risk/cost comparisons.
    rows = summary["models"]
    focus = summary["configuration"]["focus_model"]
    focus_record = rows[focus]
    cells = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in (
            name, f"{rec['average_30_day_equivalent_return']:+.2%}",
            f"{rec['average_30_day_equivalent_profit']:+.2f}",
            f"{rec['compounded_oos_return']:+.2%}",
            f"{rec['total_turnover']:.1f}",
            f"{rec['total_rebalancing_events']:,}",
            f"{rec['total_gross_minus_net_pp']:.2f} pp",
            f"{rec['positive_fold_count']}/{summary['fold_count']}")) + "</tr>"
        for name, rec in rows.items()
    )
    chart = base64.b64encode((output / "oos_equity.png").read_bytes()).decode("ascii")
    cost_chart = base64.b64encode((output / "cost_sensitivity.png").read_bytes()).decode("ascii")
    is_synthetic = summary["data_source"].startswith("SYNTHETIC")
    source_label = "SYNTHETIC SOFTWARE DEMONSTRATION" if is_synthetic else "USER-SUPPLIED HISTORICAL DATA (provenance not independently verified)"
    note = ("Synthetic data ONLY; not evidence of real trading profitability. " if is_synthetic else "Historical scenario, not a prediction. ") + (
        "Four-bar/daily/weekly holding and no-trade thresholds in the sensitivity tables are post-test what-if experiments, "
        "NOT parameter recommendations. No live execution, taxes, bid/ask, funding, liquidity or custody. "
        "Transaction costs are simplified fixed assumptions. Each fold starts flat and is trained separately. "
        "Monthly equivalents are descriptive rescalings, not reliable monthly income estimates.")
    currency=html.escape(summary["configuration"]["currency"])
    document = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AlphaGrid v0.7 Research Dashboard</title>
<style>body{{background:#101827;color:#edf3ff;font:16px/1.6 system-ui,Arial,sans-serif;margin:0}}main{{max-width:1130px;padding:32px 18px;margin:auto}}h1{{margin-bottom:0}}small,.muted{{color:#acbad2}}.card{{background:#1b2a40;border:1px solid #354660;border-radius:14px;padding:22px;margin:18px 0}}.metrics{{display:flex;gap:28px;flex-wrap:wrap}}.metrics strong{{display:block;font-size:1.45rem}}table{{border-collapse:collapse;width:100%;display:block;overflow:auto}}th,td{{text-align:left;padding:10px;border-bottom:1px solid #3d4b62;white-space:nowrap}}th{{color:#b4cfff}}img{{width:100%;height:auto;background:white}}.warn{{border-left:3px solid #e4ae5a;padding-left:15px}}code{{color:#b9d0ff}}@media(max-width:700px){{table{{font-size:12px}}th,td{{padding:6px}}}}</style></head>
<body><main><h1>AlphaGrid <span style="color:#8dbcff">Research Laboratory</span></h1><p class="muted">v0.7 · {source_label} · offline paper research · no profit guarantees</p>
<div class="card"><strong>Assets:</strong> {html.escape(', '.join(summary['assets']))} &nbsp; <strong>Frequency:</strong> {html.escape(summary['frequency'])} &nbsp; <strong>Future test folds:</strong> {summary['fold_count']}<p>Starting portfolio: {summary['configuration']['starting_capital']:,.2f} {currency} · reserved untested observations: {summary['configuration']['reserve_last_obs']} · features: {html.escape(summary['feature_set'])}</p></div>
<div class="card"><h2>Pre-specified focus agent: {html.escape(focus)}</h2><div class="metrics"><div>Average 30-day historical equivalent<strong>{focus_record['average_30_day_equivalent_return']:+.2%}</strong></div><div>Hypothetical 30-day equivalent P/L<strong>{focus_record['average_30_day_equivalent_profit']:+,.2f} {currency}</strong></div><div>Compounded test-fold return<strong>{focus_record['compounded_oos_return']:+.2%}</strong></div><div>Executed turnover<strong>{focus_record['total_turnover']:.1f}×</strong></div></div><p class="muted">Focus agent is declared in the configuration, not selected by looking at the test winners. Results use independent test-fold resets, not an actual continuous investment.</p></div>
<div class="card"><h2>Out-of-sample comparison</h2><table><thead><tr><th>Strategy</th><th>30-day equivalent</th><th>30-day equivalent P/L ({currency})</th><th>Compounded OOS</th><th>Turnover</th><th>Rebalances</th><th>Gross–net drag</th><th>Positive folds</th></tr></thead><tbody>{cells}</tbody></table></div>
<div class="card"><h2>Held-out equity across test folds</h2><img alt="Held-out equity trajectories by strategy" src="data:image/png;base64,{chart}"></div>
<div class="card"><h2>Frozen-decision cost scenarios</h2><p class="muted">Exactly the same saved model decisions are replayed at 0, 5, 15 and 30 bps combined fee/slippage per unit traded. This separates execution drag from the model's decisions, without retraining.</p><img alt="Cost scenario comparison" src="data:image/png;base64,{cost_chart}"><p class="muted">See execution_sensitivity_aggregate.csv and execution_sensitivity_folds.csv for 0–10% trade thresholds and 1, 4, 24 or 168-bar rebalancing.</p></div>
<div class="card warn">{html.escape(note)}</div><p class="muted">Reports: portfolio_summary.json, portfolio_folds.csv, execution_sensitivity_summary.json, decision_traces/. Do not select settings based on the held-out sensitivity table: validate on a new untouched period.</p></main></body></html>'''
    (output / "dashboard.html").write_text(document, encoding="utf-8")


def run_multi_experiment(output: Path, *, asset_paths: dict[str, Path] | None = None,
                         config: MultiExperimentConfig | None = None,
                         synthetic_periods: int = 1800) -> dict:
    config = config or MultiExperimentConfig()
    config.validate()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output folder must be new or empty to avoid overwritten research")
    if asset_paths:
        frame = align_assets(asset_paths, frequency=config.frequency)
        hashes = {symbol: hashlib.sha256(Path(path).read_bytes()).hexdigest() for symbol, path in asset_paths.items()}
        source = "User supplied real-market CSVs; source, adjustment and licensing not independently verified"
    else:
        frame = synthetic_multi_prices(seed=config.seed, periods=synthetic_periods, frequency=config.frequency)
        hashes = {}
        source = "SYNTHETIC: not evidence of actual market profitability"
    data = make_multi_dataset(frame, frequency=config.frequency, feature_set=config.feature_set)
    n = len(data.next_returns)
    initial_test = config.train_observations + config.validation_observations
    end_of_evaluation = n - config.reserve_last_obs
    if end_of_evaluation < initial_test + config.test_observations:
        raise ValueError(f"Need >= {initial_test + config.test_observations} usable observations; have {n}")
    output.mkdir(parents=True, exist_ok=True)
    traces_dir = output / "decision_traces"
    traces_dir.mkdir(exist_ok=True)
    trace_manifest = []
    fold_rows, detail_rows, allocation_rows, model_equity = [], [], [], {m: [1.0] for m in config.models}
    charts = {m: [] for m in config.models}
    fold_count = 0
    for fold, start in enumerate(range(initial_test, end_of_evaluation - config.test_observations + 1,
                                      config.test_observations), start=1):
        fold_count += 1
        # Purge boundary labels: last train return reaches into validation,
        # and last validation return reaches into test. Exclude both.
        tr = data.window(0, start - config.validation_observations - 1)
        va = data.window(start - config.validation_observations, start - 1)
        te = data.window(start, start + config.test_observations)
        policies = {
            "equal_weight": equal_weight,
            "momentum": momentum,
            "inverse_volatility": inverse_volatility,
            "cash": cash,
        }
        extra = {}
        if "evolution" in config.models:
            cfg = PortfolioEvolutionConfig(
                seed=config.seed+fold-1, population=config.population,
                generations=config.generations, fee_bps=config.fee_bps,
                slippage_bps=config.slippage_bps, spread_bps=config.spread_bps, max_exposure=config.max_exposure,
                threshold=config.threshold, rebalance_every=config.rebalance_every,
                turnover_penalty=config.turnover_penalty)
            policy, history = fit_evolution(tr, va, cfg)
            policies["evolution"] = lambda d, p=policy: p.positions(d.features)
            extra["evolution_best_train_fitness"] = history[-1]["best_train_fitness"]
            # Save an independent model for each fold, not a test-selected model.
            np.savez_compressed(output / f"fold_{fold}_evolved.npz", parameters=policy.parameters,
                                assets=np.array(data.assets))
        if "torch_pg" in config.models:
            from .policy_gradient import fit_policy_gradient
            policy_gradient, pg_info = fit_policy_gradient(tr, va, seed=config.seed+fold-1,
                        epochs=config.torch_epochs, fee_bps=config.fee_bps,
                        slippage_bps=config.slippage_bps, spread_bps=config.spread_bps, threshold=config.threshold,
                        max_exposure=config.max_exposure,
                        rebalance_every=config.rebalance_every,
                        turnover_penalty=config.turnover_penalty)
            policies["torch_pg"] = lambda d, p=policy_gradient: p.positions(d.features)
            extra["torch_pg_validation_fitness"] = pg_info["validation_risk_fitness"]
        if any(m in config.models for m in ("torch_mlp", "adaptive_risk", "adaptive_multi")):
            from .torch_models import fit_torch_forecaster
            torch_model, info = fit_torch_forecaster(tr, va, seed=config.seed+fold-1,
                                                      epochs=config.torch_epochs,
                                                      fee_bps=config.fee_bps,
                                                      slippage_bps=config.slippage_bps, spread_bps=config.spread_bps,
                                                      edge_candidates=config.torch_edge_candidates_bps,
                                                      threshold=config.threshold,
                                                      max_exposure=config.max_exposure,
                                                      rebalance_every=config.rebalance_every,
                                                      turnover_penalty=config.turnover_penalty)
            policies["torch_mlp"] = lambda d, p=torch_model: p.positions(d.features)
            extra["torch_validation_mse"] = info["validation_mse_scaled"]
            extra["torch_selected_edge_bps"] = info["selected_min_edge_bps"]
        if "torch_mh" in config.models:
            from .multi_horizon import fit_multi_horizon
            mh, mh_info = fit_multi_horizon(tr, va, seed=config.seed+fold-1,
                epochs=config.torch_epochs, fee_bps=config.fee_bps,
                slippage_bps=config.slippage_bps, spread_bps=config.spread_bps,
                threshold=config.threshold, max_exposure=config.max_exposure,
                rebalance_every=config.rebalance_every, turnover_penalty=config.turnover_penalty)
            policies["torch_mh"] = lambda d, p=mh: p.positions(d.features)
            extra.update({"mh_"+k: v for k,v in mh_info.items()})

        if "torch_cs" in config.models or "adaptive_multi" in config.models:
            from .cross_sectional import fit_cross_sectional

            cs, cs_info = fit_cross_sectional(
                tr, va, config,
                seed=config.seed + fold - 1
            )

            policies["torch_cs"] = (
                lambda d, p=cs: p.positions(d.features)
            )

            extra.update(cs_info)

        if "boosted" in config.models or "adaptive_multi" in config.models:
            from .boosted import fit_boosted
            boosted, boosted_info = fit_boosted(tr, va, config, config.seed+fold-1)
            policies["boosted"] = lambda d, p=boosted: p.positions(d.features)
            extra.update(boosted_info)
        if "adaptive_multi" in config.models:
            from .multi_agent import (
                fit_multi_agent,
                multi_agent_positions
            )

            multi_plan, multi_settings = fit_multi_agent(
                va, policies, config
            )

            extra.update({
                "multi_selected_group": multi_plan.group,
                "multi_selected_threshold": multi_plan.threshold,
                "multi_selected_cadence": multi_plan.cadence,
                "multi_validation_score": multi_plan.validation_score,
                "multi_agent_settings": json.dumps(multi_settings)
            })

        if "adaptive_specialised" in config.models:
            from .specialised import (
                fit_specialised,
                specialised_positions,
            )

            specialist_models, specialist_plan, specialist_settings = (
                fit_specialised(
                    tr, va, config, config.seed + fold - 1
                )
            )

            extra.update({
                "specialist_group": specialist_plan.group,
                "specialist_threshold": specialist_plan.threshold,
                "specialist_cadence": specialist_plan.cadence,
                "specialist_validation_score":
                    specialist_plan.validation_score,
                "specialist_settings":
                    json.dumps(specialist_settings),
            })

        fold_rows.append({"fold": fold,
                          "train_n": len(tr.timestamp), "validation_n": len(va.timestamp),
                          "test_n": len(te.timestamp),
                          "test_start_utc": pd.Timestamp(te.timestamp[0]).isoformat(),
                          "test_end_utc": pd.Timestamp(te.timestamp[-1]).isoformat(), **extra})
        for model in config.models:
            if model == "adaptive_specialised":
                target = specialised_positions(
                    te, specialist_models,
                    specialist_plan,
                    specialist_settings, config
                )
            elif model == "adaptive_multi":
                target = multi_agent_positions(
                    te, policies, multi_plan,
                    multi_settings, config
                )
            elif model == "adaptive_risk":
                if config.frequency != "hourly" or config.max_exposure != 1:
                    raise ValueError(
                        "Adaptive baseline requires hourly data and max_exposure=1"
                    )

                from .adaptive import adaptive_positions

                val_targets = policies["torch_mlp"](va)

                mlp_threshold = config.threshold
                mlp_interval = config.rebalance_every

                if config.tune_execution:
                    best_score = -float("inf")

                    for threshold in config.validation_thresholds:
                        for interval in config.validation_rebalances:
                            candidate = backtest_portfolio(
                                val_targets,
                                va.next_returns,
                                fee_bps=config.fee_bps,
                                spread_bps=config.spread_bps,
                                slippage_bps=config.slippage_bps,
                                threshold=threshold,
                                rebalance_every=interval,
                                frequency=config.frequency
                            )

                            score = float(
                                np.clip(candidate.sharpe, -8, 8)
                                - 2 * candidate.max_drawdown
                                - config.turnover_penalty
                                * 100 * candidate.turnover
                                / len(va.timestamp)
                            )

                            if score > best_score:
                                best_score = score
                                mlp_threshold = threshold
                                mlp_interval = interval

                target = adaptive_positions(
                    policies["torch_mlp"](te),
                    te.next_returns,
                    mlp_threshold=mlp_threshold,
                    mlp_rebalance=mlp_interval,
                    fee_bps=config.fee_bps,
                    spread_bps=config.spread_bps,
                    slippage_bps=config.slippage_bps
                )
            else:
                target = policies[model](te)
            chosen_threshold = config.threshold
            chosen_interval = config.rebalance_every
            if model == "adaptive_specialised":
                chosen_threshold = specialist_plan.threshold
                chosen_interval = specialist_plan.cadence
            elif model == "adaptive_multi":
                chosen_threshold = multi_plan.threshold
                chosen_interval = multi_plan.cadence
            elif model == "adaptive_risk":
                chosen_threshold = 0.05
                chosen_interval = 24
            elif config.tune_execution:
                # Evaluate solely on past VALIDATION outcomes. Never tune on
                # current held-out window. Model selection also uses validation;
                # report this additional selection pressure transparently.
                val_targets = policies[model](va)
                best_score = -float("inf")
                for candidate_threshold in config.validation_thresholds:
                    for candidate_interval in config.validation_rebalances:
                        candidate = backtest_portfolio(
                            val_targets, va.next_returns,
                            fee_bps=config.fee_bps, slippage_bps=config.slippage_bps, spread_bps=config.spread_bps,
                            threshold=candidate_threshold, rebalance_every=candidate_interval,
                            max_exposure=config.max_exposure, frequency=config.frequency)
                        score = float(np.clip(candidate.sharpe, -8, 8) - 2*candidate.max_drawdown
                                      - config.turnover_penalty * 100 * candidate.turnover/len(va.timestamp))
                        if score > best_score:
                            best_score, chosen_threshold, chosen_interval = score, candidate_threshold, candidate_interval
            filename = f"fold_{fold:03d}_{model}.npz"
            np.savez_compressed(traces_dir / filename,
                                target_allocations=np.asarray(target, dtype=np.float64),
                                next_returns=np.asarray(te.next_returns, dtype=np.float64),
                                timestamps_utc=np.asarray([pd.Timestamp(ts).isoformat() for ts in te.timestamp], dtype=str))
            trace_manifest.append({"file": filename, "model": model, "fold": fold,
                                   "frequency": config.frequency, "threshold": chosen_threshold,
                                   "rebalance_every": chosen_interval,
                                   "max_exposure": config.max_exposure,
                                   "fee_bps": config.fee_bps,
                                   "slippage_bps": config.slippage_bps, "spread_bps": config.spread_bps})
            result = backtest_portfolio(target, te.next_returns,
                                        fee_bps=config.fee_bps, slippage_bps=config.slippage_bps,
                                        spread_bps=config.spread_bps, max_exposure=config.max_exposure, threshold=chosen_threshold,
                                        frequency=config.frequency, rebalance_every=chosen_interval)
            gross_equity = float(np.prod(1.0 + result.gross_returns))
            cost_free = gross_equity - 1.0
            equiv = (1.0 + result.total_return)**((720 if config.frequency == "hourly" else 21) / len(te.timestamp)) - 1
            detail_rows.append({"fold": fold, "model": model,
                                "test_start_utc": pd.Timestamp(te.timestamp[0]).isoformat(),
                                "test_end_utc": pd.Timestamp(te.timestamp[-1]).isoformat(),
                                **result.metrics(),
                                "no_cost_return_same_decisions": round(cost_free, 8),
                                "cost_drag_return_pp": round(100*(cost_free-result.total_return), 6),
                                "chosen_threshold": chosen_threshold,
                                "chosen_rebalance_every": chosen_interval,
                                "equivalent_30_day_return": round(float(equiv), 8),
                                "equivalent_30_day_profit": round(float(equiv * config.starting_capital), 4)})
            if model == "evolution":
                # We record *executed* exposures, not raw policy requests.
                # Bar start timestamps are retained so the next-close lag can
                # be audited against the source candles.
                for i, stamp in enumerate(te.timestamp):
                    for j, asset in enumerate(data.assets):
                        allocation_rows.append({
                            "fold": fold, "bar_start_utc": pd.Timestamp(stamp).isoformat(),
                            "asset": asset, "executed_portfolio_weight": round(float(result.exposures[i,j]), 8)
                        })
            curve = model_equity[model][-1] * result.equity[1:]
            model_equity[model].extend(curve)
            charts[model].append(result.total_return)
    (traces_dir / "manifest.json").write_text(json.dumps(trace_manifest, indent=2), encoding="utf-8")
    audit_decisions(output, output)
    _append_csv(output / "portfolio_folds.csv", detail_rows)
    _append_csv(output / "fold_boundaries.csv", fold_rows)
    if allocation_rows:
        _append_csv(output / "evolution_executed_allocations.csv", allocation_rows)
    summary_models = {}
    for model in config.models:
        rows = [x for x in detail_rows if x["model"] == model]
        totals = [x["total_return"] for x in rows]
        equivalents = [x["equivalent_30_day_return"] for x in rows]
        summary_models[model] = {
            "fold_count": len(rows),
            "concatenated_max_drawdown": float(
                np.max(
                    1 - np.asarray(model_equity[model])
                    / np.maximum.accumulate(model_equity[model])
                )
            ),
            "compounded_oos_return": round(float(np.prod(1+np.array(totals))-1), 8),
            "average_fold_return": round(float(mean(totals)), 8),
            "median_fold_return": round(float(median(totals)), 8),
            "worst_fold_return": round(float(min(totals)), 8),
            "positive_fold_count": sum(r > 0 for r in totals),
            "average_30_day_equivalent_return": round(float(mean(equivalents)), 8),
            "average_30_day_equivalent_profit": round(float(config.starting_capital * mean(equivalents)), 4),
            "total_rebalancing_events": sum(x["rebalancing_events"] for x in rows),
            "total_turnover": round(sum(x["turnover"] for x in rows), 6),
            "total_fractional_transaction_costs": round(sum(x["transaction_cost_fraction_sum"] for x in rows), 8),
            "total_gross_minus_net_pp": round(sum(x["cost_drag_return_pp"] for x in rows), 4),
            "compounded_cost_free_return_same_decisions": round(float(np.prod([1+x["no_cost_return_same_decisions"] for x in rows])-1),8),
        }
    summary = {
        "project": "AlphaGrid v0.7 research (not verified live performance)",
        "focus_model": config.focus_model,
        "execution_sensitivity_file": "execution_sensitivity_summary.json",
        "cost_replay_method": "Saved raw decisions replayed on unchanged test returns at different combined execution cost levels.",
        "data_source": source, "source_hashes": hashes,
        "valuation_assumption": "All risky asset closes are expressed in one common quote currency. Currency conversions and FX effects are not modelled; P/L in the chosen currency is hypothetical.",
        "assets": list(data.assets), "frequency": config.frequency,
        "feature_set": config.feature_set,
        "configuration": {**asdict(config), "focus_model": config.focus_model if config.focus_model in config.models else config.models[0]},
        "aligned_observations": len(frame), "feature_observations": n,
        "fold_count": fold_count, "test_observations_total": fold_count*config.test_observations,
        "reserved_untested_observations": config.reserve_last_obs,
        "models": summary_models,
        "execution_assumption": "At close[t] observe signal, trade at close[t+1], earn close[t+1]->close[t+2] with fixed fee + slippage assumptions. No live orders.",
        "limitations": [
            "Conservative one-bar-delayed close-to-close execution; real fills remain uncertain.",
            "Separate simplified fee, spread and slippage assumptions, not actual order-book execution costs.",
            "Extended features use only lagged prices and no volume or macro data.",
            "The last training label and last validation label are purged to avoid crossing chronological boundaries.",
            "Frozen-decision sensitivities use already observed TEST periods and must never select final settings.",
            "Even validation-only threshold/cadence tuning can overfit validation; confirm on truly untouched data.",
            "Total gross-minus-net drags are sums of fold-level return percentage point differences, NOT continuous dollar losses.",
            "Every fold trains a separate evolutionary/torch model and starts in cash.",
            "Equity concatenation is descriptive across independent folds, not a continuous live portfolio.",
            "Monthly-equivalent figures rescale short historical windows; NOT forecasts of monthly income.",
            "Asset CSVs must have correctly adjusted closes for splits/dividends and aligned calendars.",
            "Selecting the best model using held-out test returns would create selection bias.",
            "No financing, borrow costs, taxes, regulatory compliance, real-time data or live trading.",
            "Synthetic data is only used to validate software functionality.",
        ],
    }
    (output / "portfolio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for model, equity in model_equity.items():
        ax.plot(np.arange(len(equity)), equity, label=model.replace("_", " "), linewidth=1.3)
    ax.set(xlabel="Concatenated held-out observation (folds reset positions)",
           ylabel="Portfolio multiple", title="Out-of-sample equity across independent test folds")
    ax.grid(alpha=0.2)
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(output / "oos_equity.png", dpi=140)
    plt.close(fig)
    if config.freeze_final:
        from .final_holdout import freeze_final_model
        freeze_final_model(output, config, data, hashes, frame, data_source=source)
        summary["frozen_final_holdout_plan"] = "final_holdout_plan.json"
        (output / "portfolio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _dashboard(output, summary)
    return summary
