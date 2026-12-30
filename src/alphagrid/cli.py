"""Command-line interface for read-only market research and backtesting."""

import argparse
from pathlib import Path

from .benchmark import run_benchmark
from .experiment import run_experiment
from .kraken import KrakenDataError, save_kraken_hourly
from .binance import BinanceDataError, save_binance_monthly
from .walkforward import WalkForwardConfig, run_walkforward
from .multi_experiment import MultiExperimentConfig, run_multi_experiment
from .registry import list_runs, register_run
from .daily_import import import_daily_csv
from .diagnostics import audit_decisions


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaGrid: evolutionary research backtest")
    parser.add_argument("command", nargs="?", default="run", choices=["run", "fetch-kraken", "fetch-binance", "benchmark", "walkforward", "portfolio", "runs", "serve", "import-daily", "audit", "evaluate-holdout", "robustness"])
    parser.add_argument("--csv", type=Path, help="UTC hourly CSV for a historical-data experiment")
    parser.add_argument("--output", type=Path, help="Experiment folder (run) or CSV path (fetch-kraken)")
    parser.add_argument("--pair", default="XBTUSD", help="Kraken market pair (fetch-kraken only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--periods", type=int, default=2500)
    parser.add_argument("--population", type=int, default=None)
    parser.add_argument("--generations", type=int, default=None)
    parser.add_argument("--fee-bps", type=float, default=10.0)
    parser.add_argument("--seeds", default="1,2,3,4,42", help="Comma-separated unique integer seeds (benchmark only)")
    parser.add_argument(
        "--full-ohlcv",
        action="store_true",
        help="Preserve full Binance candle market data"
    )
    parser.add_argument("--symbol", default="BTCUSDT", help="Binance spot symbol (fetch-binance)")
    parser.add_argument("--start", default="2024-01", help="First complete YYYY-MM month (fetch-binance)")
    parser.add_argument("--end", default="2024-06", help="Last complete YYYY-MM month (fetch-binance)")
    parser.add_argument("--train-obs", type=int, default=None, help="Initial training observations (walkforward/portfolio)")
    parser.add_argument("--val-obs", type=int, default=None, help="Validation observations (walkforward/portfolio)")
    parser.add_argument("--test-obs", type=int, default=None, help="Test observations per fold (walkforward/portfolio)")
    parser.add_argument("--asset", action="append", default=[], help="Repeated SYMBOL=path.csv arguments for portfolio")
    parser.add_argument("--frequency", choices=["hourly", "daily"], default="hourly")
    parser.add_argument("--models", default="evolution,equal_weight,momentum,inverse_volatility,cash",
                        help="Comma-separated portfolio models; add torch_mlp with [ml] installed")
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--spread-bps", type=float, default=0.0, help="Estimated one-way half-spread cost per traded weight")
    parser.add_argument("--feature-set", choices=["basic", "extended", "advanced"], default="basic")
    parser.add_argument("--torch-edge-grid", default="0", help="Validation-only MLP expected-return thresholds in basis points, e.g. 0,10,25")
    parser.add_argument("--freeze-final", action="store_true", help="Train and freeze the focus PyTorch MLP before reserved final holdout (needs --reserve-last-obs)")
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--rebalance-bars", type=int, default=1,
                        help="Hold target between every N eligible bars: 1=hourly, 4=4h, 24=daily, 168=weekly on hourly data")
    parser.add_argument("--turnover-penalty", type=float, default=0.20,
                        help="Extra training regularisation for excessive turnover, beyond actual fees")
    parser.add_argument("--reserve-last-obs", type=int, default=0,
                        help="Leave last N observations completely out of training, validation and evaluation")
    parser.add_argument("--focus-model", default="evolution",
                        help="Pre-declare dashboard focus agent, not selected by looking at test winners")
    parser.add_argument("--tune-execution", action="store_true",
                        help="Choose execution threshold and cadence from validation ONLY (adds selection pressure)")
    parser.add_argument("--validation-thresholds", default="0.02,0.05,0.10")
    parser.add_argument("--validation-rebalances", default="1,4,24")
    parser.add_argument("--cost-scenarios", default="0,5,15,30",
                        help="Audit frozen decisions at combined fee+slippage bps")
    parser.add_argument("--threshold-grid", default="0,0.02,0.05,0.10", help="Audit thresholds")
    parser.add_argument("--rebalance-grid", default="1,4,24,168", help="Audit interval in bars")
    parser.add_argument("--max-exposure", type=float, default=1.0)
    parser.add_argument("--capital", type=float, default=1000.0)
    parser.add_argument("--currency", default="USD")
    parser.add_argument("--torch-epochs", type=int, default=40)
    parser.add_argument("--registry", type=Path, default=Path("reports/alphagrid_runs.sqlite"))
    parser.add_argument("--input", type=Path, help="CSV to convert (import-daily)")
    parser.add_argument("--date-column", default="Date", help="Daily data date column")
    parser.add_argument("--price-column", default="Adj Close", help="Prefer adjusted total-return close")
    args = parser.parse_args()
    def _grid(value: str, convert):
        try:
            return tuple(convert(v.strip()) for v in value.split(","))
        except ValueError:
            parser.error("Invalid comma-separated grid argument")
    if args.command == "audit":
        if args.input is None:
            parser.error("audit requires --input reports/YOUR_RUN")
        target = args.output or args.input / "audit_replay"
        try:
            summary = audit_decisions(
                args.input, target,
                cost_scenarios=_grid(args.cost_scenarios, float),
                thresholds=_grid(args.threshold_grid, float),
                rebalance_bars=_grid(args.rebalance_grid, int))
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            parser.exit(status=1, message=f"Audit failed: {exc}\n")
        print(f"Replayed {summary['input_traces']} saved decision traces (no training).")
        print(f"Audit tables and cost-sensitivity chart: {target}")
        print("Do not select parameters from these held-out sensitivity results.")
        return
    if args.command == "import-daily":
        if args.input is None or args.output is None:
            parser.error("import-daily requires --input and --output")
        try:
            result = import_daily_csv(args.input, args.output, date_column=args.date_column,
                                      price_column=args.price_column)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            parser.exit(status=1, message=f"Daily import failed: {exc}\n")
        print(f"Saved {result['observations']} daily adjusted-price candidates to {args.output}")
        print(result['warning'])
        return
    if args.command in ("portfolio", "evaluate-holdout", "robustness"):
        files = {}
        for value in args.asset:
            if "=" not in value:
                parser.error("--asset needs NAME=path.csv, e.g. BTC=data/btc.csv")
            name, path = value.split("=", 1)
            if not name or not path or name in files:
                parser.error("--asset names must be unique and paths nonempty")
            files[name] = Path(path)
        if files and len(files) < 2:
            parser.error("portfolio needs two or more --asset files or none for synthetic data")
        if args.command == "evaluate-holdout":
            if not files or args.input is None:
                parser.error("evaluate-holdout needs --input research_run and two or more --asset files")
            from .final_holdout import evaluate_final_holdout
            output = args.output or Path("reports/final_holdout")
            try:
                result = evaluate_final_holdout(args.input, output, files)
            except (ValueError, FileNotFoundError, FileExistsError, ImportError) as exc:
                parser.exit(status=1, message=f"Final holdout evaluation failed: {exc}\n")
            print("FROZEN final holdout (first evaluation, do not use to retune this model):")
            for name, metrics in result["models"].items():
                print(f"  {name:16} net {metrics['net_return']:+.2%}, turnover {metrics['turnover']:.2f}")
            print(f"Report: {output / 'final_holdout_summary.json'}")
            return
        output = args.output or Path("reports/portfolio_research")
        cfg = MultiExperimentConfig(
            frequency=args.frequency, train_observations=args.train_obs or 700,
            validation_observations=args.val_obs or 200, test_observations=args.test_obs or 200,
            population=args.population or 8, generations=args.generations or 3, seed=args.seed,
            fee_bps=args.fee_bps, slippage_bps=args.slippage_bps, spread_bps=args.spread_bps,
            feature_set=args.feature_set, torch_edge_candidates_bps=_grid(args.torch_edge_grid, float),
            freeze_final=args.freeze_final,
            threshold=args.threshold, max_exposure=args.max_exposure,
            starting_capital=args.capital, currency=args.currency,
            models=tuple(x.strip() for x in args.models.split(",")),
            torch_epochs=args.torch_epochs,
            rebalance_every=args.rebalance_bars, turnover_penalty=args.turnover_penalty,
            reserve_last_obs=args.reserve_last_obs, focus_model=args.focus_model,
            tune_execution=args.tune_execution,
            validation_thresholds=_grid(args.validation_thresholds,float),
            validation_rebalances=_grid(args.validation_rebalances,int))
        if args.command == "robustness":
            from .robustness import run_seed_robustness
            try:
                summary = run_seed_robustness(output, asset_paths=files, config=cfg,
                                              seeds=_grid(args.seeds, int))
            except (ValueError, ImportError, FileNotFoundError, FileExistsError) as exc:
                parser.exit(status=1, message=f"Robustness failed: {exc}\n")
            print(f"Compared {len(summary['seeds'])} seeds on the SAME historical test periods")
            for model, item in summary['models'].items():
                print(f"  {model:20} mean {item['mean_compounded_return_across_seeds']:+.2%}, "
                      f"range {item['min_compounded_return_across_seeds']:+.2%} "
                      f"to {item['max_compounded_return_across_seeds']:+.2%}")
            print(f"Reports: {output / 'seed_robustness_summary.json'}")
            return
        try:
            result = run_multi_experiment(output, asset_paths=files or None, config=cfg,
                                          synthetic_periods=args.periods)
            register_run(args.registry, output, result)
        except (ValueError, ImportError, FileNotFoundError, FileExistsError) as exc:
            parser.exit(status=1, message=f"Portfolio experiment failed: {exc}\n")
        print(f"AlphaGrid multi-asset: {', '.join(result['assets'])} / {result['fold_count']} future folds")
        for model, metrics in result['models'].items():
            print(f"  {model:20} avg 30-day equivalent "
                  f"{metrics['average_30_day_equivalent_return']:+.2%} "
                  f"({metrics['average_30_day_equivalent_profit']:+.2f} {args.currency} "
                  f"per {args.capital:,.0f} starting capital), "
                  f"compounded OOS {metrics['compounded_oos_return']:+.2%}")
        print("CAUTION: Historical test-period equivalents are NOT forecasts or promised income.")
        print("Saved frozen-decision cost/threshold/holding-period sensitivity; not a test-period tuning recommendation.")
        print(f"Dashboard: {output / 'dashboard.html'}")
        if cfg.freeze_final:
            print(f"Frozen final model created WITHOUT inspecting reserved returns: {output / 'final_holdout_plan.json'}")
        return
    if args.command == "runs":
        for run in list_runs(args.registry):
            print(f"#{run['id']} {run['timestamp_utc']} {run['asset_symbols']} {run['report_path']}")
        return
    if args.command == "serve":
        try:
            import uvicorn
            from .api import create_app
            app = create_app(args.registry)
        except ImportError:
            parser.exit(status=1, message="Install web extras: pip install -e '.[web]'\n")
        print("Local read-only research API: http://127.0.0.1:8000/docs")
        uvicorn.run(app, host="127.0.0.1", port=8000)
        return
    if args.command == "fetch-binance":
        output = args.output or Path("data") / f"binance_{args.symbol.lower()}_{args.start}_{args.end}_1h.csv"
        try:
            meta = save_binance_monthly(
                output,
                symbol=args.symbol,
                start=args.start,
                end=args.end,
                full=args.full_ohlcv
            )
        except (BinanceDataError, ValueError, FileExistsError) as exc:
            parser.exit(status=1, message=f"Binance download failed: {exc}\n")
        print(f"Saved {meta['observations']} validated historical 1h bars to {output}")
        print(f"Data SHA256: {meta['csv_sha256']}")
        print(f"Provenance: {output}.meta.json")
        return
    if args.command == "walkforward":
        if args.csv is None:
            parser.error("walkforward requires --csv")
        output = args.output or Path("reports") / "walkforward"
        config = WalkForwardConfig(train_observations=args.train_obs or 1500, validation_observations=args.val_obs or 500,
                                   test_observations=args.test_obs or 500, seed=args.seed,
                                   population=args.population or 12, generations=args.generations or 5, fee_bps=args.fee_bps)
        try:
            result = run_walkforward(args.csv, output, config=config)
        except (ValueError, FileExistsError) as exc:
            parser.exit(status=1, message=f"Walk-forward experiment failed: {exc}\n")
        print(f"Completed {result['fold_count']} non-overlapping future test windows")
        print(f"Folds beating buy-and-hold: {result['folds_outperforming_buy_hold']}/{result['fold_count']}")
        print(f"Fold average return agent: {result['fold_agent_mean_return']:+.2%}; "
              f"buy-and-hold: {result['fold_buy_hold_mean_return']:+.2%}")
        print(f"Compounded out-of-sample return agent: {result['compounded_agent_oos_return']:+.2%}; "
              f"buy-and-hold: {result['compounded_buy_hold_oos_return']:+.2%}")
        print(f"Saved {output / 'walkforward_summary.json'}, folds CSV and chart")
        return
    if args.command == "fetch-kraken":
        output = args.output or Path("data") / f"kraken_{args.pair.lower().replace('/', '_')}_1h.csv"
        try:
            metadata = save_kraken_hourly(output, pair=args.pair)
        except (KrakenDataError, ValueError) as exc:
            parser.exit(status=1, message=f"Kraken download failed: {exc}\n")
        print(f"Saved {metadata['observations']} complete hourly candles for {args.pair} to {output}")
        print(f"Range: {metadata['first_timestamp_utc']} — {metadata['last_timestamp_utc']}")
        print(f"Provenance: {output}.meta.json")
        return
    if args.command == "benchmark":
        if args.csv is None:
            parser.error("benchmark requires --csv so every seed uses the same price history")
        try:
            seeds = tuple(int(x.strip()) for x in args.seeds.split(","))
        except ValueError:
            parser.error("--seeds must be comma-separated integers (example: 1,2,3,4,42)")
        output = args.output or Path("reports") / "benchmark"
        summary = run_benchmark(args.csv, output, seeds=seeds,
                                population=args.population or 24, generations=args.generations or 12, fee_bps=args.fee_bps)
        print(f"Data SHA256: {summary['data_sha256']}")
        print(f"Held-out observations: {summary['splits']['test_observations']}; seeds: {summary['run_count']}")
        print(f"Agent test return mean: {summary['test_agent_return_mean']:+.2%}; "
              f"range: {summary['test_agent_return_min']:+.2%} to {summary['test_agent_return_max']:+.2%}")
        print(f"Buy-and-hold test return: {summary['test_buy_hold_return']:+.2%}")
        print(f"Outperformed on identical test window: {summary['test_outperform_count']}/{summary['run_count']} seeds")
        print("CAUTION: This is one short hold-out window, not independent backtests.")
        print(f"Saved {output / 'benchmark_summary.json'} and {output / 'benchmark_runs.csv'}")
        return
    output = args.output or Path("reports") / "local_run"
    result = run_experiment(
        output, csv_path=args.csv, seed=args.seed,
        periods=args.periods, population=args.population or 24,
        generations=args.generations or 12, fee_bps=args.fee_bps,
    )
    print(f"Data: {result['source']}")
    print(f"Held-out test agent: {result['splits']['test']['agent']}")
    print(f"Held-out test buy-and-hold: {result['splits']['test']['buy_hold']}")
    print(f"Saved {output / 'summary.json'} and chart/CSV")


if __name__ == "__main__":
    main()
