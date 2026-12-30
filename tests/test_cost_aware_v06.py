"""Regression tests for v0.6's frozen-decision cost accounting and leakage controls."""
import json

import numpy as np
import pandas as pd
import pytest

from alphagrid.diagnostics import audit_decisions
from alphagrid.multi_experiment import MultiExperimentConfig, run_multi_experiment
from alphagrid.portfolio import backtest_portfolio, synthetic_multi_prices
from alphagrid.strategies import PortfolioEvolutionConfig


def test_rebalance_bar_cadence_and_delay():
    signals = np.tile([0.2, 0.0], (12, 1))
    signals[4:] = [0, 0.4]
    signals[8:] = [0.7, 0]
    result = backtest_portfolio(signals, np.zeros_like(signals),
                                fee_bps=0, slippage_bps=0, rebalance_every=4)
    # A complete-bar delay means eligible executions at t = 1,5,9.
    np.testing.assert_array_equal(np.flatnonzero(result.turnover_by_bar), [1, 5, 9])
    np.testing.assert_array_equal(result.exposures[0], [0, 0])
    np.testing.assert_array_equal(result.exposures[1], [.2, 0])
    np.testing.assert_array_equal(result.exposures[4], [.2, 0])
    np.testing.assert_array_equal(result.exposures[5], [0, .4])
    assert result.trades == 3


def test_rebalance_cadence_drift_is_preserved():
    signals = np.tile([0.5, 0], (8, 1))
    returns = np.zeros_like(signals)
    returns[1, 0] = .1
    result = backtest_portfolio(signals, returns, fee_bps=0, slippage_bps=0,
                                rebalance_every=4)
    assert result.exposures[2, 0] == pytest.approx(.55/1.05)
    assert result.trades == 2  # t=1 and t=5; no in-between resets


def test_no_trade_region_ignores_small_weight_changes():
    signals = np.array([[.30, 0], [.301, 0], [.302, 0], [.304, 0], [.305, 0]])
    returns = np.zeros_like(signals)
    out = backtest_portfolio(signals, returns, fee_bps=10, slippage_bps=5,
                             threshold=.02)
    assert out.trades == 1
    expected = .3 / (1 + .3 * .0015)
    assert out.turnover == pytest.approx(expected)


def test_counterfactual_cost_is_not_naive_sum_of_fees():
    signals = np.array([[.5, 0], [0, .5], [.5, 0], [0, .5], [.5, 0], [0, .5]])
    returns = np.zeros_like(signals)
    returns[1:, 0] = .01
    free = backtest_portfolio(signals, returns, fee_bps=0, slippage_bps=0)
    paid = backtest_portfolio(signals, returns, fee_bps=10, slippage_bps=5)
    assert free.total_return > paid.total_return
    assert paid.cost_fraction_sum == pytest.approx(paid.costs_by_bar.sum())
    assert paid.turnover == pytest.approx(paid.turnover_by_bar.sum())
    assert paid.turnover < free.turnover
    np.testing.assert_allclose(
        paid.costs_by_bar,
        paid.turnover_by_bar * .0015,
        atol=1e-12
    )
    assert np.prod(1 + paid.gross_returns) - 1 == pytest.approx(free.total_return)
    assert paid.total_return == pytest.approx(np.prod(1 + paid.net_returns) - 1)


def test_reject_invalid_cadence_and_training_regulariser():
    with pytest.raises(ValueError, match="rebalance_every"):
        backtest_portfolio(np.ones((3, 2))*.2, np.zeros((3, 2)),rebalance_every=0)
    with pytest.raises(ValueError, match="turnover_penalty"):
        PortfolioEvolutionConfig(turnover_penalty=-.1).validate()
    with pytest.raises(ValueError, match="reserve_last_obs"):
        MultiExperimentConfig(reserve_last_obs=-10).validate()
    with pytest.raises(ValueError, match="Focus model"):
        MultiExperimentConfig(focus_model="invalid").validate()


@pytest.fixture
def saved_research_run(tmp_path):
    config = MultiExperimentConfig(
        train_observations=150, validation_observations=50, test_observations=60,
        population=4, generations=1, threshold=.02, rebalance_every=4,
        models=("evolution", "equal_weight", "cash"), focus_model="evolution",
        reserve_last_obs=10)
    destination = tmp_path / "research"
    summary = run_multi_experiment(destination, config=config, synthetic_periods=360)
    return destination, summary


def test_report_contains_frozen_traces_and_cost_dashboard(saved_research_run):
    dest, summary = saved_research_run
    assert summary["reserved_untested_observations"] == 10
    assert summary["configuration"]["focus_model"] == "evolution"
    assert summary["fold_count"] == 2
    assert (dest / "cost_sensitivity.png").is_file()
    assert (dest / "execution_sensitivity_summary.json").is_file()
    manifest = json.loads((dest / "decision_traces" / "manifest.json").read_text())
    assert len(manifest) == 6
    assert all(m["rebalance_every"] == 4 and m["threshold"] == .02 for m in manifest)
    assert all((dest / "decision_traces" / m["file"]).exists() for m in manifest)
    html = (dest / "dashboard.html").read_text()
    assert "SYNTHETIC SOFTWARE DEMONSTRATION" in html
    assert "Frozen-decision cost scenarios" in html
    assert "Pre-specified focus agent" in html


def test_cost_free_baseline_matches_replay(saved_research_run):
    dest, summary = saved_research_run
    folds = pd.read_csv(dest / "portfolio_folds.csv")
    audit = pd.read_csv(dest / "execution_sensitivity_folds.csv")
    baseline = audit[audit.kind == "baseline"]
    for record in baseline.itertuples():
        original = folds[(folds.fold == record.fold) & (folds.model == record.model)].iloc[0]
        assert record.net_return == pytest.approx(original.total_return, abs=1e-8)
        assert record.gross_return == pytest.approx(original.no_cost_return_same_decisions, abs=1e-8)
    no_cost = audit[(audit.kind == "combined_cost_bps") & (audit.setting == 0)]
    assert len(no_cost) == len(baseline)
    assert np.all(no_cost.net_return.to_numpy() >= baseline.net_return.to_numpy()-1e-8)


def test_audit_is_replay_not_retraining(saved_research_run, tmp_path):
    dest, _ = saved_research_run
    output = tmp_path / "replay"
    audit = audit_decisions(dest, output,
                            cost_scenarios=(0., 15.), thresholds=(0., .05), rebalance_bars=(1, 4))
    assert audit["input_traces"] == 6
    assert (output / "execution_sensitivity_aggregate.csv").exists()
    assert (output / "cost_sensitivity.png").exists()
    with pytest.raises(FileExistsError):
        audit_decisions(dest, output)
    with pytest.raises(ValueError):
        audit_decisions(dest, tmp_path / "invalid", cost_scenarios=(0, -1))


def test_validation_selection_does_not_read_future_test_returns(tmp_path, monkeypatch):
    import alphagrid.multi_experiment as exp
    prices = synthetic_multi_prices(periods=264)
    altered = prices.copy()
    # First test starts at dataset index 200, physical candle 212. Alter
    # candles after that point; training and validation should not see them.
    for symbol in ("SYN_BTC", "SYN_ETH", "SYN_ETF"):
        altered.loc[213:, symbol] *= np.linspace(1.0, 1.3, len(altered)-213)
    config = MultiExperimentConfig(train_observations=150, validation_observations=50,
                                   test_observations=50, population=4, generations=1,
                                   models=("equal_weight",), tune_execution=True,
                                   validation_thresholds=(.02, .10),
                                   validation_rebalances=(1, 4))
    monkeypatch.setattr(exp, "synthetic_multi_prices", lambda **kwargs: prices)
    run_multi_experiment(tmp_path / "one", config=config)
    monkeypatch.setattr(exp, "synthetic_multi_prices", lambda **kwargs: altered)
    run_multi_experiment(tmp_path / "two", config=config)
    for name in ("one", "two"):
        manifest = json.loads((tmp_path / name / "decision_traces" / "manifest.json").read_text())
        assert len(manifest) == 1
    a = json.loads((tmp_path / "one" / "decision_traces" / "manifest.json").read_text())[0]
    b = json.loads((tmp_path / "two" / "decision_traces" / "manifest.json").read_text())[0]
    assert (a["threshold"], a["rebalance_every"]) == (b["threshold"], b["rebalance_every"])


def test_purged_split_boundaries(tmp_path):
    cfg = MultiExperimentConfig(train_observations=150,validation_observations=50,
                                test_observations=50, models=("cash", "equal_weight"),
                                focus_model="cash")
    dest=tmp_path/"purge"
    run_multi_experiment(dest, config=cfg, synthetic_periods=264)
    boundaries = pd.read_csv(dest / "fold_boundaries.csv")
    assert boundaries.iloc[0].train_n == 149
    assert boundaries.iloc[0].validation_n == 49
    assert boundaries.iloc[0].test_n == 50
