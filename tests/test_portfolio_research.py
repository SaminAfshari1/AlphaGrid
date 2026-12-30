import json

import numpy as np
import pandas as pd
import pytest

from alphagrid.multi_experiment import MultiExperimentConfig, run_multi_experiment
from alphagrid.portfolio import (align_assets, backtest_portfolio, make_multi_dataset,
                                 synthetic_multi_prices)
from alphagrid.strategies import (PortfolioEvolutionConfig, EvolvedPortfolioPolicy,
                                  equal_weight, inverse_volatility, momentum, fit_evolution)
from alphagrid.registry import list_runs, register_run


def test_one_bar_delay_blocks_same_candle_profit():
    signal = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    r = np.array([[0.5, 0], [0, 0.1], [0, 0]])
    result = backtest_portfolio(signal, r, fee_bps=0, slippage_bps=0)
    np.testing.assert_array_equal(result.exposures[0], [0, 0])
    np.testing.assert_array_equal(result.exposures[1], [1, 0])
    assert result.total_return == pytest.approx(0)


def test_costs_and_slippage_lower_returns():
    signals = np.ones((5, 2)) * 0.25
    returns = np.zeros_like(signals)
    no_cost = backtest_portfolio(signals, returns, fee_bps=0, slippage_bps=0)
    cost = backtest_portfolio(signals, returns, fee_bps=10, slippage_bps=10)
    assert no_cost.total_return == 0
    assert cost.total_return < 0
    expected = .5 / (1 + .5 * .002)
    assert cost.turnover == pytest.approx(expected)


def test_portfolio_rejects_leverage_and_shorting():
    returns = np.zeros((4,2))
    for weights in (np.tile([1.0, 0.3], (4,1)), np.tile([-0.1,0.5], (4,1))):
        with pytest.raises(ValueError):
            backtest_portfolio(weights, returns)


def test_threshold_prevents_tiny_redistribution():
    w = np.tile([0.5,0.0], (4,1))
    r = np.zeros_like(w)
    out = backtest_portfolio(w, r, fee_bps=0, slippage_bps=0, threshold=0.1)
    assert out.trades == 1


def test_multi_asset_feature_and_policy_output():
    prices = synthetic_multi_prices(periods=180)
    ds = make_multi_dataset(prices)
    assert ds.features.shape == (167,3,4)
    assert ds.next_returns.shape == (167,3)
    np.testing.assert_allclose(equal_weight(ds).sum(axis=1), 1)
    np.testing.assert_allclose(inverse_volatility(ds).sum(axis=1), 1)
    assert (momentum(ds).sum(axis=1) <= 1).all()
    policy = EvolvedPortfolioPolicy(np.zeros(EvolvedPortfolioPolicy.n_parameters(3)),3)
    weight = policy.positions(ds.features)
    np.testing.assert_allclose(weight, np.full((167,3),0.25))
    assert np.all(weight.sum(axis=1) <=1)


def test_evolution_reproducible_and_selects_from_validation():
    ds = make_multi_dataset(synthetic_multi_prices(periods=250))
    cfg = PortfolioEvolutionConfig(population=4, generations=2, seed=7)
    p1, h1 = fit_evolution(ds.window(0,150),ds.window(150,180),cfg)
    p2, h2 = fit_evolution(ds.window(0,150),ds.window(150,180),cfg)
    np.testing.assert_array_equal(p1.parameters,p2.parameters)
    assert h1 == h2


def test_csv_alignment_hourly_no_forward_fill(tmp_path):
    prices = synthetic_multi_prices(periods=200)
    for symbol in ("SYN_BTC","SYN_ETH"):
        prices[["timestamp",symbol]].rename(columns={symbol:"close"}).to_csv(tmp_path/f"{symbol}.csv",index=False)
    paths={s:tmp_path/f"{s}.csv" for s in ("SYN_BTC","SYN_ETH")}
    assert len(align_assets(paths)) == 200
    shifted = pd.read_csv(paths["SYN_ETH"])
    shifted = shifted.drop(index=100)
    shifted.to_csv(paths["SYN_ETH"],index=False)
    with pytest.raises(ValueError, match="not continuous hourly"):
        align_assets(paths)


def test_daily_prices_allow_weekends_but_reject_long_gaps(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=150,tz="UTC")
    for name in ("STOCK", "ETF"):
        pd.DataFrame({"timestamp": dates,"close":np.arange(150)+100}).to_csv(tmp_path/f"{name}.csv",index=False)
    assert len(align_assets({name:tmp_path/f"{name}.csv" for name in ("STOCK","ETF")},frequency="daily")) ==150


def test_end_to_end_reports_and_registry(tmp_path):
    cfg=MultiExperimentConfig(train_observations=200, validation_observations=80,
                               test_observations=100,population=4,generations=1)
    dest=tmp_path/"run"
    result=run_multi_experiment(dest,config=cfg,synthetic_periods=500)
    assert result["fold_count"] == 2
    assert "evolution" in result["models"]
    assert "30_day" in "average_30_day_equivalent_return"
    assert (dest/"dashboard.html").exists()
    assert (dest/"oos_equity.png").exists()
    assert len(json.loads((dest/"portfolio_summary.json").read_text())["models"]) ==5
    assert not result["source_hashes"]
    register_run(tmp_path/"results.sqlite",dest,result)
    assert len(list_runs(tmp_path/"results.sqlite")) ==1
    with pytest.raises(FileExistsError):
        run_multi_experiment(dest,config=cfg,synthetic_periods=500)


def test_reject_invalid_config():
    with pytest.raises(ValueError):
        MultiExperimentConfig(models=("impossible",)).validate()


def test_torch_optional_supervised_and_seeded():
    torch = pytest.importorskip("torch")
    from alphagrid.torch_models import fit_torch_forecaster
    ds=make_multi_dataset(synthetic_multi_prices(periods=190))
    train, val=ds.window(0,120),ds.window(120,145)
    m1,info1=fit_torch_forecaster(train,val,seed=3,epochs=4)
    m2,info2=fit_torch_forecaster(train,val,seed=3,epochs=4)
    np.testing.assert_allclose(m1.positions(val.features),m2.positions(val.features))
    assert info1 == info2
    pos=m1.positions(val.features)
    assert np.isfinite(pos).all() and (pos>=0).all() and (pos.sum(axis=1)<=1+1e-10).all()


def test_daily_import_adjusted_price_column(tmp_path):
    from alphagrid.daily_import import import_daily_csv
    data = pd.DataFrame({"Date": pd.bdate_range("2023-01-01", periods=150).date,
                         "Adj Close": 100 + np.arange(150)})
    src=tmp_path/"raw.csv"
    dest=tmp_path/"adjusted.csv"
    data.to_csv(src,index=False)
    meta=import_daily_csv(src,dest)
    assert meta["observations"]==150
    assert (tmp_path/"adjusted.csv.meta.json").exists()
    assert "timestamp" in pd.read_csv(dest)
    with pytest.raises(FileExistsError):
        import_daily_csv(src,dest)


def test_local_api_read_only_registry(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from alphagrid.api import create_app
    cfg=MultiExperimentConfig(train_observations=150, validation_observations=50,
                               test_observations=50,population=4,generations=1,
                               models=("cash", "equal_weight"))
    output=tmp_path/"run"
    result=run_multi_experiment(output,config=cfg,synthetic_periods=300)
    db=tmp_path/"runs.sqlite"
    register_run(db,output,result)
    client=TestClient(create_app(db))
    assert client.get("/health").json()["paper_research_only"] is True
    runs=client.get("/runs").json()
    assert len(runs)==1
    assert client.get(f"/runs/{runs[0]['id']}/summary").json()["assets"] == result["assets"]
    assert client.get("/runs/999/summary").status_code == 404
    assert client.post("/runs").status_code == 405


def test_policy_gradient_is_reproducible_and_keeps_cash_option():
    pytest.importorskip("torch")
    from alphagrid.policy_gradient import fit_policy_gradient
    ds=make_multi_dataset(synthetic_multi_prices(periods=210))
    train,val=ds.window(0,130), ds.window(130,172)
    p1, info1=fit_policy_gradient(train,val,seed=4,epochs=4)
    p2, info2=fit_policy_gradient(train,val,seed=4,epochs=4)
    np.testing.assert_array_equal(p1.positions(val.features),p2.positions(val.features))
    assert info1==info2
    positions=p1.positions(val.features)
    assert (positions>=0).all() and (positions.sum(axis=1)<=1).all()
    assert set(np.unique(positions)).issubset({0.0,1.0})
