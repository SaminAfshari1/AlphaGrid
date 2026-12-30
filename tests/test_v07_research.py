"""Release tests for extended historical features, MLP selection and frozen holdout."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from alphagrid.multi_experiment import MultiExperimentConfig, run_multi_experiment
from alphagrid.portfolio import backtest_portfolio, make_multi_dataset, synthetic_multi_prices
from alphagrid.robustness import run_seed_robustness
from alphagrid.final_holdout import evaluate_final_holdout
from alphagrid.strategies import EvolvedPortfolioPolicy


def test_extended_features_use_no_future_prices():
    prices = synthetic_multi_prices(periods=340)
    first = make_multi_dataset(prices, feature_set='extended')
    altered = prices.copy()
    altered.loc[270:, 'SYN_BTC'] *= 1.75
    second = make_multi_dataset(altered, feature_set='extended')
    assert first.features.shape[-1] == 9
    np.testing.assert_allclose(first.features[:195],second.features[:195])
    assert not np.allclose(first.features[225:],second.features[225:])
    np.testing.assert_allclose(first.next_returns[:195],second.next_returns[:195])
    assert first.features.shape[0] == 340 - 73


def test_spread_cost_is_additive_and_existing_default_preserved():
    s = np.tile([.6, .3], (18, 1))
    r = np.zeros_like(s)
    base = backtest_portfolio(s, r, fee_bps=10, slippage_bps=5)
    spread = backtest_portfolio(s, r, fee_bps=10, slippage_bps=5, spread_bps=3)
    assert spread.total_return < base.total_return
    assert base.turnover == pytest.approx(
        .9 / (1 + .9 * .0015)
    )
    assert spread.turnover == pytest.approx(
        .9 / (1 + .9 * .0018)
    )
    assert spread.cost_fraction_sum == pytest.approx(spread.turnover*18/10_000)
    with pytest.raises(ValueError):
        backtest_portfolio(s,r,spread_bps=-.5)


def test_evolutionary_parameter_count_supports_extended_features():
    model = EvolvedPortfolioPolicy(np.zeros(EvolvedPortfolioPolicy.n_parameters(2,n_features=9)),
                                   n_assets=2, n_features=9)
    positions = model.positions(np.zeros((5,2,9)))
    assert positions.shape == (5,2)
    assert np.all(positions.sum(axis=1) < 1)


@pytest.fixture
def synthetic_files(tmp_path):
    frame = synthetic_multi_prices(seed=7, periods=500)
    paths = {}
    for symbol in ('SYN_BTC','SYN_ETH'):
        file = tmp_path / f'{symbol}.csv'
        frame[['timestamp',symbol]].rename(columns={symbol:'close'}).to_csv(file,index=False)
        paths[symbol] = file
    return paths


def test_frozen_model_is_evaluated_only_in_second_phase(synthetic_files,tmp_path):
    pytest.importorskip("torch")
    config = MultiExperimentConfig(train_observations=160,validation_observations=60,
                                   test_observations=60,reserve_last_obs=100,
                                   models=('torch_mlp','equal_weight','cash'),
                                   focus_model='torch_mlp',torch_epochs=3,
                                   feature_set='extended',spread_bps=2,
                                   torch_edge_candidates_bps=(0,5),
                                   freeze_final=True,tune_execution=True,
                                   validation_thresholds=(.01,.05),
                                   validation_rebalances=(1,4))
    research = tmp_path/'research'
    summary = run_multi_experiment(research,asset_paths=synthetic_files,config=config)
    plan = json.loads((research/'final_holdout_plan.json').read_text())
    assert summary['reserved_untested_observations'] == 100
    assert plan['holdout_start_index'] == plan['total_feature_observations'] - 100
    assert 'final_holdout_summary.json' not in [f.name for f in research.iterdir()]
    dest=tmp_path/'final'
    result=evaluate_final_holdout(research,dest,synthetic_files)
    assert set(result['models']) == {'frozen_torch_mlp','equal_weight','cash'}
    assert result['observations']==100
    assert (dest/'final_holdout_equity.png').exists()
    assert result['models']['cash']['net_return']==pytest.approx(0)
    with pytest.raises(FileExistsError):
        evaluate_final_holdout(research,dest,synthetic_files)


def test_hash_verification_rejects_modified_holdout_prices(synthetic_files,tmp_path):
    pytest.importorskip("torch")
    cfg = MultiExperimentConfig(train_observations=160,validation_observations=50,
                                test_observations=50,reserve_last_obs=80,
                                models=('torch_mlp','cash'),focus_model='torch_mlp',
                                freeze_final=True,torch_epochs=1)
    research=tmp_path/'study'
    run_multi_experiment(research,asset_paths=synthetic_files,config=cfg)
    prices=pd.read_csv(synthetic_files['SYN_BTC'])
    prices.loc[len(prices)-1, 'close'] *= 1.10
    prices.to_csv(synthetic_files['SYN_BTC'],index=False)
    with pytest.raises(ValueError,match='SHA256 mismatch'):
        evaluate_final_holdout(research,tmp_path/'final',synthetic_files)


def test_robustness_reports_seed_dispersion_without_cherry_picking(synthetic_files,tmp_path):
    cfg=MultiExperimentConfig(train_observations=160,validation_observations=50,
                              test_observations=50,models=('equal_weight','cash'),focus_model='cash')
    report=run_seed_robustness(tmp_path/'robust',asset_paths=synthetic_files,
                               config=cfg,seeds=(1,2))
    assert report['models']['equal_weight']['seeds']==2
    assert (tmp_path/'robust'/'seed_comparison.csv').exists()
    with pytest.raises(ValueError, match='unique'):
        run_seed_robustness(tmp_path/'bad',asset_paths=synthetic_files,
                            config=cfg,seeds=(1,1))


def test_later_reserved_prices_do_not_change_frozen_model(synthetic_files,tmp_path):
    pytest.importorskip("torch")
    from shutil import copyfile
    alternative = {}
    for name, file in synthetic_files.items():
        dest = tmp_path / f"alternative_{name}.csv"
        copyfile(file, dest)
        alternative[name] = dest
    # The final 25 candles are strictly within the reserved 80-observation
    # tail and may never influence model checkpoint/edge selection.
    df = pd.read_csv(alternative['SYN_BTC'])
    df.loc[len(df)-25:, 'close'] *= np.linspace(1.0, 1.5, 25)
    df.to_csv(alternative['SYN_BTC'],index=False)
    cfg = MultiExperimentConfig(train_observations=160, validation_observations=50,
                                test_observations=50, reserve_last_obs=80,
                                models=('torch_mlp','cash'),focus_model='torch_mlp',
                                freeze_final=True,torch_epochs=1,
                                torch_edge_candidates_bps=(0,10))
    path1, path2 = tmp_path/'one', tmp_path/'two'
    run_multi_experiment(path1, asset_paths=synthetic_files, config=cfg)
    run_multi_experiment(path2, asset_paths=alternative, config=cfg)
    with np.load(path1/'frozen_final_torch_mlp.npz') as a, np.load(path2/'frozen_final_torch_mlp.npz') as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    one = json.loads((path1/'final_holdout_plan.json').read_text())
    two = json.loads((path2/'final_holdout_plan.json').read_text())
    assert one['holdout_start_utc']==two['holdout_start_utc']
    assert one['source_sha256'] != two['source_sha256']
