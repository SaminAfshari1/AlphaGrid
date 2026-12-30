import json
from pathlib import Path

import pytest

from alphagrid.data import synthetic_prices
from alphagrid.walkforward import WalkForwardConfig, run_walkforward


def test_walkforward_disjoint_future_windows_and_artifacts(tmp_path):
    data = tmp_path / 'prices.csv'
    synthetic_prices(seed=9, periods=1200).to_csv(data, index=False)
    config = WalkForwardConfig(train_observations=240,validation_observations=120,
                               test_observations=120,population=4,generations=2)
    result = run_walkforward(data,tmp_path/'walkforward',config=config)
    assert result['fold_count'] == 6
    assert result['out_of_sample_observations'] == 720
    rows = result['fold_returns']
    assert [row['test_n'] for row in rows] == [120] * 6
    assert all(rows[i]['test_end_utc'] < rows[i+1]['test_start_utc'] for i in range(5))
    assert [row['train_n'] for row in rows] == [240,360,480,600,720,840]
    assert json.loads((tmp_path/'walkforward'/'walkforward_summary.json').read_text()) == result
    assert (tmp_path/'walkforward'/'walkforward_folds.csv').exists()
    assert (tmp_path/'walkforward'/'walkforward_folds.png').exists()
    with pytest.raises(FileExistsError):
        run_walkforward(data,tmp_path/'walkforward',config=config)


def test_walkforward_rejects_too_short_data(tmp_path):
    data = tmp_path / 'prices.csv'
    synthetic_prices(periods=180).to_csv(data, index=False)
    with pytest.raises(ValueError, match='download more months'):
        run_walkforward(data,tmp_path/'wf',config=WalkForwardConfig(
            train_observations=100,validation_observations=60,test_observations=60,population=4,generations=1))


def test_invalid_windows():
    with pytest.raises(ValueError):
        WalkForwardConfig(train_observations=0).validate()
