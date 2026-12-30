"""Two-phase, frozen, single-evaluation research holdout for PyTorch MLP.

Phase 1 (portfolio --freeze-final): fit on pre-holdout train/validation
only; store model state as numeric NPZ, the exact CSV hashes and an
execution plan. No holdout outcomes are calculated or reported.

Phase 2 (evaluate-holdout): verify the hashes and saved model; evaluate
on the reserved, future period without fitting or parameter searches.

Manual discipline matters: a researcher can rerun Phase 2, but subsequent
changes informed by its returns invalidate the period as an untouched test.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .portfolio import align_assets, backtest_portfolio, make_multi_dataset
from .strategies import equal_weight, cash
from .torch_models import TorchForecaster, fit_torch_forecaster


def _hash(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _select_validation_execution(model, validation, cfg):
    """Choose execution settings using ONLY the preceding validation window."""
    chosen = (cfg.threshold, cfg.rebalance_every)
    if not cfg.tune_execution:
        return chosen
    best_score = -float('inf')
    signals = model.positions(validation.features)
    for threshold in cfg.validation_thresholds:
        for bars in cfg.validation_rebalances:
            result = backtest_portfolio(
                signals, validation.next_returns,
                fee_bps=cfg.fee_bps, slippage_bps=cfg.slippage_bps,
                spread_bps=cfg.spread_bps, threshold=threshold,
                rebalance_every=bars, max_exposure=cfg.max_exposure,
                frequency=cfg.frequency)
            score = (float(np.clip(result.sharpe, -8, 8)) - 2 * result.max_drawdown
                     - cfg.turnover_penalty * 100 * result.turnover / len(validation.timestamp))
            if score > best_score:
                best_score, chosen = score, (float(threshold), int(bars))
    return chosen


def freeze_final_model(output: Path, cfg, data, hashes: dict, prices: pd.DataFrame,
                       *, data_source: str) -> dict:
    """Fit the focus MLP on pre-reservation data and persist numeric weights."""
    if not hashes:
        raise ValueError("Final holdout must use real user-supplied CSV asset files")
    cut = len(data.next_returns) - cfg.reserve_last_obs
    if cut < cfg.validation_observations + 32:
        raise ValueError("Insufficient pre-reservation training observations")
    # One purged label on both sides of the validation split. The last
    # validation label never reaches into the reserved future period.
    train = data.window(0, cut - cfg.validation_observations - 1)
    validation = data.window(cut - cfg.validation_observations, cut - 1)
    model, info = fit_torch_forecaster(
        train, validation, seed=cfg.seed, epochs=cfg.torch_epochs,
        fee_bps=cfg.fee_bps, slippage_bps=cfg.slippage_bps, spread_bps=cfg.spread_bps,
        threshold=cfg.threshold, max_exposure=cfg.max_exposure,
        rebalance_every=cfg.rebalance_every, turnover_penalty=cfg.turnover_penalty,
        edge_candidates=cfg.torch_edge_candidates_bps)
    selected_threshold, selected_rebalance = _select_validation_execution(model, validation, cfg)
    artifact = output / 'frozen_final_torch_mlp.npz'
    tensors = {f'layer_{k}': value.detach().cpu().numpy() for k, value in model.network.state_dict().items()}
    np.savez_compressed(artifact, **tensors, feature_mean=model.feature_mean,
                        feature_std=model.feature_std)
    plan = {
        'schema_version': 1,
        'intent': 'FROZEN PRIOR TO FINAL HOLDOUT EVALUATION, not a live strategy',
        'data_source': data_source,
        'source_sha256': hashes,
        'assets': list(data.assets),
        'frequency': cfg.frequency,
        'feature_set': cfg.feature_set,
        'total_feature_observations': len(data.next_returns),
        'reserved_observations': cfg.reserve_last_obs,
        'holdout_start_index': cut,
        'holdout_start_utc': pd.Timestamp(data.timestamp[cut]).isoformat(),
        'holdout_end_utc': pd.Timestamp(data.timestamp[-1]).isoformat(),
        'train_observations': len(train.timestamp),
        'validation_observations': len(validation.timestamp),
        'model': 'torch_mlp',
        'model_artifact': artifact.name,
        'model_sha256': _hash(artifact),
        'hidden_units': int(model.network[0].out_features),
        'min_edge_bps_selected_on_validation': float(model.minimum_edge_bps),
        'threshold_selected_on_validation': selected_threshold,
        'rebalance_bars_selected_on_validation': selected_rebalance,
        'fees': {'fee_bps': cfg.fee_bps, 'slippage_bps': cfg.slippage_bps, 'spread_bps': cfg.spread_bps},
        'max_exposure': cfg.max_exposure,
        'currency': cfg.currency,
        'capital': cfg.starting_capital,
        'selection_info': info,
        'warning': ('Holdout results NOT evaluated or included in this plan. '
                    'Make the plan immutable before evaluating. Any later tuning based on holdout outcomes '
                    'would destroy its untouched status.'),
    }
    (output / 'final_holdout_plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    return plan


def _load_frozen_model(path: Path, plan: dict, n_assets: int, n_features: int):
    import torch
    if _hash(path) != plan['model_sha256']:
        raise ValueError('Frozen model hash mismatch; abort evaluation')
    hidden = plan['hidden_units']
    network = torch.nn.Sequential(torch.nn.Linear(n_assets * n_features, hidden),
                                  torch.nn.Tanh(), torch.nn.Linear(hidden, n_assets))
    with np.load(path, allow_pickle=False) as saved:
        state = network.state_dict()
        for key in state:
            name = f'layer_{key}'
            if name not in saved or tuple(saved[name].shape) != tuple(state[key].shape):
                raise ValueError('Frozen model layer mismatch; abort evaluation')
            state[key] = torch.as_tensor(saved[name], dtype=torch.float32).clone()
        network.load_state_dict(state)
        norm_mean, norm_std = saved['feature_mean'].copy(), saved['feature_std'].copy()
    if norm_mean.shape != (n_assets*n_features,) or norm_std.shape != norm_mean.shape:
        raise ValueError('Invalid saved feature normalisation')
    if not np.isfinite(norm_mean).all() or not np.isfinite(norm_std).all() or (norm_std <= 0).any():
        raise ValueError('Invalid feature scaler')
    return TorchForecaster(network, norm_mean, norm_std, n_assets,
                           minimum_edge_bps=plan['min_edge_bps_selected_on_validation'])


def evaluate_final_holdout(research_output: Path, output: Path,
                           asset_paths: dict[str, Path]) -> dict:
    """One explicitly requested, frozen-weights evaluation on reserved prices."""
    research_output, output = Path(research_output), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Final holdout output directory must be new or empty')
    plan_path = research_output / 'final_holdout_plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if plan.get('schema_version') != 1 or plan.get('model') != 'torch_mlp':
        raise ValueError('Unrecognised frozen final-holdout plan')
    if set(asset_paths) != set(plan['assets']):
        raise ValueError('Asset symbols do not match the frozen plan')
    for asset in plan['assets']:
        if _hash(asset_paths[asset]) != plan['source_sha256'][asset]:
            raise ValueError(f'Data SHA256 mismatch for {asset}; cannot evaluate a changed data file')
    ordered = {symbol: asset_paths[symbol] for symbol in plan['assets']}
    prices = align_assets(ordered, frequency=plan['frequency'])
    data = make_multi_dataset(prices, frequency=plan['frequency'], feature_set=plan['feature_set'])
    cut = plan['holdout_start_index']
    if (len(data.next_returns) != plan['total_feature_observations'] or
            len(data.next_returns) - cut != plan['reserved_observations'] or
            pd.Timestamp(data.timestamp[cut]).isoformat() != plan['holdout_start_utc']):
        raise ValueError('Data chronology differs from the frozen plan')
    model = _load_frozen_model(research_output / plan['model_artifact'], plan,
                               len(data.assets), data.features.shape[-1])
    holdout = data.window(cut, len(data.next_returns))
    policies = {
        'frozen_torch_mlp': model.positions(holdout.features),
        'equal_weight': equal_weight(holdout),
        'cash': cash(holdout),
    }
    results = {}
    curves = {}
    months = (720 if plan['frequency'] == 'hourly' else 21) / len(holdout.timestamp)
    for name, targets in policies.items():
        simulation = backtest_portfolio(
            targets, holdout.next_returns, fee_bps=plan['fees']['fee_bps'],
            slippage_bps=plan['fees']['slippage_bps'], spread_bps=plan['fees']['spread_bps'],
            threshold=plan['threshold_selected_on_validation'],
            rebalance_every=plan['rebalance_bars_selected_on_validation'],
            max_exposure=plan['max_exposure'], frequency=plan['frequency'])
        # Zero cost on the same targets and unchanged execution rules.
        gross = backtest_portfolio(targets, holdout.next_returns, fee_bps=0,
                                   slippage_bps=0, spread_bps=0,
                                   threshold=plan['threshold_selected_on_validation'],
                                   rebalance_every=plan['rebalance_bars_selected_on_validation'],
                                   max_exposure=plan['max_exposure'], frequency=plan['frequency'])
        results[name] = {
            'net_return': simulation.total_return,
            'zero_cost_same_decisions_return': gross.total_return,
            'gross_minus_net_pp': (gross.total_return - simulation.total_return)*100,
            'net_30_day_historical_equivalent': (1+simulation.total_return)**months - 1,
            'hypothetical_net_profit': simulation.total_return*plan['capital'],
            'turnover': simulation.turnover, 'rebalancing_events': simulation.trades,
            'max_drawdown': simulation.max_drawdown,
            'annualised_sharpe_very_unstable': simulation.sharpe,
        }
        curves[name] = simulation.equity
    report = {
        'label': 'ONE FINAL RESERVED HISTORICAL HOLDOUT — NOT A FORECAST',
        'assets': list(data.assets), 'frequency': plan['frequency'],
        'start_utc': pd.Timestamp(holdout.timestamp[0]).isoformat(),
        'end_utc': pd.Timestamp(holdout.timestamp[-1]).isoformat(),
        'observations': len(holdout.timestamp),
        'source_sha256': plan['source_sha256'],
        'frozen_model_sha256': plan['model_sha256'],
        'selected_execution_before_holdout': {
            'threshold': plan['threshold_selected_on_validation'],
            'rebalance_every': plan['rebalance_bars_selected_on_validation'],
            'min_edge_bps': plan['min_edge_bps_selected_on_validation'],
            'fee_bps': plan['fees']['fee_bps'],
            'spread_bps': plan['fees']['spread_bps'],
            'slippage_bps': plan['fees']['slippage_bps'],
        },
        'starting_capital': plan['capital'], 'currency': plan['currency'],
        'models': results,
        'warning': ('Only a single, historical reserved test; do not retune and report this period again '
                    'as independent. No live trading, bid/ask quotes, taxes, liquidity or execution guarantees. '
                    'Returns do not establish a profitable strategy.'),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / 'final_holdout_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9,5))
    for name, curve in curves.items():
        ax.plot(np.arange(len(curve)), curve, label=name)
    ax.set(title='Frozen final historical holdout — not a forecast',
           xlabel='Holdout observations', ylabel='Hypothetical portfolio multiple')
    ax.legend(fontsize='small'); ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(output/'final_holdout_equity.png', dpi=140);plt.close(fig)
    return report
