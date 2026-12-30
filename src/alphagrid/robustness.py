"""Pre-specified multi-seed repeatability study: seeds are NOT new test markets."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import csv
import json

import numpy as np

from .multi_experiment import MultiExperimentConfig, run_multi_experiment


def run_seed_robustness(output: Path, *, asset_paths: dict[str, Path],
                        config: MultiExperimentConfig, seeds: tuple[int, ...]) -> dict:
    if not asset_paths:
        raise ValueError('Robustness requires explicit historical asset CSVs')
    if not seeds or len(set(seeds)) != len(seeds) or len(seeds) > 20:
        raise ValueError('Provide 1–20 unique training seeds')
    if config.freeze_final:
        raise ValueError('Freeze the final model separately; robustness runs are development experiments')
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Robustness output must be new or empty')
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in seeds:
        cfg = replace(config, seed=seed)
        result = run_multi_experiment(output / f'seed_{seed}', asset_paths=asset_paths, config=cfg)
        for name, metrics in result['models'].items():
            rows.append({'seed': seed, 'model': name,
                         'compounded_oos_return': metrics['compounded_oos_return'],
                         'average_30_day_equivalent_return': metrics['average_30_day_equivalent_return'],
                         'total_turnover': metrics['total_turnover'],
                         'folds': result['fold_count'],
                         'positive_fold_count': metrics['positive_fold_count']})
    with (output/'seed_comparison.csv').open('w',newline='',encoding='utf-8') as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    aggreg = {}
    for model in config.models:
        items = [r for r in rows if r['model'] == model]
        returns = np.array([r['compounded_oos_return'] for r in items],dtype=float)
        aggreg[model] = {'seeds': len(items),
                         'mean_compounded_return_across_seeds': float(returns.mean()),
                         'median_compounded_return_across_seeds': float(np.median(returns)),
                         'min_compounded_return_across_seeds': float(returns.min()),
                         'max_compounded_return_across_seeds': float(returns.max()),
                         'seeds_with_positive_compounded_return': int((returns > 0).sum()),
                         'mean_turnover_across_seeds': float(np.mean([r['total_turnover'] for r in items]))}
    summary = {'intent': 'REPEATABILITY STUDY — all seeds share the SAME chronological evaluation windows',
               'seeds': list(seeds), 'models': aggreg,
               'warning': ('Seed diversity is not market-period diversity. Do not choose the best seed on held-out data. '
                           'Use a frozen later historical holdout for any final performance assertion.')}
    (output/'seed_robustness_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary
