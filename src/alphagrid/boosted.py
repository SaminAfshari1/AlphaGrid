"""Delayed return forecasting with histogram gradient boosting."""
import numpy as np
from .portfolio import backtest_portfolio

class BoostedPolicy:
    def __init__(self, models, edge):
        self.models, self.edge = models, edge

    def positions(self, features):
        x = features.reshape(len(features), -1)
        pred = np.column_stack([m.predict(x) for m in self.models])
        positive = np.maximum(pred - self.edge / 100, 0)
        return positive / np.maximum(positive.sum(axis=1, keepdims=True), .10)


def fit_boosted(train, validation, config, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits
    x = train.features[:-1].reshape(len(train.features)-1, -1)
    y = train.next_returns[1:] * 100
    best, score_best, info = None, -np.inf, None
    with threadpool_limits(limits=1):
        for leaves in (7, 15):
            models = [HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=leaves,
                       learning_rate=.05, min_samples_leaf=100, l2_regularization=1.,
                       early_stopping=False, random_state=seed).fit(x, y[:,j])
                      for j in range(y.shape[1])]
            for edge in config.torch_edge_candidates_bps:
                policy = BoostedPolicy(models, edge)
                target = policy.positions(validation.features)
                for threshold in (config.validation_thresholds if config.tune_execution else (config.threshold,)):
                    for cadence in (config.validation_rebalances if config.tune_execution else (config.rebalance_every,)):
                        r = backtest_portfolio(target, validation.next_returns,
                            fee_bps=config.fee_bps, spread_bps=config.spread_bps,
                            slippage_bps=config.slippage_bps, threshold=threshold,
                            rebalance_every=cadence, max_exposure=config.max_exposure,
                            frequency=config.frequency)
                        score = float(np.clip(r.sharpe,-8,8)-2*r.max_drawdown-config.turnover_penalty*100*r.turnover/len(target))
                        if score > score_best:
                            best, score_best = policy, score
                            info = {'boosted_leaves':leaves,'boosted_edge_bps':edge,'boosted_validation_fitness':score}
    return best, info
