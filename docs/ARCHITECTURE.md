# System architecture

## 1. Design objective

A trading system is often described as a model that predicts the next price. This is only one part of the problem. For AlphaGrid, I wanted to separate the question of what might happen in the market from the questions of how much capital should be exposed, how an allocation should be executed and whether the resulting strategy is actually useful. This separation also makes it easier to investigate a failure: a loss can originate from a forecasting error, inappropriate sizing, slow execution or transaction costs.

The current framework operates entirely on historical data. The stages communicate through numerical arrays representing observations, asset features, target weights and subsequent returns. No component is required to contact an exchange to make a simulated allocation.

## 2. Data layer

`data.py`, `binance.py`, `kraken.py` and `portfolio.py` handle ingestion and alignment. An hourly historical dataset must have ordered UTC timestamps, finite positive prices and a continuous hourly index. Duplicate timestamps and missing observations are not silently filled. When combining assets, the simulator uses a common timestamp intersection and verifies that the resulting time series is continuous.

The Binance importer handles public monthly spot archives, including the change from millisecond to microsecond timestamps in 2025. The older historical recovery work identifies continuous segments rather than joining incompatible periods together. The full OHLCV format also preserves quote volume, trade count and taker-buy activity, not just the closing price.

A `MultiAssetData` object contains:

- `timestamp`: the chronological index;
- `features`: a three-dimensional array of observations, assets and features;
- `next_returns`: the subsequent close-to-close returns for each asset;
- `assets` and `frequency`: the ordered market universe and observation frequency.

The feature and return arrays have related indices, but they have different meanings. A feature at time t can only describe information available by close t. The corresponding return is a future label, not information that a prediction at time t is permitted to use. The portfolio simulator deliberately delays the normal signal by a complete bar.

## 3. Feature engineering

The first model used four price features: returns over one, three and twelve observations, and twelve-observation trailing volatility. The extended representation adds 24- and 72-bar returns, 48-bar volatility, price deviation from a trailing 24-bar average and 24-bar relative strength.

The advanced representation contains 40 features per asset. Its purpose is to expose different aspects of market activity rather than repeatedly provide the model with the absolute price. The additional information includes relative volume, candle range and body, wick lengths, buy-side imbalance, trade-count and trade-size proxies, and relative return and momentum. A group of features describes the wider market, such as its breadth, dispersion and aggregate volatility.

`advanced_features.py` implements these transformations with trailing windows and cross-sectional calculations at the current timestamp. In the ten-asset study, one timestamp is a 10 by 40 feature matrix. The MLP flattens it into 400 inputs, whereas the cross-sectional network retains the asset dimension.

A 72-bar lookback and the requirement for a subsequent return reduce 24,144 aligned hourly candles to 24,071 usable supervised observations. The number of rows across ten CSV files is much larger, but those rows are aligned and are not ten independent time series of training examples.

## 4. Learning and strategy layer

The framework exposes a common idea of a policy: given information available to it, a policy returns target portfolio allocations. These allocations are not observed trades and are not necessarily fully invested. Converting forecasts to weights and then applying execution constraints are separate steps.

There are three broad categories of policy:

1. Learned policies, including the evolutionary NumPy network, supervised MLP, reinforcement-learning baseline, boosted trees, cross-sectional attention and multi-horizon model.
2. Conventional baselines such as equal weights, momentum, inverse volatility and cash.
3. Adaptive strategies that combine the proposed allocations from other policies using recent shadow performance.

The adaptive controllers use historical strategy outcomes and a cash alternative. A controller can therefore avoid exposure when recent evidence is poor, rather than being forced to select a risky asset at every timestamp. These are numerical specialist strategies; the term agent describes their independent allocation proposals, not an autonomous conversational system. See [Models and algorithms](MODELS.md) for their mathematical details.

## 5. Risk and portfolio allocation

The raw prediction is not necessarily the right investment size. The dynamic-budget experiment estimates portfolio variance using the covariance matrix of the preceding 168 hourly returns. It reduces the raw weights when estimated portfolio volatility exceeds its experimental 20% annualised target and limits the requested risky target exposure to 50%. During the initial history warm-up it uses a 25% target cap. The target limit is not a hard guarantee about executed exposure after price drift or a skipped rebalance.

Risk supervision was developed separately after attribution of a large November 2022 loss. The emergency-only prototype can reduce exposure following a sufficiently adverse 24-hour market movement, without waiting for the next normal rebalance. Subsequent prototypes explored re-entry after a crash, then required sustained recovery confirmation and fresh signals. These controllers are experimental overlays, not all active simultaneously. The frozen primary candidate uses the v0.18.2 emergency-only supervisor, not the confirmed-recovery prototype.

## 6. Execution layer

`portfolio.py` implements the main long-only simulator. It maintains cash and risky weights after each price movement, calculates eligible rebalances, compares requested and existing weights, and solves the post-cost portfolio value before applying the next return. The simulator stops invalid allocations rather than accepting negative weights or leverage.

The regular strategy signal at close t is executed at close t+1 if the configured rebalance rule allows it. The position then earns the return from t+1 to t+2. Emergency supervision is an explicitly separate execution assumption based on completed observations. It can override the scheduled rebalance; it is still a candle-level simulation, not evidence of a real achievable fill at the boundary.

The engine reports net returns, gross returns, executed risky weights, turnover and costs by bar, cumulative equity, drawdown and annualised Sharpe. These outputs are used by the selection and audit routines rather than deriving trading performance from prediction error alone.

## 7. Experiment and reporting layer

`multi_experiment.py` is the main orchestrator. It loads the data, prepares expanding chronological windows, fits policies on earlier observations, selects settings on validation and evaluates subsequent folds. It saves numerical decision traces together with the relevant execution configuration so that separate diagnostics can replay the same decisions. `diagnostics.py` and `robustness.py` support additional cost and repeatability analyses.

`final_holdout.py` implements the separate model-freezing and evaluation mechanism for the MLP. The final research experiments extend it with the dynamic risk budget and predeclared comparators. The model weights are saved as numerical arrays rather than relying on a Python pickle. Source and data hashes make accidental changes detectable between the freeze and evaluation stages.

## 8. Repository map

| Location | Main role |
|---|---|
| `src/alphagrid/features.py`, `advanced_features.py` | Feature representations |
| `src/alphagrid/policy.py`, `evolution.py` | Original evolutionary neural research |
| `src/alphagrid/torch_models.py`, `policy_gradient.py`, `boosted.py`, `multi_horizon.py`, `cross_sectional.py` | Learned strategies |
| `src/alphagrid/adaptive.py`, `multi_agent.py`, `specialised.py`, `strategies.py` | Allocation and comparator strategies |
| `src/alphagrid/portfolio.py` | Main execution and accounting simulator |
| `src/alphagrid/multi_experiment.py`, `final_holdout.py` | Research protocol |
| `experiments/` | Historical research extensions, including risk experiments and final evaluation |
| `tests/` | Automated verification of data, policies and accounting behaviour |
| `docs/v1_research/` | Publication-safe aggregate results |

The current release is deliberately simpler than a live trading system. Distributed execution, a leveraged derivatives account and exchange-facing order management belong to future development (see [Roadmap](ROADMAP.md)). Keeping these components separate protects the existing long-only research baseline.
