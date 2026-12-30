# Research methodology

## Data and chronological evaluation

Financial returns are dependent over time; random train/test shuffling would allow observations from later market conditions to influence earlier decisions. AlphaGrid instead uses ordered training, validation and testing intervals. Training estimates learnable parameters. Validation selects settings and checkpoints. Testing measures the performance of the resulting strategy on later observations.

The principal dataset contains ten Binance spot markets, each with 24,144 hourly candles from April 2023 through December 2025. OHLCV describes the open, high, low, close and traded volume. Additional trading activity is used where available. Candles are aligned to a common UTC history and checked for duplicates, timestamp precision, gaps and valid prices. With advanced features, 24,071 aligned observations remain after the initial history and final target are accounted for.

Earlier archives contained incomplete hours and irregular candle durations. Instead of assuming that missing observations had zero returns, the historical recovery experiment divided the valid intersection of markets into continuous segments. The earlier ten-market study covers a different market environment, with three test folds between August 2022 and February 2023. It should not be interpreted as a study of uninterrupted falling prices.

The main development configuration used 8,000 training observations, 1,500 validation observations and 1,500 test observations, producing six chronological future test folds. Training expands through time in the walk-forward design. The last 4,320 observations were reserved from these experiments. Validation considered execution thresholds, rebalance cadences and forecast edge thresholds. Test outcomes were repeatedly examined in later development, so they are properly regarded as development evidence, not independent final evidence.

## The decision timeline

At time t, a completed candle is available. Signals at t use the history available at that point. The base execution model applies the signal one complete bar later and evaluates the return after execution:

```text
close[t]       observe the market and form a target
close[t+1]     eligible execution of that target
close[t+2]     value of the resulting holding after one return interval
```

The stored next-return array describes close-to-next-close returns. This is why the backtester applies signal[t-1] to next_returns[t], and why label alignment must be checked when changing forecasting horizons. Rolling features must use only available data; rolling scores derived from realised strategy returns must be lagged. Training and validation boundaries must also exclude targets extending across the next partition.

No claim is made that candle closes are directly attainable live prices. The delayed execution and fixed costs are a deliberate simulation assumption.

## Accounting

Suppose the portfolio holds risky weights w and the assets realise a vector of returns r. Before trading costs, portfolio return is the dot product w·r. The balance remains in cash, which earns zero in this model. Following price changes, portfolio weights drift. Therefore, the next rebalance is calculated relative to the changed holdings, not relative to the previous target.

A rebalance is normally permitted at a fixed cadence. Per-asset differences smaller than the weight threshold can be ignored. Thresholds refer to fractions of portfolio capital, not percentage changes in the asset price. The simulator uses a cost estimate of 10 basis points for the fee, 2 for spread and 5 for slippage: 17 basis points per unit of traded risky notional. One basis point is 0.01 percentage points.

To keep the accounting self-financing, the simulator solves for the post-cost wealth ratio q:

```text
q = 1 - cost_rate * sum(abs(q * new_weight - previous_weight))
wealth_factor = q * (1 + dot(new_weight, asset_return))
```

This avoids implicitly spending money which has already been deducted as trading costs. The execution engine does not model order-book fills, partial fills, liquidity impact, capital taxes or different quote-currency conversion costs. Dollar figures are hypothetical capital values using common USDT-quoted market returns.

## Risk experiments

The independent risk supervisor was motivated by a period where weekly rebalancing left a position exposed during a fast sell-off. It examines the return of the broad market over completed preceding hourly intervals. The exit-only candidate uses an 8% trailing 24-hour decline trigger and scales requested exposure towards a 10% emergency cap. This overrides the normal rebalance schedule when applicable. It is reactive and cannot prevent the loss that has already occurred. Drift and execution rules may also move exposures away from their requested caps.

A recovery mechanism was studied separately because leaving the market after a decline can cause a strategy to miss a rebound. The versions differ in confirmation requirements and in whether re-entry uses fresh signals. Stress tests include rapid and gradual rebounds, prolonged declines, false recoveries and signal reversal. They are hypothetical paths useful for checking behaviour, not additional evidence of market profits.

The later risk budget estimates covariance from the previous 168 hourly returns. Portfolio volatility is estimated as the square root of w-transpose times the covariance matrix times w, annualised using 8,760 hourly periods. The budget scales down targets if their implied volatility or proposed exposure is too high. The candidate uses a 20% annualised target, a 50% maximum proposed exposure and a reduced warm-up cap. These are research parameters, not guaranteed risk limits.

## Performance measures

- **Compounded return:** multiply the successive wealth factors and subtract one.
- **30-day equivalent:** for R total compound return over d days, calculate (1+R) raised to the power 30/d, minus one. The CLI's average fold-level equivalent differs from this geometric aggregate when fold returns vary.
- **Maximum drawdown:** the greatest proportional decline from an earlier portfolio-equity peak. The worst individual fold drawdown can differ from the drawdown of chained fold equity.
- **Sharpe ratio:** mean net hourly return divided by its standard deviation, annualised using the square root of 8,760. The simulation uses a zero risk-free rate; this statistic is particularly unstable over short and dependent samples.
- **Turnover:** the sum of traded risky notional fractions. Trade events are rebalance events, not necessarily the number of separate exchange orders.

Multiplying the returns of independently restarted folds gives a hypothetical chained performance figure; it does not imply that one continuously managed live account held its positions across fold boundaries.

## Frozen final historical evaluation

A primary model and risk-overlay policy were specified before assessing the reserved period. A record of training and validation boundaries, model artefact and source/data hashes was saved. The holdout comprises 4,320 hourly observations from 4 July 2025 at 23:00 UTC through 31 December 2025 at 22:00 UTC. The final train and validation windows contain 18,250 and 1,499 observations, with boundary observations excluded where required to align labels.

The primary strategy lost 10.30% with a 23.61% maximum drawdown. It reduced losses relative to the unrestricted MLP but did not beat the dynamic-budget equal-weight benchmark (-5.35%). This unsuccessful final result is retained. A strategy modified in response to this outcome cannot claim a new independent test on the same dates.

## Remaining sources of uncertainty

The selected asset universe is retrospective and does not eliminate survivorship or selection bias. The data comes from one venue and historical regimes may not resemble future regimes. Parameters and models were researched repeatedly on development folds, creating selection pressure. The six-fold recent development sample and three-fold earlier sample provide limited evidence for persistent alpha. A convincing next study should pre-register a small comparison family, use fresh reserved data, report transaction cost sensitivity and quantify uncertainty using dependence-aware statistics.
