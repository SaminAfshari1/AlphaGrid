# Development history

AlphaGrid initially aimed to explore whether learning algorithms could improve their own trading policies. The first design considered a distributed population of neural models, evolutionary optimisation, gradient-based adaptation and both long and short trading. The later research rebuild deliberately reduced the scope. Before adding more complex learning or leverage, it was necessary to determine whether the historical results and simulator could be trusted.

The following account distinguishes between experimental findings which influenced later work and the final reserved evaluation. Version labels describe research iterations; not every historical intermediate file is retained.

## Establishing a research environment (v0.1–v0.7)

The first implementation used a small evolutionary neural policy and synthetic prices. Historical import and baseline strategies were then added, including an early Kraken Bitcoin dataset. Walk-forward experiments, repeated seeds and explicit trading costs made it possible to compare model decisions under more meaningful conditions.

The portfolio experiment eventually supported simultaneous allocations across Bitcoin and Ethereum, supervised PyTorch learning and a basic policy-gradient method. The v0.7 experiment used six 1,500-hour test folds and included explicit fee, spread and slippage assumptions. Its MLP produced +19.60% compounded return; equal weight produced +20.15% and inverse volatility +19.65%.

The neural strategy was invested in only around 13.27% of its capital on average. A diagnostic passive comparator constructed using the realised average exposure of each fold returned +19.64%, with less average fold drawdown. Because the comparator used retrospectively measured exposure, it was a diagnostic rather than an investable rule. This was an early indication that high apparent performance per unit of capital did not necessarily prove that asset selection was superior.

## Forecasting and adaptive policies (v0.8–v0.10)

Multi-horizon forecasting and gradient-boosted decision trees were introduced to test alternative ways of predicting returns. The multi-horizon BTC/ETH experiment returned +1.23%; the boosted model +13.51%. Neither surpassed the original MLP on that development sample.

A market-regime strategy was constructed from trailing market trends. Combining it with the MLP gave an exploratory +26.67% compounded return. An adaptive controller, which adjusted the mixture according to recent risk-adjusted shadow performance, produced +37.76%. The equivalent on an earlier BTC/ETH development experiment was +5.79%, compared with -8.52% for the MLP. These repeated retrospective experiments motivated further study but did not establish an out-of-sample trading edge.

## Expanding the opportunity set (v0.12–v0.16)

The asset universe expanded to ten cryptocurrencies. The motivation was to provide more relative investment opportunities, rather than to assume that adding assets increases returns. In fact, correlations between cryptocurrencies can remain high during market stress.

Price-only ten-asset development results included +48.30% for equal weight, +37.72% for the boosted model and -3.02% for the MLP. Attempts to retain only the strongest predicted assets frequently increased concentration and did not reliably improve results. The controller combining MLP, boosting, market regime and cash achieved +38.77% during one exploratory replay.

Cross-sectional attention was introduced to model relationships between assets. A later ensemble search with a reduced execution threshold gave an encouraging exploratory result of +68.70%. However, using validation to choose group, threshold and cadence resulted in only +29.61% for the adaptive multi-strategy approach. This illustrates how selecting the best configuration after viewing test results can produce an overly optimistic impression.

## Feature expansion and specialist validation (v0.17.6)

The price-only dataset was replaced by a richer OHLCV and trading-activity dataset, with up to 40 features per asset. Models using these inputs were compared and combined in a specialised controller. The reconstructed project reproduced the following six-fold results, subject to minor numerical variation in neural training:

| Strategy | Compounded development return |
|---|---:|
| MLP | +53.69% |
| Equal weight | +48.29% |
| Cross-sectional attention | +17.46% |
| Specialised controller | +12.42% |
| Gradient boosting | -46.49% |
| Cash | 0.00% |

The specialised controller's average risky exposure was only 4.33%, and its worst individual fold drawdown was about 4.78%. Its lower return and lower drawdown therefore needed to be interpreted together. The full MLP, meanwhile, experienced substantially larger drawdowns. The richer features did not improve every model, particularly boosting.

## Earlier-market reconstruction and failure attribution (v0.18)

The older historical archive could not be joined into a single hourly series without filling gaps. Instead, the v0.18 data preparation recovered continuous segments. An earlier ten-asset experiment, tested across three folds, returned -11.09% for the specialised controller and +26.08% for the MLP.

Much of the specialist's loss occurred during November 2022. A weekly cadence left it exposed between scheduled trading decisions, despite holding cash for much of the remainder of the fold. Replaying the same targets without transaction costs did not resolve the loss. This motivated an independent risk supervisor capable of intervening between ordinary rebalances.

## Emergency exit and recovery (v0.18.2–v0.18.6)

The exit-only supervisor reduced the earlier specialist loss from -11.09% to -3.98%, while its worst fold drawdown fell from 16.65% to 9.34%. The recent development replay improved from +12.42% to +16.33%. These are results on existing development traces.

Automatic re-entry was less successful on the historical replays despite improving a synthetic rapid-recovery scenario. Confirmed recovery subsequently used fresh signals and a stricter state machine. It reduced the earlier-period loss to -2.47%, but recent development return declined to +7.76%.

Synthetic stress tests were valuable because they exposed conflicting requirements. A mechanism that protects against false recovery may miss a real rebound; a mechanism that returns quickly to the market may be vulnerable to a second decline. No single variant performed best in every scenario.

## Capital utilisation and dynamic sizing (v0.19)

Increasing model allocation by a fixed multiplier did little to improve the specialist on development data while considerably increasing drawdowns. Instead, a covariance-based sizing policy was designed to adjust proposed capital usage according to historical portfolio risk.

The MLP dynamic-budget candidate returned +15.47% in the recent development folds and +10.36% in the older folds, with worst fold drawdowns of 14.44% and 9.52% respectively. The unrestricted MLP delivered higher development returns but at substantially greater risk. The risk-constrained strategy was chosen as the primary final research candidate before evaluating the reserved returns.

## Frozen evaluation and research release (v0.20–v1.0)

The model and evaluation settings were frozen and their hashes recorded. The final primary strategy lost 10.30% over the reserved 180-day historical period. The unrestricted MLP lost 39.27%, unrestricted equal weight lost 16.09%, and risk-budgeted equal weight lost 5.35%.

The final result contradicts the idea that the development gains alone establish profitability. The release therefore documents a functioning research framework and a negative primary result, rather than a profitable investment system. The useful achievement is a more rigorous infrastructure through which future ideas can be tested. The [roadmap](ROADMAP.md) describes the proposed next research programme.
