# AlphaGrid — Final Research Evaluation

## Research objective

Investigate whether machine-learning portfolio allocation
and dynamic risk supervision can improve historical
risk-adjusted outcomes across multiple cryptocurrency assets.

## Methodology

- Hourly historical OHLCV data from Binance public archives.
- Ten cryptocurrency assets.
- Chronological training and validation.
- Frozen model and execution configuration.
- 18,250 training observations.
- 1,499 validation observations.
- 4,320 reserved observations.
- Long-only portfolio with no leverage.
- One-bar delayed normal signal execution.
- Explicit transaction-cost assumptions.

## Final reserved evaluation

Period: 2025-07-04T23:00:00+00:00 to
2025-12-31T22:00:00+00:00.

Primary candidate: `mlp_dynamic_budget`.

| Strategy | Return (%) | 30-day equivalent (%) | Drawdown (%) | Exposure (%) | Final value ($) |
| --- | --- | --- | --- | --- | --- |
| mlp_dynamic_budget | -10.30 | -1.79 | 23.61 | 27.07 | 897.03 |
| mlp_original | -39.27 | -7.98 | 60.86 | 99.95 | 607.33 |
| mlp_fixed_budget | -19.13 | -3.48 | 35.10 | 44.86 | 808.74 |
| mlp_supervised | -38.51 | -7.78 | 59.78 | 87.71 | 614.91 |
| equal_original | -16.09 | -2.88 | 49.53 | 99.62 | 839.15 |
| equal_fixed_budget | -9.32 | -1.62 | 28.83 | 44.81 | 906.80 |
| equal_dynamic_budget | -5.35 | -0.91 | 20.81 | 29.37 | 946.49 |
| cash | 0.00 | 0.00 | 0.00 | 0.00 | 1000.00 |

![Historical equity comparison](holdout_equity.png)

## Findings

The primary candidate returned -10.30%
with a maximum drawdown of 23.61%.

Dynamic risk budgeting improved loss containment relative
to the unrestricted neural network. However, the primary
candidate lost money and underperformed the dynamically
risk-budgeted equal-weight benchmark.

## Limitations

- Historical simulation rather than actual trading.
- Fixed transaction-cost and execution assumptions.
- No guarantee of executable prices or liquidity.
- Potential asset-selection and survivorship bias.
- Repeated research on development periods.
- A single reserved evaluation period.
- No independently established persistent market alpha.

The reserved period must not be reused as an untouched
test after further strategy tuning.

## Conclusion

AlphaGrid demonstrates reproducible quantitative research
infrastructure and experimental risk management. It does
not establish a reliably profitable trading system.
