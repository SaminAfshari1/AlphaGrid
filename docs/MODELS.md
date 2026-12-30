# Models and learning algorithms

The main problem in AlphaGrid is not simply to predict whether the price of Bitcoin will rise. At each decision point the system must determine whether the available evidence justifies investing, which markets to allocate capital to, and how much capital to leave uninvested. The models represent different ways of approaching this problem.

## From forecasts to weights

For ten assets the model eventually produces ten non-negative target weights. A weight of 0.2 corresponds to a proposed allocation of 20% of the portfolio to that asset. Any remaining weight represents cash. The total risky allocation is at most one. A model can therefore produce an entirely cash-based portfolio without needing to predict a positive return from cash itself.

## Evolutionary neural policy

Early experiments used small NumPy neural networks as policies. A policy maps market features directly to a proposed exposure. Instead of calculating gradients, a population of parameter vectors is evaluated, selected and mutated. Individuals that perform well according to the training objective are more likely to contribute to the next generation.

This offers a way to optimise decisions even when the objective includes discrete or non-differentiable elements such as rebalance thresholds. The disadvantage is that evaluating many candidates on historical trajectories can be computationally expensive and can easily select policies which fit noise in the training data. The evolutionary framework in the current library is a starting point rather than the original distributed Lamarckian system.

## Multi-layer perceptron (MLP)

A multi-layer perceptron is a neural network consisting of successive layers of connected units. For the ten-asset advanced-feature experiment, the input contains 400 values (40 features for each market). A hidden layer of 32 units applies a tanh activation, and the output layer has ten values representing forecasts, one for each asset.

The network calculates a weighted combination of the input, applies a non-linear transformation and passes the result to the output layer. During training, the loss measures the discrepancy between predicted and realised percentage returns, with a turnover-related penalty. Backpropagation calculates how changes in the network parameters affect this loss. Adam uses these gradients to update the parameters. Features are normalised using training-window statistics rather than information from the future test period.

A positive predicted return does not necessarily justify trading. The model subtracts a minimum forecast edge, chosen on validation data, and maps positive remaining scores to long-only weights. Negative scores do not create short positions in this release. The normalisation also permits the sum of weights to remain below one when the signals are weak.

## Policy gradients

The REINFORCE experiment considers the next action as a probabilistic choice between cash and a fully invested position in one of the assets. The model learns by adjusting the probability of actions according to the rewards that followed them. This differs from supervised forecasting: the objective concerns the outcome of decisions rather than the accuracy of a return prediction alone.

It is an implementation of a basic policy-gradient approach, not PPO or DQN. The relatively noisy returns of financial markets make reward-based training difficult; the early BTC/ETH experiment did not outperform the supervised MLP.

## Gradient-boosted decision trees

A decision tree divides feature space using thresholds. For instance, a split might ask whether recent volatility exceeds a particular value. The leaves of the tree represent predictions for observations reaching them. The thresholds are learned from the training data rather than being supplied as a list of hand-written questions.

Gradient boosting fits a sequence of small trees. Each new tree attempts to improve the current ensemble's predictions by fitting the remaining error (more generally, the negative gradient of the loss). AlphaGrid uses histogram gradient boosting, with separate forecasts for individual assets and a small validation-based configuration search. The boosted model was promising with price-only inputs but performed poorly in the advanced-feature experiment. More information and more complex models do not automatically lead to better forecasts.

## Multi-horizon forecasting

An individual hourly return is noisy. The multi-horizon experiment therefore predicts returns over several horizons (1, 4, 12 and 24 hours). The intention was to learn information that persisted across more than one timescale. Its exploratory BTC/ETH result was weaker than the original supervised MLP. It remains an alternative hypothesis, not an established advantage.

## Cross-sectional attention

An asset should not always be considered independently of the rest of the market. For example, a rise in one cryptocurrency may have a different significance if most other cryptocurrencies are falling. Cross-sectional attention aims to capture these relationships.

At a single observation time, each asset's features are mapped through a shared encoder into a vector representation. Attention allows an asset to assign different weights to the representations of other assets according to their learned relationships. Multiple attention heads allow different types of relationship to be represented simultaneously. The model uses four heads and a hidden dimension of 32. It includes an absolute return forecast and a relative-to-market learning component over a longer horizon (24 hours).

This is attention across assets at one time, not a full transformer attending across the entire future price sequence. Its purpose is to learn comparative opportunities and dependencies across markets without accessing future observations.

## Adaptive allocation and specialist strategies

The term agent in this part of AlphaGrid refers to a strategy that proposes portfolio weights. It does not imply an autonomous language model or an independent trader. A neural forecasting agent, a tree-based agent and a market-regime agent may propose very different allocations. The cash agent proposes zero risky exposure.

The regime policy uses past market returns over 168 hours and converts the observed trend into a proposed market exposure. The adaptive controller uses a trailing 336-hour measure of each shadow strategy's performance. A representative score is the trailing mean hourly net return multiplied by 336, minus the trailing standard deviation multiplied by the square root of 336. Both quantities are calculated from completed observations only.

The scores are converted into mixture weights using softmax:

```text
agent_weight[i] = exp(score[i] / T) / sum_j exp(score[j] / T)
```

The temperature T (0.03 in the exploratory controllers) determines how strongly small score differences affect the allocation. A lower temperature favours the highest-scoring strategy more aggressively. Cash may be included as a zero-return reference. The controller combines proposed risky allocations using these weights, rather than handing each strategy a separate real account.

The specialised controller investigated groups of these methods, including price-only and richer feature variants. Validation was used to choose among specialist groups and execution settings. Despite lower exposure and drawdown in development, the specialised approach struggled on the older period. Consequently, the final frozen research candidate used the simpler MLP with independent risk controls.

## Baselines

Equal weight divides the proposed allocation evenly across markets. Inverse volatility allocates more to assets with lower estimated historical volatility. Momentum uses past trend information. Cash earns zero in the simulator. These methods establish whether complexity is adding value over simpler strategies. A model that beats unrestricted equal weight but loses to an equally risk-constrained baseline has not established superior predictive ability.
