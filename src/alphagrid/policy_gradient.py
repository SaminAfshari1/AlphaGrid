"""Optional discrete-action PyTorch REINFORCE portfolio policy.

This is a small, actual on-policy reinforcement-learning baseline, not PPO,
DQN, an order-execution simulator or an evidence of financial profitability.
Actions are cash or 100% allocation to one risky asset. The policy sees
only features through the latest completed bar; its trades execute one bar
later with portfolio costs, and it is chosen by validation performance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .portfolio import MultiAssetData, backtest_portfolio


@dataclass
class REINFORCEPolicy:
    network: object
    mean: np.ndarray
    scale: np.ndarray
    n_assets: int

    def positions(self, features: np.ndarray) -> np.ndarray:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("Install ML extras: pip install -e '.[ml]'") from exc
        x = features.reshape(len(features),-1)
        normalized = torch.tensor((x-self.mean)/self.scale, dtype=torch.float32)
        self.network.eval()
        with torch.no_grad():
            choices = self.network(normalized).argmax(dim=1).cpu().numpy()
        return _actions_to_weights(choices, self.n_assets)


def _actions_to_weights(actions: np.ndarray, n_assets: int) -> np.ndarray:
    result = np.zeros((len(actions),n_assets),dtype=float)
    chosen = np.flatnonzero(actions > 0)
    result[chosen, actions[chosen]-1] = 1.0
    return result


def _discounted_rewards(rewards: np.ndarray, gamma: float) -> np.ndarray:
    out = np.zeros_like(rewards, dtype=float)
    accumulator = 0.0
    for i in reversed(range(len(rewards))):
        accumulator = float(rewards[i]) + gamma*accumulator
        out[i] = accumulator
    return out


def fit_policy_gradient(train: MultiAssetData, validation: MultiAssetData, *,
                        seed: int = 42, epochs: int = 40, hidden: int = 32,
                        fee_bps: float = 10.0, slippage_bps: float = 5.0, spread_bps: float = 0.0,
                        threshold: float = 0.01, max_exposure: float = 1.0,
                        gamma: float = 0.98, entropy_bonus: float = 0.002,
                        learning_rate: float = 0.001,
                        rebalance_every: int = 1, turnover_penalty: float = 0.0) -> tuple[REINFORCEPolicy, dict]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install optional ML extras: pip install -e '.[ml]'") from exc
    if len(train.timestamp) < 30 or len(validation.timestamp) < 30 or epochs < 1:
        raise ValueError("Need >=30 training/validation observations and positive epochs")
    if not 0 < gamma <= 1 or entropy_bonus < 0 or learning_rate <= 0 or turnover_penalty < 0:
        raise ValueError("Invalid reinforcement learning hyperparameters")
    n_assets = len(train.assets)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    xtr = train.features.reshape(len(train.features),-1)
    xval = validation.features.reshape(len(validation.features),-1)
    feature_mean = xtr.mean(axis=0)
    feature_scale = np.maximum(xtr.std(axis=0),1e-5)
    xt = torch.as_tensor((xtr-feature_mean)/feature_scale,dtype=torch.float32)
    neural = torch.nn.Sequential(torch.nn.Linear(xtr.shape[1], hidden),
                                 torch.nn.Tanh(),torch.nn.Linear(hidden,n_assets+1))
    optimizer = torch.optim.Adam(neural.parameters(),lr=learning_rate)
    best_state = None
    best_fitness = -float('inf')
    best_epoch = 0
    for ep in range(epochs):
        neural.train()
        distribution = torch.distributions.Categorical(logits=neural(xt))
        sampled_actions = distribution.sample()
        allocation = _actions_to_weights(sampled_actions.detach().cpu().numpy(),n_assets)
        # Rewards[1:] correspond to actions[:-1], because signals execute
        # at next close. No same-period future return enters the policy.
        outcome = backtest_portfolio(allocation,train.next_returns,
                                     fee_bps=fee_bps,slippage_bps=slippage_bps,spread_bps=spread_bps,
                                     threshold=threshold,max_exposure=max_exposure,
                                     frequency=train.frequency, rebalance_every=rebalance_every)
        # After-fee returns already punish costs. This additional reward
        # regulariser discourages large changes even with optimistic fee inputs.
        regularised_reward = outcome.net_returns[1:] - (turnover_penalty * 0.001 * outcome.turnover_by_bar[1:])
        reward_to_go = _discounted_rewards(regularised_reward,gamma)
        advantage = (reward_to_go-reward_to_go.mean())/(reward_to_go.std()+1e-8)
        tensor_adv = torch.as_tensor(advantage,dtype=torch.float32)
        logprob = distribution.log_prob(sampled_actions)[:-1]
        policy_loss = -(logprob*tensor_adv).mean()
        loss = policy_loss-entropy_bonus*distribution.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(neural.parameters(),max_norm=1.0)
        optimizer.step()
        # Validation selects epoch; neither optimisation nor selection sees test.
        current = REINFORCEPolicy(neural, feature_mean, feature_scale, n_assets)
        val_outcome = backtest_portfolio(current.positions(validation.features),validation.next_returns,
                                         fee_bps=fee_bps,slippage_bps=slippage_bps,spread_bps=spread_bps,
                                         threshold=threshold,max_exposure=max_exposure,
                                         frequency=validation.frequency,
                                         rebalance_every=rebalance_every)
        score = float(np.clip(val_outcome.sharpe,-8,8)-2*val_outcome.max_drawdown
                      -turnover_penalty*100*val_outcome.turnover/len(validation.timestamp))
        if score > best_fitness:
            best_state={k:v.detach().clone() for k,v in neural.state_dict().items()}
            best_fitness=score
            best_epoch=ep+1
    neural.load_state_dict(best_state)
    return REINFORCEPolicy(neural,feature_mean,feature_scale,n_assets), {
        "best_epoch": best_epoch, "validation_risk_fitness": best_fitness,
        "training_method": "REINFORCE episodic policy-gradient with discounted after-cost returns",
        "action_space": "cash or 100% in one asset",
        "validation_method": "Validation Sharpe (clipped) minus 2 x max drawdown; no test selection",
        "seed": seed, "rebalance_every": rebalance_every, "turnover_penalty": turnover_penalty,
    }
