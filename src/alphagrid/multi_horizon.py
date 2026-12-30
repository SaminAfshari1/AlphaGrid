"""Experimental delayed multi-horizon forecaster; validation-only selection."""
import numpy as np
from .portfolio import backtest_portfolio

HORIZONS = (1, 4, 12, 24)

def labels(returns):
    # Signal at t earns returns starting at t+1, never crossing window end.
    n = len(returns) - max(HORIZONS)
    return np.stack([np.prod(1 + np.stack([returns[j:j+n] for j in range(1,h+1)]), axis=0)-1 for h in HORIZONS], axis=1)

class MultiHorizonPolicy:
    def __init__(self, network, mean, std, edge=0., horizon=4):
        self.network, self.mean, self.std = network, mean, std
        self.edge, self.horizon = edge, horizon
    def positions(self, features):
        import torch
        x = (features.reshape(len(features),-1)-self.mean)/self.std
        with torch.no_grad():
            pred = self.network(torch.tensor(x,dtype=torch.float32)).numpy().astype(np.float64)
        positive = np.maximum(pred[:, HORIZONS.index(self.horizon), :] - self.edge/100, 0)
        return positive / np.maximum(positive.sum(axis=1,keepdims=True), .10)

def fit_multi_horizon(train, validation, *, seed=42, epochs=30, fee_bps=10., slippage_bps=5., spread_bps=2., threshold=.01, max_exposure=1., rebalance_every=1, turnover_penalty=.2):
    import torch
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    y = labels(train.next_returns)*100
    if len(y)<4 or epochs<1: raise ValueError('Insufficient training observations')
    x = train.features[:len(y)].reshape(len(y),-1)
    mean, std = x.mean(axis=0), np.maximum(x.std(axis=0),1e-5)
    xt = torch.tensor((x-mean)/std,dtype=torch.float32)
    yt = torch.tensor(y,dtype=torch.float32)
    a = len(train.assets)
    network = torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.Tanh(),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Linear(32,4*a),torch.nn.Unflatten(1,(4,a)))
    opt = torch.optim.Adam(network.parameters(),lr=.001,weight_decay=.0005)
    scale = yt.std(dim=0,unbiased=False).clamp_min(.05)
    best_score = -float('inf')
    cost = fee_bps+slippage_bps+spread_bps
    for epoch in range(epochs):
        network.train(); opt.zero_grad()
        pred = network(xt)
        loss = ((pred-yt)/scale).square().mean()
        positive = torch.relu(pred[:,1,:]-cost/100)
        weights = positive/positive.sum(dim=1,keepdim=True).clamp_min(.10)
        loss = loss + turnover_penalty*(weights[1:]-weights[:-1]).abs().sum(dim=1).mean()
        loss.backward(); opt.step(); network.eval()
        for horizon in HORIZONS:
            for edge in (0.,cost,2*cost):
                p = MultiHorizonPolicy(network,mean,std,edge,horizon)
                r = backtest_portfolio(p.positions(validation.features),validation.next_returns,fee_bps=fee_bps,slippage_bps=slippage_bps,spread_bps=spread_bps,threshold=threshold,max_exposure=max_exposure,rebalance_every=rebalance_every,frequency=validation.frequency)
                score = float(np.clip(r.sharpe,-8,8)-2*r.max_drawdown-turnover_penalty*100*r.turnover/len(validation.timestamp))
                if score>best_score:
                    best_score=score; best=(horizon,edge,epoch+1,{k:v.detach().clone() for k,v in network.state_dict().items()})
    horizon,edge,epoch,state=best
    network.load_state_dict(state)
    return MultiHorizonPolicy(network,mean,std,edge,horizon), {'horizon':horizon,'edge_bps':edge,'epoch':epoch,'validation_fitness':best_score}
