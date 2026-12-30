"""Strict audit of the ten OHLCV files; never fills missing observations."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from alphagrid.portfolio import align_assets, make_multi_dataset
symbols = ('BTC','ETH','SOL','BNB','XRP','ADA','LINK','AVAX','DOT','DOGE')
assets = {s:Path(f'data/ohlcv/{s.lower()}_2023_2025_h1.csv') for s in symbols}
for name,path in assets.items():
    if not path.is_file():raise SystemExit(f'Missing {name}: {path}. Download or copy original files first.')
    df=pd.read_csv(path)
    ts=pd.to_datetime(df['timestamp'],utc=True)
    if len(ts)!=24144:raise SystemExit(f'{name}: {len(ts)} rows; expected 24144 for Apr 2023–Dec 2025')
    if ts.duplicated().any() or not ts.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise SystemExit(f'{name}: duplicate or missing hourly candle timestamps')
    if not np.isfinite(df.select_dtypes(include='number').to_numpy()).all():
        raise SystemExit(f'{name}: non-finite numeric data')
    print(f'{name}: {len(ts)} rows; {ts.iloc[0]} .. {ts.iloc[-1]}; SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}')
prices=align_assets(assets,frequency='hourly')
data=make_multi_dataset(prices,frequency='hourly',feature_set='advanced')
print(f'PASS: aligned candles={len(prices)}, advanced observations={len(data.timestamp)}, features={data.features.shape[-1]}')
assert data.features.shape[-1]==40
assert len(data.timestamp)==24071
