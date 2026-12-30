"""Download the original ten-asset OHLCV research inputs from public Binance monthly archives.

Usage: python scripts/download_ohlcv.py
Existing files are never overwritten. Failed monthly downloads stop with an error.
"""
from pathlib import Path
from alphagrid.binance import save_binance_monthly

ASSETS = ('BTC','ETH','SOL','BNB','XRP','ADA','LINK','AVAX','DOT','DOGE')
OUT = Path('data/ohlcv')
OUT.mkdir(parents=True, exist_ok=True)
for symbol in ASSETS:
    target = OUT / f'{symbol.lower()}_2023_2025_h1.csv'
    if target.exists():
        print(f'EXISTS: {target}; verify its provenance and data audit before use')
        continue
    print(f'Downloading {symbol} from Binance Vision public archives')
    metadata = save_binance_monthly(target, symbol=symbol+'USDT',
        start='2023-04', end='2025-12', full=True)
    print(f'OK: {target}: {metadata["observations"]} hourly bars; SHA256 {metadata["csv_sha256"]}')
print('Download phase complete; run python scripts/audit_ohlcv.py before model training.')
