#!/usr/bin/env bash
set -euo pipefail
python -m alphagrid portfolio \
  --asset BTC=data/ohlcv/btc_2023_2025_h1.csv \
  --asset ETH=data/ohlcv/eth_2023_2025_h1.csv \
  --asset SOL=data/ohlcv/sol_2023_2025_h1.csv \
  --asset BNB=data/ohlcv/bnb_2023_2025_h1.csv \
  --asset XRP=data/ohlcv/xrp_2023_2025_h1.csv \
  --asset ADA=data/ohlcv/ada_2023_2025_h1.csv \
  --asset LINK=data/ohlcv/link_2023_2025_h1.csv \
  --asset AVAX=data/ohlcv/avax_2023_2025_h1.csv \
  --asset DOT=data/ohlcv/dot_2023_2025_h1.csv \
  --asset DOGE=data/ohlcv/doge_2023_2025_h1.csv \
  --frequency hourly --feature-set advanced \
  --train-obs 8000 --val-obs 1500 --test-obs 1500 \
  --reserve-last-obs 4320 \
  --models adaptive_specialised,torch_mlp,boosted,torch_cs,equal_weight,cash \
  --focus-model adaptive_specialised --torch-epochs 30 \
  --torch-edge-grid 0,5,10,25 --tune-execution \
  --validation-thresholds 0.005,0.01,0.02,0.05 \
  --validation-rebalances 4,24,168 \
  --fee-bps 10 --spread-bps 2 --slippage-bps 5 \
  --capital 1000 \
  --output reports/crypto10_v176_specialised_validation
