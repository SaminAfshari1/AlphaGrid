"""Causal OHLCV and cross-sectional market features."""

import numpy as np
import pandas as pd


FIELDS = (
    "open", "high", "low", "volume",
    "quote_volume", "trade_count",
    "taker_buy_volume",
    "taker_buy_quote_volume"
)

FEATURE_NAMES = (
    "return_1", "return_3", "return_12",
    "volatility_12", "return_24", "return_72",
    "volatility_48", "deviation_24",
    "relative_strength_24",

    "relative_volume_24",
    "relative_volume_72",
    "relative_quote_volume_24",
    "volume_change_1",
    "volume_change_12",
    "volume_variability_24",

    "candle_range",
    "candle_body",
    "upper_wick",
    "lower_wick",
    "closing_position",

    "buy_imbalance",
    "quote_buy_imbalance",
    "buy_pressure_12",
    "buy_pressure_24",

    "relative_trade_size",
    "relative_trade_count",
    "price_impact_proxy",
    "range_per_trade_proxy",

    "market_return_12",
    "market_return_24",
    "market_return_72",
    "market_volatility_24",
    "market_breadth",
    "market_dispersion",

    "relative_return_1",
    "relative_return_12",
    "relative_return_72",
    "momentum_rank_24",
    "market_correlation_48",
    "relative_volatility_48"
)


def safe_div(a, b):
    return a / b.where(b.abs() > 1e-12)


def relative(a, window):
    return np.log1p(a) - np.log1p(
        a.rolling(window).mean()
    )


def build_extra_features(frame, assets, idx):

    def field(name):
        columns = [
            f"{asset}__{name}"
            for asset in assets
        ]

        out = frame[columns].astype(float)
        out.columns = list(assets)
        return out

    c = frame[list(assets)].astype(float)

    o = field("open")
    h = field("high")
    l = field("low")

    v = field("volume")
    q = field("quote_volume")
    trades = field("trade_count")

    buy = field("taker_buy_volume")
    buy_q = field("taker_buy_quote_volume")

    r1 = c.pct_change(1)
    r12 = c.pct_change(12)
    r24 = c.pct_change(24)
    r72 = c.pct_change(72)

    log_r = np.log(c).diff()
    vol48 = log_r.rolling(48).std()

    candle_range = (h - l) / c

    imbalance = 2 * safe_div(buy, v) - 1
    quote_imbalance = 2 * safe_div(buy_q, q) - 1

    imbalance = imbalance.fillna(0)
    quote_imbalance = quote_imbalance.fillna(0)

    trade_size = safe_div(q, trades).fillna(0)

    def broadcast(series):
        return pd.DataFrame(
            np.repeat(
                series.to_numpy()[:, None],
                len(assets),
                axis=1
            ),
            index=frame.index,
            columns=list(assets)
        )

    def cross_relative(values):
        return values.sub(
            values.mean(axis=1),
            axis=0
        )

    market_r1 = r1.mean(axis=1)

    correlations = pd.DataFrame({
        asset: r1[asset].rolling(48).corr(
            market_r1
        )
        for asset in assets
    })

    features = [

        # Volume intelligence: 6
        relative(v, 24),
        relative(v, 72),
        relative(q, 24),
        np.log1p(v).diff(1),
        np.log1p(v).diff(12),
        safe_div(
            v.rolling(24).std(),
            v.rolling(24).mean()
        ),

        # Candle structure: 5
        candle_range,
        (c - o) / o,
        (h - np.maximum(o, c)) / c,
        (np.minimum(o, c) - l) / c,
        safe_div(c - l, h - l).fillna(0.5),

        # Order flow: 4
        imbalance,
        quote_imbalance,
        imbalance.rolling(12).mean(),
        imbalance.rolling(24).mean(),

        # Liquidity proxies: 4
        relative(trade_size, 24),
        relative(trades, 24),
        np.log1p(
            safe_div(
                r1.abs() * 1e6, q
            ).fillna(0)
        ),
        np.log1p(
            safe_div(
                candle_range * 1e4,
                trades
            ).fillna(0)
        ),

        # Market regimes: 6
        broadcast(r12.mean(axis=1)),
        broadcast(r24.mean(axis=1)),
        broadcast(r72.mean(axis=1)),
        broadcast(
            market_r1.rolling(24).std()
        ),
        broadcast(
            (r24 > 0).mean(axis=1)
        ),
        broadcast(r24.std(axis=1)),

        # Cross-asset intelligence: 6
        cross_relative(r1),
        cross_relative(r12),
        cross_relative(r72),
        r24.rank(axis=1, pct=True),
        correlations,
        cross_relative(vol48)
    ]

    result = np.stack([
        feature.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0).to_numpy()[idx]
        for feature in features
    ], axis=2)

    assert result.shape[2] == 31

    return result * 100.0
