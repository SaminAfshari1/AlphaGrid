import io
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from alphagrid.binance import (
    parse_monthly_zip,
    BinanceDataError
)


def make_archive(invalid=False):

    timestamps = pd.date_range(
        "2024-01-01",
        "2024-02-01",
        freq="h",
        inclusive="left",
        tz="UTC"
    )

    rows = []

    for t in timestamps:

        start = t.value // 1_000_000

        row = [
            start,
            100,
            105,
            95,
            102,
            1000,
            start + 3_599_999,
            102000,
            100,
            1100 if invalid else 550,
            56100,
            0
        ]

        rows.append(",".join(map(str, row)))

    buffer = io.BytesIO()

    with ZipFile(buffer, "w") as archive:

        archive.writestr(
            "BTCUSDT-1h-2024-01.csv",
            "\n".join(rows)
        )

    return buffer.getvalue()


def test_full_candle_parser():

    frame = parse_monthly_zip(
        make_archive(),
        symbol="BTCUSDT",
        month="2024-01",
        full=True
    )

    assert len(frame) == 744
    assert len(frame.columns) == 10
    assert (frame["close"] == 102).all()
    assert (frame["volume"] == 1000).all()
    assert (frame["trade_count"] == 100).all()

    np.testing.assert_allclose(
        frame["taker_buy_volume"]
        / frame["volume"],
        0.55
    )


def test_original_format_preserved():

    frame = parse_monthly_zip(
        make_archive(),
        symbol="BTCUSDT",
        month="2024-01"
    )

    assert list(frame.columns) == [
        "timestamp", "close"
    ]


def test_invalid_volume_rejected():

    with pytest.raises(BinanceDataError):

        parse_monthly_zip(
            make_archive(invalid=True),
            symbol="BTCUSDT",
            month="2024-01",
            full=True
        )
