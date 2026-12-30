"""Offline Kraken parser tests: no external data or API credentials required."""

import json
from datetime import datetime, timezone
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from alphagrid.kraken import (
    KrakenDataError,
    download_kraken_hourly,
    parse_kraken_hourly_response,
    save_kraken_hourly,
)


def _payload(n=160, *, gap=False):
    base = 1_700_000_000 - 1_700_000_000 % 3600
    rows = []
    for i in range(n):
        tick = base + 3600 * (i + (1 if gap and i >= 40 else 0))
        rows.append([tick, "100", "101", "99", str(100 + i * 0.2), "100", "10", 2])
    return {"error": [], "result": {"XXBTZUSD": rows, "last": base + 3600 * n}}


def test_public_parser_discards_in_progress_last_candle():
    frame = parse_kraken_hourly_response(_payload())
    assert len(frame) == 159
    assert frame.timestamp.dt.tz is not None
    assert frame.close.iloc[-1] == pytest.approx(100 + 158 * 0.2)
    assert frame.timestamp.diff().dropna().dt.total_seconds().eq(3600).all()


def test_public_parser_rejects_api_errors():
    with pytest.raises(KrakenDataError, match="API error"):
        parse_kraken_hourly_response({"error": ["EQuery:Unknown asset pair"], "result": {}})


def test_public_parser_rejects_missing_hourly_bar():
    with pytest.raises(KrakenDataError, match="contiguous hourly"):
        parse_kraken_hourly_response(_payload(gap=True))


def test_public_parser_rejects_invalid_prices():
    payload = _payload()
    payload["result"]["XXBTZUSD"][20][4] = "-1"
    with pytest.raises(KrakenDataError, match="Invalid hourly candles"):
        parse_kraken_hourly_response(payload)


def test_downloader_constructs_public_hourly_url():
    called = []

    def fake_fetch(url):
        called.append(url)
        return _payload()

    frame = download_kraken_hourly("XBTUSD", fetch_json=fake_fetch)
    parsed = urlparse(called[0])
    assert parsed.scheme == "https"
    assert parsed.netloc == "api.kraken.com"
    assert parsed.path == "/0/public/OHLC"
    assert parse_qs(parsed.query) == {"pair": ["XBTUSD"], "interval": ["60"]}
    assert len(frame) == 159


def test_downloader_rejects_bad_pairs():
    with pytest.raises(ValueError, match="Pair"):
        download_kraken_hourly("XBTUSD&url=http://evil.example", fetch_json=lambda _: _payload())


def test_save_writes_reproducible_price_and_metadata_files(tmp_path):
    path = tmp_path / "data" / "prices.csv"
    meta = save_kraken_hourly(path, pair="XBTUSD", fetch_json=lambda _: _payload())
    assert path.exists()
    assert path.with_name(path.name + ".meta.json").exists()
    assert len(pd.read_csv(path)) == 159
    assert json.loads(path.with_name(path.name + ".meta.json").read_text())["csv_sha256"] == meta["csv_sha256"]
