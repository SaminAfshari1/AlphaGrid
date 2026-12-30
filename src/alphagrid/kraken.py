"""Read-only public Kraken hourly close-price adapter.

Never accesses private endpoints, orders, account balances, or API credentials.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .data import validate_prices

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"


class KrakenDataError(ValueError):
    """Kraken response was unavailable or unsuitable for hourly experiments."""


def _read_public_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "AlphaGrid-research/0.2 (historical-data-only)"})
    try:
        with urlopen(request, timeout=20) as response:
            content = response.read(5_000_001)
    except (TimeoutError, HTTPError, URLError, OSError) as exc:
        raise KrakenDataError(f"Unable to fetch public Kraken candles: {exc}") from exc
    if len(content) > 5_000_000:
        raise KrakenDataError("Kraken response was unexpectedly large")
    try:
        payload = json.loads(content.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise KrakenDataError("Kraken did not return valid JSON") from exc
    if not isinstance(payload, dict):
        raise KrakenDataError("Kraken returned a non-object response")
    return payload


def parse_kraken_hourly_response(payload: dict[str, Any]) -> pd.DataFrame:
    """Convert Kraken OHLC to validated close prices, removing the forming final bar.

    Kraken documents that its final OHLC row is the current incomplete candle.
    We therefore exclude that row, even when the response is otherwise valid.
    """
    errors = payload.get("error")
    if not isinstance(errors, list):
        raise KrakenDataError("Kraken response is missing its error list")
    if errors:
        raise KrakenDataError(f"Kraken API error: {', '.join(map(str, errors))}")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise KrakenDataError("Kraken response is missing its result object")
    candles = [(key, value) for key, value in result.items() if key != "last" and isinstance(value, list)]
    if len(candles) != 1:
        raise KrakenDataError("Expected exactly one OHLC trading-pair series")
    rows = candles[0][1]
    if len(rows) < 101:
        raise KrakenDataError("Not enough hourly candles to run experiment (need >=100 completed candles)")
    committed = rows[:-1]
    if any(not isinstance(r, (list, tuple)) or len(r) < 5 for r in committed):
        raise KrakenDataError("Malformed candle rows in Kraken response")
    try:
        timestamps = [int(r[0]) for r in committed]
        close = [float(r[4]) for r in committed]
        frame = pd.DataFrame({
            "timestamp": pd.to_datetime(timestamps, unit="s", utc=True),
            "close": close,
        })
        validate_prices(frame)
    except (TypeError, OverflowError, ValueError) as exc:
        raise KrakenDataError(f"Invalid hourly candles: {exc}") from exc
    return frame.reset_index(drop=True)


def download_kraken_hourly(
    pair: str = "XBTUSD", *,
    fetch_json: Callable[[str], dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Request the most recent public 60-minute OHLC bars (no credentials)."""
    if not re.fullmatch(r"[A-Za-z0-9/._-]{3,30}", pair):
        raise ValueError("Pair must be a simple Kraken trading-pair symbol, e.g. XBTUSD")
    url = f"{KRAKEN_OHLC_URL}?{urlencode({'pair': pair, 'interval': 60})}"
    response = (fetch_json or _read_public_json)(url)
    return parse_kraken_hourly_response(response)


def save_kraken_hourly(
    output: Path, *, pair: str = "XBTUSD",
    fetch_json: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Save historical hourly close prices and a provenance sidecar locally."""
    frame = download_kraken_hourly(pair=pair, fetch_json=fetch_json)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_data = frame.to_csv(index=False)
    output.write_text(csv_data, encoding="utf-8", newline="")
    meta = {
        "provider": "Kraken public REST OHLC",
        "endpoint": KRAKEN_OHLC_URL,
        "requested_pair": pair,
        "interval_minutes": 60,
        "only_completed_candles": True,
        "observations": len(frame),
        "first_timestamp_utc": frame.iloc[0]["timestamp"].isoformat(),
        "last_timestamp_utc": frame.iloc[-1]["timestamp"].isoformat(),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "csv_sha256": hashlib.sha256(csv_data.encode("utf-8")).hexdigest(),
        "limitation": "Kraken REST provides only the most recent ~720 bars; no backfill implied.",
    }
    meta_path = output.with_name(output.name + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
