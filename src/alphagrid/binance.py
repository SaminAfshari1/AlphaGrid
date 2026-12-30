"""Read-only downloader for Binance Vision *monthly spot* 1h Kline archives.

This module fetches static public CSV ZIPs; it does not use exchange trading
APIs, authenticate, or transmit orders. Archive dates are *UTC bar starts*.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd

from .data import validate_prices

BINANCE_VISION_BASE = "https://data.binance.vision/data/spot/monthly/klines"
MAX_ZIP_BYTES = 8_000_000
MAX_CSV_BYTES = 8_000_000
MAX_MONTHS = 96


class BinanceDataError(ValueError):
    """Binance data cannot be used safely for the research backtest."""


def month_range(start: str, end: str) -> list[str]:
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", start) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", end):
        raise ValueError("Months must use YYYY-MM format")
    start_period, end_period = pd.Period(start, freq="M"), pd.Period(end, freq="M")
    if end_period < start_period:
        raise ValueError("End month must not precede start")
    months = pd.period_range(start_period, end_period, freq="M")
    if len(months) > MAX_MONTHS:
        raise ValueError(f"Limit is {MAX_MONTHS} months per download")
    # Current or future monthly archives may not be published yet.
    if end_period >= pd.Period(datetime.now(timezone.utc), freq="M"):
        raise ValueError("Only completed calendar months can be downloaded")
    return [str(month) for month in months]


def archive_url(symbol: str, month: str) -> str:
    if not re.fullmatch(r"[A-Z0-9]{3,20}", symbol):
        raise ValueError("Symbol must be uppercase alphanumeric, e.g. BTCUSDT")
    return f"{BINANCE_VISION_BASE}/{symbol}/1h/{symbol}-1h-{month}.zip"


def _download_zip(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "AlphaGrid-research/0.7 (public-history-only)"})
    try:
        with urlopen(request, timeout=35) as response:
            contents = response.read(MAX_ZIP_BYTES + 1)
    except (TimeoutError, HTTPError, URLError, OSError) as exc:
        raise BinanceDataError(f"Unable to obtain {url}: {exc}") from exc
    if len(contents) > MAX_ZIP_BYTES:
        raise BinanceDataError("Archive exceeds allowed download size")
    return contents


def parse_monthly_zip(contents: bytes, *, symbol: str, month: str, full: bool = False) -> pd.DataFrame:
    """Load exactly one CSV, without extracting ZIP members onto the filesystem.

    Binance SPOT Kline open times are milliseconds before 2025 and
    microseconds starting January 2025. The column 'timestamp' records the
    start of a *completed* hourly bar, matching existing Kraken import labels.
    """
    expected = f"{symbol}-1h-{month}.csv"
    try:
        with ZipFile(io.BytesIO(contents)) as archive:
            members = archive.namelist()
            if members != [expected]:
                raise BinanceDataError(f"Expected a single CSV member named {expected}")
            info = archive.getinfo(expected)
            if info.file_size > MAX_CSV_BYTES:
                raise BinanceDataError("Archive uncompressed CSV is too large")
            with archive.open(info) as stream:
                raw = stream.read(MAX_CSV_BYTES + 1)
            if len(raw) > MAX_CSV_BYTES:
                raise BinanceDataError("Archive CSV exceeded safety cap")
    except (BadZipFile, EOFError, RuntimeError, OSError) as exc:
        raise BinanceDataError(f"Invalid archive {expected}: {exc}") from exc
    try:
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"))))
    except UnicodeDecodeError as exc:
        raise BinanceDataError("CSV is not UTF-8") from exc
    if rows and rows[0][0].strip().lower() in {"open time", "open_time"}:
        rows = rows[1:]
    if not rows or any(len(row) < 7 for row in rows):
        raise BinanceDataError("Expected Binance Kline rows with open time, close and close time")
    try:
        open_times = np.array([int(row[0]) for row in rows], dtype=np.int64)
        closes = np.array([float(row[4]) for row in rows], dtype=float)
        close_times = np.array([int(row[6]) for row in rows], dtype=np.int64)
    except (OverflowError, ValueError, IndexError) as exc:
        raise BinanceDataError("Bad date or close value in Kline CSV") from exc
    unit = "ms" if month < "2025-01" else "us"
    timestamps = pd.to_datetime(open_times, unit=unit, utc=True, errors="raise")
    # Close timestamp is one unit before next bar. Reject misidentified timestamp units.
    hour_units = 3_600_000 if unit == "ms" else 3_600_000_000
    if not np.all(close_times - open_times == hour_units - 1):
        raise BinanceDataError("Unexpected candle duration or timestamp precision")
    period = pd.Period(month, freq="M")
    start = period.start_time.tz_localize("UTC")
    end = (period + 1).start_time.tz_localize("UTC")
    if bool((timestamps < start).any()) or bool((timestamps >= end).any()):
        raise BinanceDataError("Archive contains timestamps outside the requested month")
    expected_bars = int((end - start).total_seconds() / 3600)
    # Compare integer nanosecond timestamps: avoids implicit numpy datetime
    # conversions (deprecated with newer NumPy) and preserves UTC boundaries.
    if (len(timestamps) != expected_bars or
            int(timestamps.asi8[0]) != int(start.value) or
            int(timestamps.asi8[-1]) != int(end.value) - 3_600_000_000_000):
        raise BinanceDataError("Monthly archive does not cover the full calendar month")
    frame = pd.DataFrame({"timestamp": timestamps, "close": closes})
    if len(frame) < 100:
        raise BinanceDataError("Monthly 1h dataset unexpectedly short")
    validate_prices(frame)

    if full:

        if any(len(row) < 12 for row in rows):
            raise BinanceDataError(
                "Full Kline data requires 12 columns"
            )

        columns = {
            "open": 1,
            "high": 2,
            "low": 3,
            "volume": 5,
            "quote_volume": 7,
            "trade_count": 8,
            "taker_buy_volume": 9,
            "taker_buy_quote_volume": 10
        }

        for name, index in columns.items():
            frame[name] = np.array(
                [float(row[index]) for row in rows],
                dtype=float
            )

        values = frame[list(columns)].to_numpy()

        if not np.isfinite(values).all():
            raise BinanceDataError(
                "Non-finite market data"
            )

        if (values < 0).any():
            raise BinanceDataError(
                "Negative market data"
            )

        if (frame[["open", "high", "low"]] <= 0).any().any():
            raise BinanceDataError(
                "Non-positive OHLC prices"
            )

        if (
            (frame["high"] < frame[["open", "close"]].max(axis=1)).any()
            or
            (frame["low"] > frame[["open", "close"]].min(axis=1)).any()
        ):
            raise BinanceDataError(
                "Invalid OHLC relationships"
            )

        if (
            frame["taker_buy_volume"]
            > frame["volume"] + 1e-8
        ).any():
            raise BinanceDataError(
                "Invalid taker-buy volume"
            )

        if (
            frame["taker_buy_quote_volume"]
            > frame["quote_volume"] + 1e-6
        ).any():
            raise BinanceDataError(
                "Invalid taker-buy quote volume"
            )

        if not np.equal(
            frame["trade_count"],
            np.floor(frame["trade_count"])
        ).all():
            raise BinanceDataError(
                "Non-integer trade count"
            )

        frame["trade_count"] = (
            frame["trade_count"].astype("int64")
        )

        frame = frame[[
            "timestamp", "open", "high",
            "low", "close", "volume",
            "quote_volume", "trade_count",
            "taker_buy_volume",
            "taker_buy_quote_volume"
        ]]

    return frame


def save_binance_monthly(
    output: Path, *, symbol: str, start: str, end: str,
    fetch_bytes: Callable[[str], bytes] | None = None,
    full: bool = False,
) -> dict:
    """Write validated contiguous prices and a SHA256 provenance sidecar."""
    months = month_range(start, end)
    # Reject symbol typos before making requests.
    archive_url(symbol, months[0])
    frames = []
    sources = []
    for month in months:
        url = archive_url(symbol, month)
        archive = (fetch_bytes or _download_zip)(url)
        frames.append(parse_monthly_zip(archive, symbol=symbol, month=month, full=full))
        sources.append({"month": month, "url": url, "archive_sha256": hashlib.sha256(archive).hexdigest()})
    combined = pd.concat(frames, ignore_index=True)
    validate_prices(combined)  # Cross-month gaps and duplicate periods also fail.
    output = Path(output)
    if output.exists() or output.with_name(output.name + ".meta.json").exists():
        raise FileExistsError(f"Output already exists: {output}; choose a new filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    csv_data = combined.to_csv(index=False)
    output.write_text(csv_data, encoding="utf-8", newline="")
    meta = {
        "provider": "Binance Vision public spot monthly Klines",
        "symbol": symbol,
        "interval": "1h",
        "timestamp_semantics": "UTC candle opening time; close is available one hour later",
        "months": months,
        "observations": len(combined),
        "columns": list(combined.columns),
        "first_timestamp_utc": combined.iloc[0]["timestamp"].isoformat(),
        "last_timestamp_utc": combined.iloc[-1]["timestamp"].isoformat(),
        "csv_sha256": hashlib.sha256(csv_data.encode()).hexdigest(),
        "source_archives": sources,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "caution": "Binance BTCUSDT spot market differs from Kraken XBTUSD. Not trading investment evidence.",
    }
    output.with_name(output.name + ".meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
